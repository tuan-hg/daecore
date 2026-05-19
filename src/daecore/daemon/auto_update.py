"""Auto-update layer: PyPI version poller and side-by-side venv install primitive.

The poller runs from the scheduler on a daily cadence and once at daemon
startup.  When a newer version exists and the configured policy allows it,
the install primitive provisions a side-by-side venv under
``~/.daecore/runtime/daecore-<version>/`` and atomically flips the
``~/.daecore/runtime/current`` symlink so the next launcher invocation
picks up the new venv without touching the running daemon's on-disk
modules.

In-place ``pipx upgrade`` would overwrite the running venv on disk;
Python's lazy module loading means the running daemon would hit
``ModuleNotFoundError`` on any not-yet-imported module (drainer,
cognitive layer, error paths) and crash instead of draining cleanly.
Side-by-side is the only safe pattern.

Config:
  ``DAECORE_AUTO_UPDATE`` env: ``'0'``/``'false'``/``'no'``/``'off'``
    disables auto-update.  Anything else (or unset) enables it.  The
    env override is the operator's emergency-disable lever — it wins
    over the config file when both are set.
  ``[update].auto`` in ``daecore.toml``: boolean override.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


PYPI_JSON_URL = 'https://pypi.org/pypi/daecore/json'
"""PyPI's per-project JSON metadata endpoint for daecore."""

POLL_TIMEOUT_SEC: float = 10.0
"""HTTP timeout for the PyPI poll.  Kept short so a network blip does
not stall the daemon's bootstrap path."""

DEFAULT_POLL_INTERVAL_SEC: float = 24 * 3600
"""Daily cadence for background version checks."""

MINIMUM_RELEASE_AGE_SEC: float = 24 * 3600
"""Release must be at least this old before auto-update considers it.
Buys 24 hours for the PyPI release to receive obvious-bug reports
before any opted-in daemon installs it."""


_FALSE_TOKENS = frozenset({'0', 'false', 'no', 'off'})


def auto_update_enabled(*, config: Any | None = None) -> bool:
    """Resolve whether auto-update is enabled for this daemon.

    Order of precedence (highest first):
      1. ``DAECORE_AUTO_UPDATE`` env var — explicit operator override.
      2. ``[update].auto`` from the loaded config object.
      3. Default ``True`` for low-friction daemon operation.

    The config argument is `Any` because the loaded config is a
    structured object whose shape this module doesn't import (avoids
    a circular dependency with ``daecore.config``).  Reading the
    nested ``update.auto`` attribute via ``getattr`` keeps the
    contract loose.
    """
    raw_env = os.environ.get('DAECORE_AUTO_UPDATE')
    if raw_env is not None:
        return raw_env.strip().lower() not in _FALSE_TOKENS
    if config is not None:
        update_section = getattr(config, 'update', None)
        if update_section is not None:
            cfg_value = getattr(update_section, 'auto', None)
            if cfg_value is not None:
                return bool(cfg_value)
    return True


@dataclass
class VersionPollResult:
    """Outcome of a single PyPI poll.

    ``latest_version`` is None when the poll failed (network, parse,
    or PyPI 404) — the install primitive must treat None as "stay
    on the current version and try again next cycle".

    ``release_age_sec`` is the gap between now and the PyPI upload
    timestamp for ``latest_version``.  Used by the release-age policy
    gate: refuse install when the release is younger than
    ``MINIMUM_RELEASE_AGE_SEC``.
    """

    latest_version: str | None
    release_age_sec: float | None = None
    error: str | None = None


def poll_pypi_latest(
    *,
    url: str = PYPI_JSON_URL,
    timeout_sec: float = POLL_TIMEOUT_SEC,
    now: float | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> VersionPollResult:
    """Query PyPI for the latest daecore release.

    Returns a VersionPollResult.  Network errors degrade silently into
    ``error="..."`` so a transient outage cannot crash the daemon's
    background poller.

    ``urlopen`` is injectable for tests — production code uses
    ``urllib.request.urlopen`` from the stdlib (zero extra deps).
    """
    opener = urlopen if urlopen is not None else urllib.request.urlopen
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'daecore-auto-update/1'},
        )
        with opener(req, timeout=timeout_sec) as resp:
            body = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return VersionPollResult(latest_version=None, error=f'pypi-unreachable: {exc}')

    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError) as exc:
        return VersionPollResult(latest_version=None, error=f'pypi-parse: {exc}')

    info = data.get('info') if isinstance(data, dict) else None
    if not isinstance(info, dict):
        return VersionPollResult(latest_version=None, error='pypi-shape: missing info')
    latest = info.get('version')
    if not isinstance(latest, str) or not latest:
        return VersionPollResult(latest_version=None, error='pypi-shape: missing version')

    age = _release_age_from_response(data, latest, now=now)
    return VersionPollResult(latest_version=latest, release_age_sec=age)


def _release_age_from_response(
    data: dict,
    latest_version: str,
    *,
    now: float | None = None,
) -> float | None:
    """Best-effort release-age computation from the PyPI response shape.

    PyPI's ``releases[version]`` is a list of file records; each has an
    ``upload_time_iso_8601`` field.  Earliest record gives the release
    moment.  Returns None when the field is missing or unparseable; the
    age policy gate treats None as "unknown release age" and refuses.
    """
    releases = data.get('releases')
    if not isinstance(releases, dict):
        return None
    files = releases.get(latest_version)
    if not isinstance(files, list) or not files:
        return None
    timestamps: list[float] = []
    for entry in files:
        if not isinstance(entry, dict):
            continue
        upload_iso = entry.get('upload_time_iso_8601')
        if not isinstance(upload_iso, str):
            continue
        try:
            from datetime import datetime
            iso = upload_iso.replace('Z', '+00:00')
            timestamps.append(datetime.fromisoformat(iso).timestamp())
        except (ValueError, TypeError):
            continue
    if not timestamps:
        return None
    earliest = min(timestamps)
    return (now if now is not None else time.time()) - earliest


def parse_version_tuple(version: str) -> tuple[int, ...]:
    """Numeric tuple of dot-parts; only leading digits per part count.

    `'1.2.3a4'` becomes `(1, 2, 3)` — the `a4` suffix is dropped at the
    first non-digit so a pre-release tag never inflates the comparison
    above the matching release.  Mirrors ``drain._is_downgrade``'s
    parser so the install policy and the `/admin/replace` downgrade
    gate agree on what counts as "older".
    """
    parts: list[int] = []
    for part in version.split('.'):
        leading: list[str] = []
        for ch in part:
            if ch.isdigit():
                leading.append(ch)
            else:
                break
        parts.append(int(''.join(leading)) if leading else 0)
    return tuple(parts)


def is_same_major(target: str, current: str) -> bool:
    """Major-version pin: refuse 1.x → 2.x auto-upgrades.

    Mismatched major versions imply breaking changes the operator
    should review before installing; auto-update never crosses the
    boundary on its own.
    """
    return parse_version_tuple(target)[:1] == parse_version_tuple(current)[:1]


@dataclass
class InstallPolicyResult:
    """Outcome of the install policy gate stack."""

    allowed: bool
    reason: str | None = None


def evaluate_install_policy(
    *,
    current_version: str,
    target_version: str,
    release_age_sec: float | None,
    target_schema_version: int | None = None,
    current_schema_version: int | None = None,
    minimum_release_age_sec: float = MINIMUM_RELEASE_AGE_SEC,
) -> InstallPolicyResult:
    """Run the three policy gates over a candidate install.

    Evaluation order:
      1. Major-version pin — refuse cross-major upgrades.
      2. Release-age — refuse releases younger than the minimum.
      3. Schema-incompat — refuse when the new version's storage
         schema differs from the current's (the daemon's schema
         migration framework is forward-only; downgrade across
         schemas would corrupt the store).
    """
    if not is_same_major(target_version, current_version):
        return InstallPolicyResult(
            allowed=False,
            reason=(
                f'major-version-pin: target {target_version} crosses major '
                f'from current {current_version}; auto-update refuses'
            ),
        )
    if release_age_sec is None:
        return InstallPolicyResult(
            allowed=False,
            reason='release-age-unknown: PyPI metadata missing upload timestamp',
        )
    if release_age_sec < minimum_release_age_sec:
        return InstallPolicyResult(
            allowed=False,
            reason=(
                f'release-age: {release_age_sec:.0f}s younger than '
                f'minimum {minimum_release_age_sec:.0f}s'
            ),
        )
    if (
        target_schema_version is not None
        and current_schema_version is not None
        and target_schema_version != current_schema_version
    ):
        return InstallPolicyResult(
            allowed=False,
            reason=(
                f'schema-incompat: target schema_version='
                f'{target_schema_version}, current={current_schema_version}'
            ),
        )
    return InstallPolicyResult(allowed=True)


def default_runtime_root() -> Path:
    """Resolve ``~/.daecore/runtime/`` honoring DAECORE_HOME."""
    home = os.environ.get('DAECORE_HOME')
    if home:
        return Path(home).expanduser() / 'runtime'
    return Path.home() / '.daecore' / 'runtime'


@dataclass
class InstallOutcome:
    """Result of the install primitive."""

    status: str  # 'installed' | 'noop' | 'refused' | 'error'
    target_dir: Path | None = None
    detail: str = ''


def install_side_by_side(
    *,
    target_version: str,
    runtime_root: Path | None = None,
    create_venv: Callable[[Path], None] | None = None,
    pip_install: Callable[[Path, str], None] | None = None,
    flip_current_symlink: Callable[[Path, Path], None] | None = None,
) -> InstallOutcome:
    """Provision a side-by-side venv and flip the ``current`` symlink.

    The three callables (``create_venv``, ``pip_install``,
    ``flip_current_symlink``) carry the production defaults but exist
    as injection seams so tests can run the full primitive without
    spawning subprocesses or touching real ``~/.daecore/runtime/``.

    Production defaults (when callable args are None):
      ``create_venv``           — stdlib ``venv.create()`` with pip
      ``pip_install``           — subprocess to the new venv's pip
      ``flip_current_symlink``  — ``os.replace`` of a temp symlink
    """
    root = runtime_root if runtime_root is not None else default_runtime_root()
    target_dir = root / f'daecore-{target_version}'
    if target_dir.exists():
        return InstallOutcome(
            status='noop',
            target_dir=target_dir,
            detail=f'target dir already present: {target_dir}',
        )
    root.mkdir(parents=True, exist_ok=True)

    create_fn = create_venv if create_venv is not None else _default_create_venv
    pip_fn = pip_install if pip_install is not None else _default_pip_install
    flip_fn = (
        flip_current_symlink
        if flip_current_symlink is not None
        else _default_flip_current_symlink
    )

    try:
        create_fn(target_dir)
        pip_fn(target_dir, target_version)
    except Exception as exc:  # noqa: BLE001
        # Best-effort cleanup: failed install must leave no half-built dir.
        _safe_remove_tree(target_dir)
        return InstallOutcome(
            status='error',
            target_dir=None,
            detail=f'install failed: {exc}',
        )

    current_link = root / 'current'
    try:
        flip_fn(current_link, target_dir)
    except Exception as exc:  # noqa: BLE001
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=f'symlink flip failed: {exc}',
        )
    _emit_install_event(target_version=target_version, target_dir=target_dir)
    return InstallOutcome(
        status='installed',
        target_dir=target_dir,
        detail=f'installed {target_version} at {target_dir}',
    )


def _emit_install_event(*, target_version: str, target_dir: Path) -> None:
    """Record a successful side-by-side install to daemon_events.jsonl.

    ``daecore version`` consumes these records for upgrade history.
    Best-effort: a failed write does not roll back the install
    — the on-disk venv is the durable artifact.
    """
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(
            'upgrade.installed',
            'info',
            target_version=target_version,
            target_dir=str(target_dir),
        )
    except Exception:  # noqa: BLE001
        pass


def read_upgrade_history(
    *,
    events_path: Path | None = None,
    limit: int = 5,
) -> list[dict]:
    """Return the most recent upgrade events (newest first).

    Reads ``~/.daecore/daemon_events.jsonl`` (or the override path) and
    returns up to ``limit`` records whose ``kind`` starts with
    ``upgrade.``.  Malformed lines are skipped silently — the history
    surface must never crash ``daecore version`` for a corrupt log.
    """
    if events_path is None:
        home = os.environ.get('DAECORE_HOME')
        base = Path(home).expanduser() if home else Path.home() / '.daecore'
        events_path = base / 'daemon_events.jsonl'
    if not events_path.exists():
        return []
    records: list[dict] = []
    try:
        for raw_line in events_path.read_text(encoding='utf-8').splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and str(record.get('kind', '')).startswith('upgrade.'):
                records.append(record)
    except OSError:
        return []
    return list(reversed(records))[:limit]


def _default_create_venv(target_dir: Path) -> None:
    """Stdlib ``venv.create`` — same behavior as ``python -m venv``."""
    import venv as _venv
    _venv.create(target_dir, with_pip=True, clear=False, upgrade_deps=False)


def _default_pip_install(venv_dir: Path, target_version: str) -> None:
    """Run the venv's pip to install daecore at the pinned version."""
    import subprocess as _sp
    pip_exe = _venv_pip_executable(venv_dir)
    cmd = [str(pip_exe), 'install', f'daecore=={target_version}']
    _sp.run(cmd, check=True)


def _venv_pip_executable(venv_dir: Path) -> Path:
    """Locate the venv's pip executable across Windows / POSIX layouts."""
    if sys.platform == 'win32':
        return venv_dir / 'Scripts' / 'pip.exe'
    return venv_dir / 'bin' / 'pip'


def _default_flip_current_symlink(link: Path, target: Path) -> None:
    """Atomic symlink replace.

    On POSIX: ``os.symlink`` into a temp name + ``os.replace``.
    On Windows: ``os.symlink`` requires admin or developer mode;
    fall back to writing a plain text marker file that the launcher
    reads on next spawn — the daemon doesn't follow the symlink
    itself, so a marker is a valid stand-in.
    """
    tmp = link.with_name(link.name + '.daecore-tmp')
    if tmp.exists() or tmp.is_symlink():
        try:
            tmp.unlink()
        except OSError:
            pass
    if sys.platform != 'win32':
        os.symlink(target, tmp)
        os.replace(tmp, link)
        return
    try:
        os.symlink(target, tmp, target_is_directory=True)
        os.replace(tmp, link)
    except (OSError, NotImplementedError):
        tmp.write_text(str(target), encoding='utf-8')
        os.replace(tmp, link)


def _safe_remove_tree(path: Path) -> None:
    """Best-effort rmtree; swallows errors during install rollback."""
    if not path.exists():
        return
    import shutil as _shutil
    try:
        _shutil.rmtree(path, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass


__all__ = [
    'DEFAULT_POLL_INTERVAL_SEC',
    'InstallOutcome',
    'InstallPolicyResult',
    'MINIMUM_RELEASE_AGE_SEC',
    'POLL_TIMEOUT_SEC',
    'PYPI_JSON_URL',
    'VersionPollResult',
    'auto_update_enabled',
    'default_runtime_root',
    'evaluate_install_policy',
    'install_side_by_side',
    'is_same_major',
    'parse_version_tuple',
    'poll_pypi_latest',
    'read_upgrade_history',
]
