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
  ``DAECORE_AUTO_UPDATE`` env: ``'1'``/``'true'``/``'yes'``/``'on'``
    enables auto-update. Anything else disables it. The env override is
    the operator's emergency lever — it wins over the config file when
    both are set.
  ``[update].auto`` in ``daecore.toml``: boolean override.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore._atomic_file import atomic_copy_file
from daecore.daemon._version_util import parse_version_tuple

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


_TRUE_TOKENS = frozenset({'1', 'true', 'yes', 'on'})


def auto_update_enabled(*, config: Any | None = None) -> bool:
    """Resolve whether auto-update is enabled for this daemon.

    Order of precedence (highest first):
      1. ``DAECORE_AUTO_UPDATE`` env var — explicit operator override.
      2. ``[update].auto`` from the loaded config object.
      3. Default ``False`` until the operator opts in.

    The config argument is `Any` because the loaded config is a
    structured object whose shape this module doesn't import (avoids
    a circular dependency with ``daecore.config``).  Reading the
    nested ``update.auto`` attribute via ``getattr`` keeps the
    contract loose.
    """
    # Env presence (set to anything, including empty) wins over config
    # so an operator can force-disable without editing daecore.toml.
    if 'DAECORE_AUTO_UPDATE' in os.environ:
        raw = os.environ['DAECORE_AUTO_UPDATE']
        return raw.strip().lower() in _TRUE_TOKENS
    if config is not None:
        update_section = getattr(config, 'update', None)
        if update_section is not None:
            cfg_value = getattr(update_section, 'auto', None)
            if cfg_value is not None:
                return bool(cfg_value)
    return False


@dataclass
class AutoUpdateCheckResult:
    """Outcome of one scheduler-driven auto-update check."""

    status: str  # deferred | disabled | current | refused | installed | noop | poll_failed | error
    current_version: str
    latest_version: str | None = None
    detail: str = ''
    install_outcome: InstallOutcome | None = None


@dataclass
class UpdateLock:
    """Process-held exclusive lock for one update transaction."""

    path: Path
    _handle: Any
    _unlock: Callable[[int], None]
    _released: bool = False

    def touch(self) -> None:
        """Refresh the lock's mtime without changing ownership or state.

        Legacy, non-authoritative hint only: readers decide "in progress"
        from the JSON ``state``/``pid`` written at acquire time and the
        recorded pid's liveness, never from elapsed mtime. Kept so any
        reader that still glances at mtime sees it move during a long
        install.
        """
        if self._released:
            return
        try:
            os.utime(self.path, None)
        except OSError:
            pass

    def release(self) -> None:
        """Publish the idle state, stale its mtime, and release the OS lock.

        The idle ``state`` is what every reader keys on; the staled mtime
        is a legacy hint only, kept for any reader that predates the
        pid-liveness protocol.
        """
        if self._released:
            return
        try:
            try:
                _write_update_lock_state(
                    self._handle,
                    {'pid': None, 'state': 'idle'},
                )
            except OSError:
                pass
            try:
                stale = time.time() - 3600
                os.utime(self.path, (stale, stale))
            except OSError:
                pass
        finally:
            try:
                self._unlock(self._handle.fileno())
            except OSError:
                pass
            finally:
                self._handle.close()
                self._released = True

    def __enter__(self) -> UpdateLock:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _write_update_lock_state(handle: Any, payload: dict[str, Any]) -> None:
    handle.seek(0)
    handle.write(json.dumps(payload).encode('utf-8'))
    handle.truncate()
    handle.flush()
    os.fsync(handle.fileno())


def acquire_update_lock(lock_path: Path) -> UpdateLock | None:
    """Acquire the persistent update lock without blocking.

    The file is never removed: OS-held ownership prevents concurrent
    updates. The written JSON state (``{"pid": ..., "state": "active"}``)
    is the authoritative signal readers key on -- `mcp_launcher.
    _update_in_progress` and `_manual_update_lock_is_fresh` both check the
    recorded pid's liveness, never the file's mtime. The mtime touch below
    remains only as a best-effort freshness hint for any reader that
    predates the pid-liveness protocol.
    """
    import errno as _errno

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        import msvcrt

        def _lock(fd: int) -> None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

        def _unlock(fd: int) -> None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        def _lock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def _unlock(fd: int) -> None:
            fcntl.flock(fd, fcntl.LOCK_UN)

    flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
    raw_fd = os.open(lock_path, flags, 0o600)
    try:
        handle = os.fdopen(raw_fd, 'r+b')
    except OSError:
        os.close(raw_fd)
        raise

    try:
        handle.seek(0)
        try:
            _lock(handle.fileno())
        except OSError as exc:
            if exc.errno in {_errno.EACCES, _errno.EAGAIN}:
                handle.close()
                return None
            raise
        try:
            _write_update_lock_state(handle, {'pid': os.getpid(), 'state': 'active'})
            os.utime(lock_path, None)
        except OSError:
            try:
                _unlock(handle.fileno())
            finally:
                handle.close()
            raise
    except Exception:
        if not handle.closed:
            handle.close()
        raise
    return UpdateLock(path=lock_path, _handle=handle, _unlock=_unlock)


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


def is_same_major(target: str, current: str) -> bool:
    """Major-version pin: refuse 1.x → 2.x auto-updates.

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
      1. Major-version pin — refuse cross-major updates.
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
    from daecore.paths import home
    return home() / 'runtime'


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

    An already-present target dir is NOT a blanket no-op. It is a true
    ``noop`` only when it is a COMPLETE runtime that ``current`` already
    points at. If the dir is complete but ``current`` points elsewhere — e.g.
    a prior rollback left this build on disk while ``current`` points at the
    rolled-back runtime — it is RE-ADOPTED: the build is reused and ``current``
    is flipped onto it (``installed``). A bare ``noop`` there would report
    success while the old runtime keeps serving, AND a caller GC'ing by the
    returned target could then delete the dir ``current`` actually resolves to
    and brick the pointer — do not "simplify" this back to GC-only handling.
    A dir that exists but is INCOMPLETE (an interrupted install left a venv
    skeleton without daecore) is removed and rebuilt. The pointer is read for
    ``root`` (not the process-global ``current_target()``); this matches the
    pointer the flip writes because every caller passes ``root ==
    home()/runtime`` (the production default flip targets that path regardless
    of its ``link`` argument).
    """
    from daecore.daemon import runtime as _runtime

    root = runtime_root if runtime_root is not None else default_runtime_root()
    target_dir = root / f'daecore-{target_version}'
    # Prior pointer target, captured before any flip so `update.installed`
    # carries the rollback target for `daecore version` consumers.
    current_now = _runtime.pointer_target(root)

    if target_dir.exists() and _runtime_is_complete(target_dir):
        if current_now is not None and _same_path(current_now, target_dir):
            return InstallOutcome(
                status='noop',
                target_dir=target_dir,
                detail=f'already current: {target_dir}',
            )
        # Adopt the existing complete build: skip create/pip, flip onto it.
        # When `current` is broken (points at a deleted dir) this also repairs
        # the pointer to a valid target.
        return _flip_and_emit(
            root, target_dir, target_version,
            prior_dir=current_now, flip_current_symlink=flip_current_symlink,
            detail_verb='adopted existing',
        )

    # Absent, or an INCOMPLETE dir from an interrupted install: (re)build.
    if target_dir.exists():
        _safe_remove_tree(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    create_fn = create_venv if create_venv is not None else _default_create_venv
    pip_fn = pip_install if pip_install is not None else _default_pip_install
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

    return _flip_and_emit(
        root, target_dir, target_version,
        prior_dir=current_now, flip_current_symlink=flip_current_symlink,
        detail_verb='installed',
    )


def _runtime_is_complete(venv_dir: Path) -> bool:
    """True when a runtime dir carries BOTH a daecore console script and a
    python interpreter — the signal that a prior install finished, not just
    that the venv skeleton exists.

    A dir that merely EXISTS is not enough: an install interrupted after the
    venv was created but before daecore's entry points were written leaves
    ``daecore`` absent, and flipping ``current`` onto it would serve a runtime
    with no console script. The daecore console script is written by daecore's
    own install, so its presence is the completion signal — stricter than
    ``runtime.find_repair_target``'s interpreter-only probe. Dependency
    completeness is NOT proven here. On the CLI update path a deps-broken
    runtime fails loudly at the post-flip warm/host steps; the daemon caller
    runs no such steps, so there the launcher's own target re-validation
    (``mcp_launcher._target_has_daecore``) is the net that catches it before a
    daemon spawns against the runtime.
    """
    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    scripts = venv_dir / sub
    return (scripts / f'daecore{suffix}').exists() and (scripts / f'python{suffix}').exists()


def _same_path(a: Path, b: Path) -> bool:
    """Path equality tolerant of symlinks / case / redundant separators —
    resolve both, falling back to a literal compare if resolution fails."""
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def _flip_and_emit(
    root: Path,
    target_dir: Path,
    target_version: str,
    *,
    prior_dir: Path | None,
    flip_current_symlink: Callable[[Path, Path], None] | None,
    detail_verb: str,
) -> InstallOutcome:
    """Flip ``current`` onto ``target_dir`` and record the install event.

    Shared tail of the fresh-build and adopt-existing paths — both end in the
    same atomic flip + stable-relay refresh + ``update.installed`` emit.
    ``prior_dir`` (the pointer's target before the flip) rides the event as
    the rollback target. A flip failure is the one way an otherwise-
    provisioned runtime still fails."""
    flip_fn = (
        flip_current_symlink
        if flip_current_symlink is not None
        else _default_flip_current_symlink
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
    _refresh_stable_relay(target_dir)
    _emit_install_event(
        target_version=target_version,
        target_dir=target_dir,
        prior_dir=prior_dir,
    )
    return InstallOutcome(
        status='installed',
        target_dir=target_dir,
        detail=f'{detail_verb} {target_version} at {target_dir}',
    )


def _refresh_stable_relay(target_dir: Path) -> None:
    """Re-copy the just-flipped runtime's ``mcp_relay.py`` to the stable,
    GC-immune path host MCP configs point at (``daecore.paths.relay_script_path``).

    Runs on EVERY successful flip -- the interactive ``daecore update`` CLI
    path and the scheduler-driven background auto-update alike, since both
    share this tail (``install_side_by_side`` -> ``_flip_and_emit``) -- so a
    relay-code change ships and stays protocol-compatible with the swapped
    daemon even when no ``daecore setup`` subprocess runs afterward (the
    background auto-update path never runs one).

    Located by path arithmetic under ``target_dir``, never by import: this
    process may still have an OLDER runtime's modules loaded, so ``import
    daecore.scripts.mcp_relay`` here could silently resolve to the WRONG
    copy -- and the relay module itself must stay import-free of ``daecore``
    regardless of who is copying it. Mirrors ``_seed_dist_version``'s
    Windows/POSIX site-packages discovery.

    Best-effort: any I/O failure here must never fail an otherwise-successful
    install -- the stable relay path is a robustness enhancement, not an
    install prerequisite. The copy itself is atomic (see
    :func:`daecore._atomic_file.atomic_copy_file`) so a daemon reading the stable path mid-refresh
    never observes a half-written file, and an interrupted refresh never
    corrupts the relay the just-swapped daemon is still serving through.
    """
    site_dirs = [target_dir / 'Lib' / 'site-packages']  # Windows venv layout
    try:
        site_dirs.extend(sorted((target_dir / 'lib').glob('python*/site-packages')))  # POSIX
    except OSError:
        pass
    source = None
    for site in site_dirs:
        candidate = site / 'daecore' / 'scripts' / 'mcp_relay.py'
        if candidate.is_file():
            source = candidate
            break
    if source is None:
        return
    try:
        from daecore.paths import relay_script_path
        dest = relay_script_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    atomic_copy_file(source, dest)


def run_auto_update_check(
    *,
    config: Any | None = None,
    current_version: str | None = None,
    urlopen: Callable[..., Any] | None = None,
    install: Callable[..., InstallOutcome] | None = None,
    now: float | None = None,
) -> AutoUpdateCheckResult:
    """Poll PyPI and install a side-by-side runtime when policy allows.

    The scheduler calls this function. It is intentionally self-contained
    and injection-friendly so tests never touch the network or spawn pip.
    An `update.lock` actively held by a live manual `daecore update` --
    checked by pid liveness, never by mtime -- short-circuits to
    `status='deferred'` before any network poll, so a background check
    can never race the venv replacement a manual update is in the middle
    of.
    """
    resolved_current = current_version or _current_package_version()
    if _manual_update_lock_is_fresh():
        return AutoUpdateCheckResult(
            status='deferred',
            current_version=resolved_current,
            detail='a manual update holds update.lock',
        )
    if not auto_update_enabled(config=config):
        return AutoUpdateCheckResult(
            status='disabled',
            current_version=resolved_current,
            detail='auto-update disabled',
        )

    poll = poll_pypi_latest(urlopen=urlopen, now=now)
    if poll.error:
        _emit_update_event(
            'update.poll_failed',
            'warn',
            current_version=resolved_current,
            detail=poll.error,
            action_hint='check network access; the daemon will retry on the next scheduler cycle',
        )
        return AutoUpdateCheckResult(
            status='poll_failed',
            current_version=resolved_current,
            latest_version=poll.latest_version,
            detail=poll.error,
        )
    latest = poll.latest_version
    if latest is None:
        return AutoUpdateCheckResult(
            status='current',
            current_version=resolved_current,
            detail='no version returned by PyPI',
        )
    if parse_version_tuple(latest) <= parse_version_tuple(resolved_current):
        return AutoUpdateCheckResult(
            status='current',
            current_version=resolved_current,
            latest_version=latest,
            detail='already current',
        )

    policy = evaluate_install_policy(
        current_version=resolved_current,
        target_version=latest,
        release_age_sec=poll.release_age_sec,
    )
    if not policy.allowed:
        _emit_update_event(
            'update.refused',
            'info',
            current_version=resolved_current,
            target_version=latest,
            detail=policy.reason or 'install policy refused target',
        )
        return AutoUpdateCheckResult(
            status='refused',
            current_version=resolved_current,
            latest_version=latest,
            detail=policy.reason or '',
        )

    install_fn = install or install_side_by_side
    from daecore.paths import home
    update_lock = acquire_update_lock(home() / 'update.lock')
    if update_lock is None:
        return AutoUpdateCheckResult(
            status='deferred',
            current_version=resolved_current,
            latest_version=latest,
            detail='update lock held',
        )
    try:
        update_lock.touch()
        outcome = install_fn(target_version=latest)
    finally:
        update_lock.release()
    if outcome.status == 'installed':
        _emit_update_event(
            'update.pending_restart',
            'info',
            current_version=resolved_current,
            target_version=latest,
            target_dir=str(outcome.target_dir) if outcome.target_dir is not None else None,
            action_hint='restart or reconnect the MCP client to attach through the new runtime',
        )
    elif outcome.status == 'error':
        _emit_update_event(
            'update.install_failed',
            'error',
            current_version=resolved_current,
            target_version=latest,
            detail=outcome.detail,
            action_hint='run daecore doctor --fix and retry daecore update',
        )
    return AutoUpdateCheckResult(
        status=outcome.status,
        current_version=resolved_current,
        latest_version=latest,
        detail=outcome.detail,
        install_outcome=outcome,
    )


def _update_lock_pid_is_alive(pid: int) -> bool:
    """Liveness probe for the pid recorded in `update.lock`'s JSON state.

    Mirrors `mcp_launcher._update_lock_pid_is_alive` -- duplicated rather
    than imported. `mcp_launcher` is a thin, stdlib-only launcher that
    must never import this (or any) daemon module, and this reader must
    not import the launcher script either, so each side keeps its own
    copy; keep the two bodies in sync if either changes.

    Deliberately separate from a PROCESS_QUERY_LIMITED_INFORMATION-based
    helper elsewhere in the codebase (`mcp_launcher._process_alive`,
    `storage.janitor._pid_alive`): those treat a Windows ACCESS_DENIED as
    "alive" -- a carve-out for daemons a sandboxed MCP host cannot
    inspect. An update-lock holder is always this daemon's own spawned
    updater (same user), so the minimal SYNCHRONIZE right is enough and a
    plain OpenProcess failure means dead; no ACCESS_DENIED carve-out
    applies here.

    Windows: `OpenProcess(SYNCHRONIZE, False, pid)` -- a nonzero handle
    means the pid is a live process (closed immediately; this is a probe,
    not a retained handle). Never `os.kill` on Windows: signal 0 there can
    actually terminate the target instead of merely probing it.

    POSIX: `os.kill(pid, 0)` -- `ProcessLookupError` means the pid is
    gone, `PermissionError` means it exists but signaling it needs a
    privilege this process lacks (still alive), and a clean return also
    means alive.
    """
    if pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        synchronize = 0x00100000  # SYNCHRONIZE -- minimal right, just probing liveness
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_update_lock_state(lock_path: Path) -> dict | None:
    """Parse `update.lock`'s JSON payload, or None if absent/corrupt.

    Never mutates or removes the file -- `acquire_update_lock`/`UpdateLock`
    own the lock's lifecycle end to end; a reader that unlinked on a parse
    miss could let a second updater create+lock a NEW inode while the
    first is still mid-install.
    """
    try:
        return json.loads(lock_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _manual_update_lock_is_fresh() -> bool:
    """True while a manual `daecore update` appears to be actively in flight.

    Despite the name (kept for call-site and test-monkeypatch
    compatibility), this is no longer an mtime-freshness check -- it is a
    pid-liveness check. Reads `~/.daecore/update.lock`'s JSON state
    without mutating or unlinking it: reaping a lock left behind by a
    crashed updater is `mcp_launcher._update_in_progress`'s job on its own
    read path, not this guard's, and it too never unlinks -- the OS
    already released a dead holder's lock, so the inode is harmless.

    A lock reads as held by a live update IFF its JSON ``state`` is
    ``"active"`` AND the recorded pid is still alive
    (`_update_lock_pid_is_alive`). A crashed updater leaves `state:
    active` behind with a pid that no longer runs -- that reads False
    here regardless of how old the file's mtime is, so a fresh
    `acquire_update_lock` right after this check succeeds immediately
    instead of waiting out a fixed age window. An idle, absent, or
    unparseable lock also reads False.
    """
    from daecore.paths import home
    state = _read_update_lock_state(home() / 'update.lock')
    if not isinstance(state, dict) or state.get('state') != 'active':
        return False
    try:
        pid = int(state.get('pid'))
    except (TypeError, ValueError):
        return False
    return _update_lock_pid_is_alive(pid)


def _current_package_version() -> str:
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return '0.0.0'


SEED_ENV_VAR = 'DAECORE_SEED_VENV'
"""Set by the pipx entry stub when it re-execs into the active runtime: the
absolute path of the seed venv the invocation came through.

The redirect otherwise hides external package-manager updates forever: after
a `pipx upgrade`/`pipx install --force` the seed carries new code but
`runtime/current` still names the old runtime, every invocation lands in the
old code, and fingerprint detection runs THERE — where the stored
fingerprints match its own package, so nothing reads as drifted. Carrying
the seed identity across the redirect lets the running runtime compare
versions and report the drift; convergence stays on the managed path
(`daecore update` installs side-by-side and flips as usual)."""


@dataclass(frozen=True)
class SeedDrift:
    """The pipx seed carries a NEWER base version than the active runtime.

    Only the newer direction is drift: an external install put code in the
    seed that the pointer redirect hides. The seed being OLDER is the
    designed steady state of side-by-side updates — the managed updater
    flips ``runtime/current`` and never touches the seed venv, so after the
    first update the seed trails the runtime for the install's lifetime.
    Reporting that would WARN forever with a "fix" that cannot converge it.
    """

    seed_version: str
    active_version: str


def _base_version(version: str) -> str:
    """PEP 440 public part. A `+local` label (e.g. the `+src<hash>` a
    source-tree install stamps) names a variant of the SAME release, so it
    never counts as seed drift."""
    return version.split('+', 1)[0]


def _seed_dist_version(venv: Path) -> str | None:
    """Version of the daecore distribution installed in ``venv``, read from
    the ``daecore-<version>.dist-info`` directory name under site-packages.

    A pure filesystem probe: nothing is executed or imported from the
    foreign venv, so a newer (or broken) seed can never crash the running
    process. None when the venv or its dist-info cannot be found.
    """
    candidates = [venv / 'Lib' / 'site-packages']  # Windows venv layout
    try:
        candidates.extend(sorted((venv / 'lib').glob('python*/site-packages')))  # POSIX
    except OSError:
        pass
    for site in candidates:
        try:
            infos = sorted(site.glob('daecore-*.dist-info'))
        except OSError:
            continue
        for info in infos:
            version = info.name[len('daecore-'):-len('.dist-info')]
            if version:
                return version
    return None


def detect_seed_drift(environ: dict | None = None) -> SeedDrift | None:
    """Detect a pipx seed whose base version is NEWER than the running runtime.

    Returns None when the process was not launched through the entry stub
    (``DAECORE_SEED_VENV`` unset — direct venv runs, ``python -m daecore``,
    tests), when the seed version cannot be read or ordered, or when the
    seed is the same release or older. Older-or-equal is not drift: the
    managed updater advances the runtime and never the seed, so the seed
    trailing the runtime is the permanent steady state after the first
    update — only a NEWER seed means an external install landed code the
    pointer redirect would otherwise hide forever.
    """
    env = environ if environ is not None else os.environ
    seed_path = (env.get(SEED_ENV_VAR) or '').strip()
    if not seed_path:
        return None
    seed_version = _seed_dist_version(Path(seed_path))
    if not seed_version:
        return None
    active = _current_package_version()
    if _base_version(seed_version) == _base_version(active):
        return None
    try:
        seed_newer = (
            parse_version_tuple(_base_version(seed_version))
            > parse_version_tuple(_base_version(active))
        )
    except Exception:  # noqa: BLE001 — unorderable versions cannot claim drift
        return None
    if not seed_newer:
        return None
    return SeedDrift(seed_version=seed_version, active_version=active)


def _emit_update_event(kind: str, level: str, **fields) -> None:
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001
        pass


def _emit_install_event(
    *,
    target_version: str,
    target_dir: Path,
    prior_dir: Path | None = None,
) -> None:
    """Record a successful side-by-side install to daemon_events.jsonl.

    ``daecore version`` consumes these records for update history.
    Best-effort: a failed write does not roll back the install
    — the on-disk venv is the durable artifact.

    When the install replaced a previously-active target, ``prior_dir``
    surfaces as the rollback target on the event record.
    """
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(
            'update.installed',
            'info',
            target_version=target_version,
            target_dir=str(target_dir),
            prior_dir=str(prior_dir) if prior_dir is not None else None,
        )
    except Exception:  # noqa: BLE001
        pass


def read_update_history(
    *,
    events_path: Path | None = None,
    limit: int = 5,
) -> list[dict]:
    """Return the most recent update events (newest first).

    Reads ``~/.daecore/daemon_events.jsonl`` (or the override path) and
    returns up to ``limit`` records whose ``kind`` starts with
    ``update.`` — or the retired ``upgrade.`` spelling, accepted at read
    time because persisted history predating the rename is never
    rewritten.  Malformed lines are skipped silently — the history
    surface must never crash ``daecore version`` for a corrupt log.
    """
    if events_path is None:
        from daecore.paths import home
        events_path = home() / 'daemon_events.jsonl'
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
            if isinstance(record, dict) and str(record.get('kind', '')).startswith(('update.', 'upgrade.')):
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
    """Production default — delegate to ``runtime.flip_to``.

    The ``link`` parameter is vestigial under this default: ``runtime.flip_to``
    resolves the pointer path itself (``home() / 'runtime' / 'current'``).
    Tests that inject a custom flip via ``flip_current_symlink=`` keep
    the ``(link, target)`` calling convention; the seam is preserved
    purely for that ergonomic.
    """
    from daecore.daemon import runtime as _runtime
    _runtime.flip_to(target)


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
    'AutoUpdateCheckResult',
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
    'read_update_history',
    'run_auto_update_check',
]
