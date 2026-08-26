"""Explicit runtime updates and passive release awareness.

Only ``daecore update`` may install code. The daemon may refresh a bounded
release notice in the background, but that path can only update
``~/.daecore/update-state.json``; it cannot build, flip, restart, or otherwise
change a runtime. The same module owns the side-by-side install primitive used
by the explicit command so runtime replacement still has one implementation.

In-place ``pipx upgrade`` would overwrite the running venv on disk;
Python's lazy module loading means the running daemon would hit
``ModuleNotFoundError`` on any not-yet-imported module (drainer,
cognitive layer, error paths) and crash instead of draining cleanly.
Side-by-side is the only safe install pattern. ``DAECORE_UPDATE_CHECK=0``
disables passive release checks and notices only; it never changes the
behavior of an explicit update.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore._atomic_file import atomic_copy_file, atomic_write_bytes
from daecore.daemon._version_util import parse_version_tuple
from daecore.daemon.filelock import (
    HeldFileLock,
    acquire_held_lock,
    pid_is_alive,
    read_lock_state,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.subprocesses import no_window_kwargs

PYPI_JSON_URL = 'https://pypi.org/pypi/daecore/json'
"""PyPI's per-project JSON metadata endpoint for daecore."""

POLL_TIMEOUT_SEC: float = 10.0
"""HTTP timeout for the PyPI poll.  Kept short so a network blip does
not stall the daemon's bootstrap path."""

DEFAULT_POLL_INTERVAL_SEC: float = 24 * 3600
"""Minimum interval between passive release checks and human notices."""

UPDATE_STATE_SCHEMA_VERSION = 1
CHANGELOG_URL = 'https://github.com/tuan-hg/daecore/blob/main/CHANGELOG.md'


class UpdateStateError(ValueError):
    """The sole persisted update-state record is malformed or unsupported."""


@dataclass(frozen=True)
class UpdateState:
    """Installed-source provenance plus passive notice timing.

    ``source_hash`` includes dirty local-tree bytes and is used only by an
    explicit update's exact no-op check. ``source_revision`` is the committed
    Git revision used by passive notices, so uncommitted edits are never
    advertised as a release.
    """

    source_kind: str
    installed_version: str
    runtime_target: str
    source_path: str | None = None
    source_hash: str | None = None
    source_revision: str | None = None
    checked_at: float | None = None
    latest_version: str | None = None
    latest_revision: str | None = None
    check_error: str | None = None
    human_notified_at: float | None = None
    human_notified_target: str | None = None


def acquire_update_lock(lock_path: Path) -> HeldFileLock | None:
    """Acquire the persistent update lock without blocking.

    The file is never removed: OS-held ownership prevents concurrent
    updates. The written JSON state (``{"pid": ..., "state": "active"}``)
    is the authoritative signal readers key on -- `mcp_launcher.
    _update_in_progress` and :func:`update_in_progress` both check the
    recorded pid's liveness, never the file's mtime. The mtime touch below
    remains only as a best-effort freshness hint for any reader that
    predates the pid-liveness protocol.
    """
    lock = acquire_held_lock(lock_path)
    if lock is not None:
        lock.touch()
    return lock


@dataclass(frozen=True)
class VersionPollResult:
    """Latest stable PyPI release, or a fail-soft poll error."""

    latest_version: str | None
    error: str | None = None


_STABLE_RELEASE_RE = re.compile(
    r'^(?:(?P<epoch>[0-9]+)!)?'
    r'(?P<release>[0-9]+(?:\.[0-9]+)*)'
    r'(?:\.post(?P<post>[0-9]+))?$',
    re.IGNORECASE,
)


def _stable_release_key(version: str) -> tuple[int, tuple[int, ...], int] | None:
    """Comparable key for Daecore's stable numeric PyPI versions.

    Pre/dev/rc/local versions intentionally return ``None``. Daecore publishes
    numeric releases (with an optional PEP 440 post release); accepting a wider
    grammar here would risk presenting a prerelease as the normal update.
    """
    match = _STABLE_RELEASE_RE.fullmatch(version.strip())
    if match is None:
        return None
    release = [int(part) for part in match.group('release').split('.')]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    return (
        int(match.group('epoch') or 0),
        tuple(release),
        int(match.group('post')) if match.group('post') is not None else -1,
    )


def poll_pypi_latest(
    *,
    url: str = PYPI_JSON_URL,
    timeout_sec: float = POLL_TIMEOUT_SEC,
    urlopen: Callable[..., Any] | None = None,
) -> VersionPollResult:
    """Query PyPI for the newest non-yanked stable Daecore release.

    Network and shape errors are data, not exceptions, so a passive check can
    never crash daemon startup. ``urllib`` stays function-local: ordinary CLI
    commands may read notice state and must not pay the HTTP stack's import cost.

    ``urlopen`` is injectable for tests — production code uses
    ``urllib.request.urlopen`` from the stdlib (zero extra deps).
    """
    import urllib.error
    import urllib.request

    opener = urlopen if urlopen is not None else urllib.request.urlopen
    try:
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'daecore-release-check/1'},
        )
        with opener(req, timeout=timeout_sec) as resp:
            body = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return VersionPollResult(latest_version=None, error=f'pypi-unreachable: {exc}')

    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError) as exc:
        return VersionPollResult(latest_version=None, error=f'pypi-parse: {exc}')

    if not isinstance(data, dict):
        return VersionPollResult(latest_version=None, error='pypi-shape: expected object')
    releases = data.get('releases')
    candidates: list[tuple[tuple[int, tuple[int, ...], int], str]] = []
    if isinstance(releases, dict):
        for version, files in releases.items():
            key = _stable_release_key(version) if isinstance(version, str) else None
            if key is None or not isinstance(files, list) or not files:
                continue
            if not any(isinstance(row, dict) and not bool(row.get('yanked')) for row in files):
                continue
            candidates.append((key, version))
    if not candidates and (not isinstance(releases, dict) or not releases):
        info = data.get('info')
        latest = info.get('version') if isinstance(info, dict) else None
        key = _stable_release_key(latest) if isinstance(latest, str) else None
        if key is not None:
            candidates.append((key, latest))
    if not candidates:
        return VersionPollResult(
            latest_version=None,
            error='pypi-shape: no stable release',
        )
    return VersionPollResult(latest_version=max(candidates)[1])


_UPDATE_STATE_FIELDS = frozenset({
    'schema_version',
    'source_kind',
    'installed_version',
    'runtime_target',
    'source_path',
    'source_hash',
    'source_revision',
    'checked_at',
    'latest_version',
    'latest_revision',
    'check_error',
    'human_notified_at',
    'human_notified_target',
})


def update_state_path() -> Path:
    from daecore.paths import home
    return home() / 'update-state.json'


def _optional_string(value: object, *, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise UpdateStateError(f'update state {field} must be a non-empty string or null')
    return value


def _optional_timestamp(value: object, *, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        raise UpdateStateError(f'update state {field} must be a non-negative number or null')
    return float(value)


def _state_from_mapping(value: object) -> UpdateState:
    if not isinstance(value, dict) or set(value) != _UPDATE_STATE_FIELDS:
        raise UpdateStateError('update state has an unsupported shape')
    if value.get('schema_version') != UPDATE_STATE_SCHEMA_VERSION:
        raise UpdateStateError('update state schema is unsupported')
    source_kind = value.get('source_kind')
    if source_kind not in {'published', 'local'}:
        raise UpdateStateError('update state source_kind must be published or local')
    installed_version = _optional_string(
        value.get('installed_version'), field='installed_version',
    )
    runtime_target = _optional_string(value.get('runtime_target'), field='runtime_target')
    if installed_version is None or runtime_target is None:
        raise UpdateStateError(
            'update state installed_version and runtime_target are required'
        )
    state = UpdateState(
        source_kind=source_kind,
        installed_version=installed_version,
        runtime_target=runtime_target,
        source_path=_optional_string(value.get('source_path'), field='source_path'),
        source_hash=_optional_string(value.get('source_hash'), field='source_hash'),
        source_revision=_optional_string(
            value.get('source_revision'), field='source_revision',
        ),
        checked_at=_optional_timestamp(value.get('checked_at'), field='checked_at'),
        latest_version=_optional_string(
            value.get('latest_version'), field='latest_version',
        ),
        latest_revision=_optional_string(
            value.get('latest_revision'), field='latest_revision',
        ),
        check_error=_optional_string(value.get('check_error'), field='check_error'),
        human_notified_at=_optional_timestamp(
            value.get('human_notified_at'), field='human_notified_at',
        ),
        human_notified_target=_optional_string(
            value.get('human_notified_target'), field='human_notified_target',
        ),
    )
    if source_kind == 'local':
        if state.source_path is None or state.source_hash is None:
            raise UpdateStateError('local update state requires source_path and source_hash')
        if state.latest_version is not None:
            raise UpdateStateError('local update state cannot carry latest_version')
    elif any((state.source_path, state.source_hash, state.source_revision, state.latest_revision)):
        raise UpdateStateError('published update state cannot carry local-source fields')
    return state


def _state_mapping(state: UpdateState) -> dict[str, object]:
    return {
        'schema_version': UPDATE_STATE_SCHEMA_VERSION,
        'source_kind': state.source_kind,
        'installed_version': state.installed_version,
        'runtime_target': state.runtime_target,
        'source_path': state.source_path,
        'source_hash': state.source_hash,
        'source_revision': state.source_revision,
        'checked_at': state.checked_at,
        'latest_version': state.latest_version,
        'latest_revision': state.latest_revision,
        'check_error': state.check_error,
        'human_notified_at': state.human_notified_at,
        'human_notified_target': state.human_notified_target,
    }


def direct_artifact_origin(dist_name: str = 'daecore') -> str | None:
    """Name the exact artifact this distribution came from, or ``None`` when a
    package index resolved it.

    PEP 610 has the installer record ``direct_url.json`` for a distribution
    installed from a path, archive, or direct URL and omit it for one an index
    resolved. Its absence is therefore the only positive evidence that a
    registry update would replace like with like — and absence has to be
    established directly, because ``read_text`` reports a file it could not
    open exactly as it reports one that is not there. Anything short of proven
    absence is named as a direct artifact: an update that cannot prove index
    provenance must not assume it.
    """
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution(dist_name)
        recorded = dist.read_text('direct_url.json')
    except (PackageNotFoundError, OSError):
        return 'a source with no installed distribution metadata'
    if not recorded:
        metadata_dir = getattr(dist, '_path', None)
        if metadata_dir is None:
            return 'a source whose provenance cannot be read'
        # Absence is proven by listing the metadata directory, not by an
        # `.exists()` probe: that probe answers False for a directory it
        # cannot traverse, which would read a locked-down local install
        # as an index one. A listing that fails proves nothing about
        # absence, and refuses.
        try:
            recorded_names = {
                entry.name for entry in Path(metadata_dir).iterdir()
            }
        except OSError:
            return 'a source whose provenance cannot be read'
        if 'direct_url.json' in recorded_names:
            return 'a local artifact whose recorded origin will not open'
        return None
    try:
        payload = json.loads(recorded)
    except json.JSONDecodeError:
        payload = None
    # Valid JSON that is not an object parses cleanly and has no `url`;
    # reading it as one would raise out of a refusal path.
    url = payload.get('url') if isinstance(payload, dict) else None
    return url if isinstance(url, str) and url else 'an unnamed local artifact'


def read_update_state(path: Path | None = None) -> UpdateState | None:
    target = path or update_state_path()
    try:
        raw = target.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise UpdateStateError(f'update state is unreadable: {exc}') from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise UpdateStateError(f'update state is invalid JSON: {exc}') from exc
    return _state_from_mapping(value)


def write_update_state(state: UpdateState, path: Path | None = None) -> None:
    """Atomically publish the one update-state record under config authority."""
    # Validate caller-constructed values through the same strict reader path.
    payload = _state_mapping(state)
    _state_from_mapping(payload)
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        target = path or update_state_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = (
            json.dumps(payload, sort_keys=True, separators=(',', ':')) + '\n'
        ).encode('utf-8')
        if not atomic_write_bytes(target, encoded):
            raise OSError(f'could not atomically publish {target}')


def committed_revision(source_path: str | Path) -> str | None:
    """Return a local source tree's committed Git revision, never dirty bytes."""
    try:
        proc = subprocess.run(
            ['git', '-C', str(Path(source_path)), 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=5,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    revision = proc.stdout.strip()
    return revision if proc.returncode == 0 and re.fullmatch(r'[0-9a-fA-F]{40,64}', revision) else None


def passive_update_checks_enabled() -> bool:
    from daecore import envconf
    return bool(envconf.get('DAECORE_UPDATE_CHECK'))


def version_is_newer(target: str, current: str) -> bool:
    target_key = _stable_release_key(target)
    current_key = _stable_release_key(current)
    if target_key is not None and current_key is not None:
        return target_key > current_key
    try:
        return parse_version_tuple(target) > parse_version_tuple(current)
    except Exception:  # noqa: BLE001 - malformed external metadata cannot claim an update
        return False


def _provenance_key(state: UpdateState | None) -> tuple[object, ...] | None:
    if state is None:
        return None
    return (
        state.source_kind,
        state.installed_version,
        state.runtime_target,
        state.source_path,
        state.source_hash,
        state.source_revision,
    )


def _newer_committed_revision(
    source_path: str | Path,
    installed_revision: str | None,
) -> tuple[str | None, str | None]:
    """Return HEAD only when it descends from the installed local revision."""
    latest = committed_revision(source_path)
    if latest is None:
        return None, 'local source revision unavailable'
    if installed_revision is None:
        return None, 'installed local source revision unavailable'
    if latest == installed_revision:
        return None, None
    try:
        probe = subprocess.run(
            [
                'git', '-C', str(Path(source_path)),
                'merge-base', '--is-ancestor', installed_revision, latest,
            ],
            capture_output=True,
            timeout=5,
            **no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, 'local source ancestry unavailable'
    if probe.returncode == 0:
        return latest, None
    if probe.returncode == 1:
        return None, None
    return None, 'installed local source revision is unavailable in the source tree'


def _initial_published_state() -> UpdateState:
    from daecore.daemon import runtime

    target = runtime.current_target() or Path(sys.executable).resolve().parent.parent
    return UpdateState(
        source_kind='published',
        installed_version=_current_package_version(),
        runtime_target=str(target),
    )


def refresh_release_notice(
    *,
    now: float | None = None,
    urlopen: Callable[..., Any] | None = None,
) -> bool:
    """Refresh passive notice state without ever installing code.

    The network/Git probe runs before taking ``update.lock``. Publication then
    re-reads provenance under the lock and drops a stale result if an explicit
    update changed the active source while the probe was in flight.
    """
    if not passive_update_checks_enabled():
        return False
    observed_at = time.time() if now is None else float(now)
    try:
        prior = read_update_state()
    except UpdateStateError:
        return False
    state = prior or _initial_published_state()
    if state.checked_at is not None and observed_at - state.checked_at < DEFAULT_POLL_INTERVAL_SEC:
        return False

    if state.source_kind == 'local':
        latest_revision, check_error = _newer_committed_revision(
            state.source_path or '',
            state.source_revision,
        )
        candidate = replace(
            state,
            checked_at=observed_at,
            latest_revision=latest_revision,
            check_error=check_error,
        )
    else:
        poll = poll_pypi_latest(urlopen=urlopen)
        candidate = replace(
            state,
            checked_at=observed_at,
            latest_version=(
                poll.latest_version
                if poll.latest_version is not None
                and version_is_newer(poll.latest_version, state.installed_version)
                else None
            ),
            check_error=poll.error,
        )

    from daecore.paths import home
    lock = acquire_update_lock(home() / 'update.lock')
    if lock is None:
        return False
    try:
        try:
            current = read_update_state()
        except UpdateStateError:
            return False
        if _provenance_key(current) != _provenance_key(prior):
            return False
        write_update_state(candidate)
        return True
    finally:
        lock.release()


def _notice_target(state: UpdateState) -> str | None:
    return state.latest_revision if state.source_kind == 'local' else state.latest_version


def _release_notice_text(state: UpdateState, *, agent: bool) -> str | None:
    target = _notice_target(state)
    if target is None:
        return None
    if state.source_kind == 'local':
        summary = (
            'The recorded Daecore source tree has a newer committed revision '
            f'({target[:12]}).'
        )
    else:
        summary = (
            f'Daecore {target} is available; this runtime is '
            f'{state.installed_version}.'
        )
    if agent:
        return (
            f'{summary} Inform the operator; do not install it without an '
            f'explicit request. The update command is `daecore update`. '
            f'Release notes: {CHANGELOG_URL}'
        )
    return f'{summary} Release notes: {CHANGELOG_URL}'


def claim_human_release_notice(*, now: float | None = None) -> str | None:
    """Claim and return at most one interactive release notice per day."""
    if not passive_update_checks_enabled():
        return None
    observed_at = time.time() if now is None else float(now)
    try:
        state = read_update_state()
    except UpdateStateError:
        return None
    if state is None or _notice_target(state) is None:
        return None
    if (
        state.human_notified_at is not None
        and observed_at - state.human_notified_at < DEFAULT_POLL_INTERVAL_SEC
    ):
        return None

    from daecore.paths import home
    lock = acquire_update_lock(home() / 'update.lock')
    if lock is None:
        return None
    try:
        try:
            current = read_update_state()
        except UpdateStateError:
            return None
        if current is None or _provenance_key(current) != _provenance_key(state):
            return None
        target = _notice_target(current)
        if target is None:
            return None
        if (
            current.human_notified_at is not None
            and observed_at - current.human_notified_at < DEFAULT_POLL_INTERVAL_SEC
        ):
            return None
        message = _release_notice_text(current, agent=False)
        write_update_state(replace(
            current,
            human_notified_at=observed_at,
            human_notified_target=target,
        ))
        return message
    finally:
        lock.release()


def agent_release_notice() -> str | None:
    """Read the current release notice for one host-bound agent session."""
    if not passive_update_checks_enabled():
        return None
    try:
        state = read_update_state()
    except UpdateStateError:
        return None
    return _release_notice_text(state, agent=True) if state is not None else None


_NOTICE_REFRESH_LOCK = threading.Lock()


def start_release_notice_refresh():
    """Start one fail-soft passive refresh thread and return immediately."""
    if not passive_update_checks_enabled():
        return None

    def _run() -> None:
        if not _NOTICE_REFRESH_LOCK.acquire(blocking=False):
            return
        try:
            refresh_release_notice()
        except Exception:  # noqa: BLE001 - passive awareness never affects daemon health
            pass
        finally:
            _NOTICE_REFRESH_LOCK.release()

    thread = threading.Thread(
        target=_run,
        name='daecore-release-check',
        daemon=True,
    )
    thread.start()
    return thread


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
    # 'installed' | 'adopted-existing' | 'staged' | 'noop' | 'error'
    operation: str = 'installed'


def install_side_by_side(
    *,
    target_version: str,
    runtime_root: Path | None = None,
    requirement_version: str | None = None,
    create_venv: Callable[[Path], None] | None = None,
    pip_install: Callable[[Path, str], None] | None = None,
    pre_activate: Callable[[Path], None] | None = None,
    flip_current_symlink: Callable[[Path, Path], None] | None = None,
    activate: bool = True,
) -> InstallOutcome:
    """Provision a side-by-side venv and flip the ``current`` symlink.

    ``activate=False`` stages only: the candidate is built (or adopted) and
    fully validated but the ``current`` pointer never moves — the outcome
    carries operation ``'staged'`` and the caller owns recording the pending
    candidate and its eventual paired activation.

    ``target_version`` names the runtime DIRECTORY; ``requirement_version``
    is what pip is asked to resolve, defaulting to the same string. They
    diverge for an accelerator flavor: the directory must be distinct per
    flavor (``daecore-1.2.3+cuda``), while the flavor is applied by a
    separate provider install afterwards and is not part of any published
    requirement — asking pip for ``daecore==1.2.3+cuda`` can only fail.

    The callables (``create_venv``, ``pip_install``, ``pre_activate``,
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
        validation_error = _pre_activation_error(target_dir, pre_activate)
        if validation_error is not None:
            return validation_error
        if current_now is not None and _same_path(current_now, target_dir):
            return InstallOutcome(
                status='noop',
                target_dir=target_dir,
                detail=f'already current: {target_dir}',
                operation='noop',
            )
        if not activate:
            return InstallOutcome(
                status='installed',
                target_dir=target_dir,
                detail=f'staged existing candidate: {target_dir}',
                operation='staged',
            )
        # Adopt the existing complete build: skip create/pip, flip onto it.
        # When `current` is broken (points at a deleted dir) this also repairs
        # the pointer to a valid target.
        return _flip_and_emit(
            root, target_dir, target_version,
            prior_dir=current_now, flip_current_symlink=flip_current_symlink,
            operation='adopted-existing',
        )

    # Absent, or an INCOMPLETE dir from an interrupted install: (re)build.
    if target_dir.exists():
        _safe_remove_tree(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    create_fn = create_venv if create_venv is not None else _default_create_venv
    pip_fn = pip_install if pip_install is not None else _default_pip_install
    requirement = (
        requirement_version if requirement_version is not None else target_version
    )
    try:
        create_fn(target_dir)
        pip_fn(target_dir, requirement)
    except Exception as exc:  # noqa: BLE001
        # Best-effort cleanup: failed install must leave no half-built dir.
        _safe_remove_tree(target_dir)
        return InstallOutcome(
            status='error',
            target_dir=None,
            detail=f'install failed: {exc}',
            operation='error',
        )

    validation_error = _pre_activation_error(target_dir, pre_activate)
    if validation_error is not None:
        _safe_remove_tree(target_dir)
        return InstallOutcome(
            status='error',
            target_dir=None,
            detail=validation_error.detail,
            operation='error',
        )

    if not activate:
        return InstallOutcome(
            status='installed',
            target_dir=target_dir,
            detail=f'staged candidate: {target_dir}',
            operation='staged',
        )
    return _flip_and_emit(
        root, target_dir, target_version,
        prior_dir=current_now, flip_current_symlink=flip_current_symlink,
        operation='installed',
    )


def _pre_activation_error(
    target_dir: Path,
    pre_activate: Callable[[Path], None] | None,
) -> InstallOutcome | None:
    """Run the caller's readiness gate before any current-pointer flip."""
    if pre_activate is None:
        return None
    try:
        pre_activate(target_dir)
    except Exception as exc:  # noqa: BLE001
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=f'pre-activation validation failed: {exc}',
            operation='error',
        )
    return None


def validate_runtime_candidate(venv_dir: Path) -> None:
    """Fail unless a candidate loads this installation and has clean deps.

    The probe runs in the candidate interpreter. The updater itself is still
    executing old in-memory code, so importing in-process would validate the
    wrong runtime. The candidate receives the exact live home and must load its
    configuration authority and workspace registry before activation;
    validating an empty bootstrap home would not prove that the promoted
    runtime can serve the installation it is about to own.
    """
    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    python = venv_dir / sub / f'python{suffix}'
    import_probe = (
        'from daecore.config import _load_daemon_config\n'
        'from mcp.server.mcpserver import MCPServer\n'
        '_load_daemon_config()\n'
        'import daecore.server as server\n'
        'assert isinstance(server.mcp, MCPServer), type(server.mcp)\n'
    )
    checks = (
        ([str(python), '-c', import_probe], 'server import'),
        ([str(python), '-m', 'pip', 'check'], 'dependency check'),
    )
    from daecore.paths import home

    probe_env = os.environ.copy()
    probe_env.pop('PYTHONPATH', None)
    probe_env.pop('PYTHONHOME', None)
    probe_env['DAECORE_HOME'] = str(home())
    for command, label in checks:
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=120,
                env=probe_env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'{label} could not run: {exc}') from exc
        if proc.returncode != 0:
            detail = ((proc.stdout or '') + (proc.stderr or '')).strip()
            if len(detail) > 2000:
                detail = detail[-2000:]
            raise RuntimeError(
                f'{label} failed'
                + (f': {detail}' if detail else f' (exit {proc.returncode})')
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
    runtime fails loudly at the post-flip model-preparation/host steps; the daemon caller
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
    operation: str,
) -> InstallOutcome:
    """Publish the candidate relay, flip ``current``, and record the event.

    Shared tail of the fresh-build and adopt-existing paths — both end in the
    same stable-relay publication + atomic flip + ``update.installed`` emit.
    ``prior_dir`` (the pointer's target before the flip) rides the event as
    the rollback target.

    The stable relay is published before the pointer moves. New relay
    processes are barred by ``update.lock`` during this window, while already
    running relays keep their in-memory code. If publication fails, activation
    has made no runtime change. After a crash between publication and flip, the
    candidate relay's promotion-handoff compatibility can still speak to the
    predecessor daemon; the more dangerous inverse (new daemon with an old
    request-only relay) is impossible.
    """
    flip_fn = (
        flip_current_symlink
        if flip_current_symlink is not None
        else _default_flip_current_symlink
    )
    current_link = root / 'current'
    try:
        _refresh_stable_relay(target_dir)
    except Exception as exc:  # noqa: BLE001 - activation must fail before the flip
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=(
                'stable relay publication failed before runtime activation: '
                f'{exc}'
            ),
            operation='error',
        )
    try:
        flip_fn(current_link, target_dir)
    except Exception as exc:  # noqa: BLE001
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=f'symlink flip failed: {exc}',
            operation='error',
        )
    _emit_install_event(
        target_version=target_version,
        target_dir=target_dir,
        prior_dir=prior_dir,
    )
    return InstallOutcome(
        status='installed',
        target_dir=target_dir,
        detail=(
            f'{"adopted existing" if operation == "adopted-existing" else "installed"} '
            f'{target_version} at {target_dir}'
        ),
        operation=operation,
    )


def _refresh_stable_relay(target_dir: Path) -> None:
    """Publish the candidate runtime's ``mcp_relay.py`` to the stable,
    GC-immune path host MCP configs point at (``daecore.paths.relay_script_path``).

    Runs before every explicit update flip, so a relay-code change ships and
    stays protocol-compatible with the daemon the pointer is about to select.

    Located by path arithmetic under ``target_dir``, never by import: this
    process may still have an OLDER runtime's modules loaded, so ``import
    daecore.scripts.mcp_relay`` here could silently resolve to the WRONG
    copy -- and the relay module itself must stay import-free of ``daecore``
    regardless of who is copying it. Mirrors ``_seed_dist_version``'s
    Windows/POSIX site-packages discovery.

    This is part of activation, not best-effort: demand lifetime depends on the
    shipped relay holding its conversation lease. Missing source bytes or a
    failed publication raises and leaves the runtime pointer unchanged. The
    copy itself is atomic (see
    :func:`daecore._atomic_file.atomic_copy_file`) so a daemon reading the stable path mid-refresh
    never observes a half-written file, and an interrupted refresh never
    corrupts the relay the just-swapped daemon is still serving through.
    """
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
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
        raise RuntimeError(
            f'candidate runtime does not contain daecore/scripts/mcp_relay.py: '
            f'{target_dir}'
        )
    try:
        from daecore.paths import relay_script_path
        dest = relay_script_path()
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(f'cannot prepare the stable relay destination: {exc}') from exc
    if not atomic_copy_file(source, dest):
        raise RuntimeError(f'could not atomically publish the stable relay to {dest}')


def update_in_progress() -> bool:
    """Whether a live explicit updater currently owns ``update.lock``."""
    from daecore.paths import home
    state = read_lock_state(home() / 'update.lock')
    if not isinstance(state, dict) or state.get('state') != 'active':
        return False
    try:
        pid = int(state.get('pid'))
    except (TypeError, ValueError):
        return False
    return pid_is_alive(pid)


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


@dataclass(frozen=True)
class SeedLauncherStatus:
    """Read-only status of the stable console handoff owned by pipx."""

    launcher_executable: Path | None
    seed_venv: Path | None
    entry_path: Path | None
    protocol_version: int | None
    expected_protocol: int
    wrapper_current: bool
    current: bool
    detail: str


def _entry_protocol(path: Path) -> int | None:
    """Read the launcher's integer protocol without executing seed code."""
    import ast

    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (OSError, SyntaxError, UnicodeError):
        return None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and target.id == 'LAUNCHER_PROTOCOL_VERSION'
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, int)
            and not isinstance(node.value.value, bool)
        ):
            return node.value.value
    return None


def _site_package_dirs(venv: Path) -> list[Path]:
    candidates = [venv / 'Lib' / 'site-packages']
    try:
        candidates.extend(sorted((venv / 'lib').glob('python*/site-packages')))
    except OSError:
        pass
    return candidates


def _entry_module_path(venv: Path, *, require_existing: bool) -> Path | None:
    candidates = _site_package_dirs(venv)
    for site in candidates:
        candidate = site / '_daecore_entry.py'
        if candidate.is_file():
            return candidate
    if not require_existing:
        for site in candidates:
            if site.is_dir():
                return site / '_daecore_entry.py'
    return None


def _launcher_seed_venv(launcher: Path) -> tuple[Path | None, bool, str]:
    """Resolve a console wrapper's interpreter and owner from its bytes.

    Distlib's Windows launcher stores the shebang immediately before its zip
    payload; POSIX console scripts put the same shebang on line one. Anchor the
    Windows marker to the zip header instead of searching from the end: arbitrary
    zip metadata may contain the two bytes ``#!``.
    """
    try:
        payload = launcher.read_bytes()
    except OSError as exc:
        return None, False, f'launcher is unreadable: {exc}'
    wrapper_current = b'_daecore_entry' in payload
    if payload.startswith(b'#!'):
        marker = 0
        end = payload.find(b'\n', marker)
    else:
        zip_header = payload.find(b'PK\x03\x04')
        marker = payload.rfind(b'#!', 0, zip_header) if zip_header >= 0 else -1
        end = payload.find(b'\n', marker) if marker >= 0 else -1
        if end < 0 or end + 1 != zip_header:
            marker = -1
    if marker < 0:
        return None, wrapper_current, 'launcher interpreter marker is missing'
    if end < 0:
        return None, wrapper_current, 'launcher interpreter marker is incomplete'
    try:
        raw_python = payload[marker + 2:end].decode('utf-8').strip().strip('"')
    except UnicodeDecodeError:
        return None, wrapper_current, 'launcher interpreter marker is not UTF-8'
    if not raw_python:
        return None, wrapper_current, 'launcher interpreter path is empty'
    python = Path(raw_python)
    return python.parent.parent, wrapper_current, 'launcher interpreter resolved'


def _expected_launcher_protocol() -> int:
    import _daecore_entry

    value = getattr(_daecore_entry, 'LAUNCHER_PROTOCOL_VERSION', None)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise RuntimeError('the active runtime does not publish a launcher protocol')
    return value


def _recorded_seed_venv() -> Path | None:
    """Resolve the pipx seed without consulting ambient command lookup.

    Redirected runtimes receive the exact seed in ``DAECORE_SEED_VENV``. On
    the first managed update there is no redirect yet, so accept the current
    interpreter's venv only when pipx metadata names Daecore as its main app.
    """
    if seed_path := (os.environ.get(SEED_ENV_VAR) or '').strip():
        return Path(seed_path)
    candidate = Path(sys.executable).resolve().parent.parent
    metadata_path = candidate / 'pipx_metadata.json'
    try:
        payload = json.loads(metadata_path.read_text(encoding='utf-8'))
        apps = payload['main_package']['apps']
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None
    normalized = {str(app).lower() for app in apps} if isinstance(apps, list) else set()
    return candidate if normalized.intersection({'daecore', 'daecore.exe'}) else None


def inspect_seed_launcher(
    *,
    launcher_executable: str | Path | None = None,
    expected_protocol: int | None = None,
) -> SeedLauncherStatus:
    """Inspect the stable pipx handoff without importing its Daecore package."""
    expected = expected_protocol or _expected_launcher_protocol()
    if launcher_executable is not None:
        resolved = Path(launcher_executable)
    elif (seed := _recorded_seed_venv()) is not None:
        resolved = seed / (
            'Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore'
        )
    else:
        resolved = None
    if resolved is None:
        return SeedLauncherStatus(
            None, None, None, None, expected, False, False,
            'this invocation did not come through a managed pipx seed',
        )
    seed, wrapper_current, detail = _launcher_seed_venv(resolved)
    if seed is None:
        return SeedLauncherStatus(
            resolved, None, None, None, expected, wrapper_current, False, detail,
        )
    entry = _entry_module_path(seed, require_existing=True)
    protocol = _entry_protocol(entry) if entry is not None else None
    current = wrapper_current and protocol == expected
    if not wrapper_current:
        detail = 'console wrapper does not target _daecore_entry'
    elif entry is None:
        detail = f'launcher entry module is missing from {seed}'
    elif protocol is None:
        detail = f'launcher protocol is unreadable at {entry}'
    elif protocol != expected:
        detail = f'launcher protocol {protocol} does not match required {expected}'
    else:
        detail = f'launcher protocol {protocol} is current'
    return SeedLauncherStatus(
        resolved, seed, entry, protocol, expected, wrapper_current, current, detail,
    )


def refresh_seed_launcher(
    target_runtime: Path,
    *,
    launcher_executable: str | Path | None = None,
) -> SeedLauncherStatus:
    """Atomically refresh only the pipx handoff module from ``target_runtime``.

    The pipx environment deliberately remains a seed. Its package version and
    optional dependencies are not a second runtime contract; only the tiny
    stdlib entry module and generated console wrapper must stay compatible.
    """
    source = _entry_module_path(target_runtime, require_existing=True)
    if source is None:
        raise RuntimeError(
            f'the managed runtime at {target_runtime} has no _daecore_entry module'
        )
    expected = _entry_protocol(source)
    if expected is None:
        raise RuntimeError(f'the managed launcher module at {source} is invalid')
    before = inspect_seed_launcher(
        launcher_executable=launcher_executable,
        expected_protocol=expected,
    )
    if before.seed_venv is None:
        raise RuntimeError(before.detail)
    if not before.wrapper_current:
        raise RuntimeError(
            f'{before.detail}; the stable console wrapper does not target '
            '_daecore_entry — reinstall the pipx launcher once'
        )
    destination = _entry_module_path(before.seed_venv, require_existing=False)
    if destination is None:
        raise RuntimeError(
            f'could not locate site-packages in launcher seed {before.seed_venv}'
        )
    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    if not atomic_copy_file(source, destination):
        raise RuntimeError(f'could not atomically refresh launcher module {destination}')
    after = inspect_seed_launcher(
        launcher_executable=before.launcher_executable,
        expected_protocol=expected,
    )
    if not after.current:
        raise RuntimeError(f'launcher verification failed: {after.detail}')
    return after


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


def _iter_file_lines_newest_first(
    path: Path,
    *,
    block_size: int = 64 * 1024,
) -> Iterator[str]:
    """Yield a log file newest-first without loading or parsing its prefix."""
    with path.open('rb') as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        suffix = b''
        while position:
            read_size = min(block_size, position)
            position -= read_size
            handle.seek(position)
            parts = (handle.read(read_size) + suffix).split(b'\n')
            suffix = parts[0]
            for raw_line in reversed(parts[1:]):
                yield raw_line.decode('utf-8', errors='replace')
        if suffix:
            yield suffix.decode('utf-8', errors='replace')


def read_update_history(
    *,
    events_path: Path | None = None,
    limit: int = 5,
) -> list[dict]:
    """Return the most recent update events (newest first).

    Reads ``~/.daecore/daemon_events.jsonl`` (or the override path) and
    returns up to ``limit`` records whose ``kind`` starts with ``update.``.
    Malformed or unrelated lines are skipped so a corrupt event cannot crash
    ``daecore version``. Retired event spellings are not a second contract.
    """
    if limit < 1:
        raise ValueError(f'limit must be 1 or more, got {limit}')
    if events_path is None:
        from daecore.paths import home
        events_path = home() / 'daemon_events.jsonl'
    from daecore.observability.rotate import rotated_log_paths, serialized_path

    records: list[dict] = []
    if not rotated_log_paths(events_path):
        return records
    try:
        with serialized_path(events_path):
            for segment in rotated_log_paths(events_path, newest_first=True):
                for raw_line in _iter_file_lines_newest_first(segment):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not (
                        isinstance(record, dict)
                        and str(record.get('kind', '')).startswith('update.')
                    ):
                        continue
                    records.append(record)
                    if len(records) == limit:
                        return records
    except OSError:
        return []
    return records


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
    'CHANGELOG_URL',
    'DEFAULT_POLL_INTERVAL_SEC',
    'InstallOutcome',
    'SeedLauncherStatus',
    'POLL_TIMEOUT_SEC',
    'PYPI_JSON_URL',
    'UPDATE_STATE_SCHEMA_VERSION',
    'UpdateState',
    'UpdateStateError',
    'VersionPollResult',
    'acquire_update_lock',
    'agent_release_notice',
    'claim_human_release_notice',
    'committed_revision',
    'default_runtime_root',
    'install_side_by_side',
    'inspect_seed_launcher',
    'parse_version_tuple',
    'passive_update_checks_enabled',
    'poll_pypi_latest',
    'read_update_state',
    'read_update_history',
    'refresh_release_notice',
    'refresh_seed_launcher',
    'start_release_notice_refresh',
    'update_in_progress',
    'update_state_path',
    'validate_runtime_candidate',
    'version_is_newer',
    'write_update_state',
]
