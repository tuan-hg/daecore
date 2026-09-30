"""Explicit runtime updates and passive release awareness.

Only ``daecore update`` may install code. The daemon may refresh a bounded
release notice in the background, but that path can only update
``~/.daecore/update-state.json``; it cannot build, flip, restart, or otherwise
change a runtime. This module owns candidate construction — the side-by-side
staging primitive and its validation probes — while the journaled
pointer/record activation is owned by ``daecore.daemon.activation`` and the
stable relay copy and pipx seed launcher by ``daecore.daemon.runtime``.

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
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import relay
from daecore._atomic_file import atomic_write_bytes
from daecore.daemon._version_util import parse_version_tuple
from daecore.daemon.filelock import (
    HeldFileLock,
    acquire_held_lock,
)
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.subprocesses import no_window_kwargs
from daecore.work import sync_parent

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


def acquire_update_lock(lock_path: Path, *, notice_only: bool = False) -> HeldFileLock | None:
    """Acquire the persistent update lock without blocking.

    The file is never removed: OS-held ownership prevents concurrent
    updates and lost notice writes. ``notice_only`` keeps this exclusion
    while telling readers that no code or runtime pointer is changing.
    Actual updates continue to block attachment through the live-owner state.
    """
    return acquire_held_lock(
        lock_path,
        purpose=relay.RELEASE_NOTICE_LOCK_PURPOSE if notice_only else None,
    )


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


def update_state_path(home: Path | None = None) -> Path:
    if home is None:
        from daecore.paths import home as daecore_home

        home = daecore_home()
    return home / 'update-state.json'


def pending_update_state_path(home: Path | None = None) -> Path:
    """Provenance for a verified candidate awaiting paired index activation."""
    if home is None:
        from daecore.paths import home as daecore_home

        home = daecore_home()
    return home / 'pending-update-state.json'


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


def update_state_payload(state: UpdateState) -> dict[str, object]:
    """Validated journal-safe representation of one update-state record."""
    payload = _state_mapping(state)
    _state_from_mapping(payload)
    return payload


def update_state_from_payload(payload: object) -> UpdateState:
    """Validate a journal/pending payload through the canonical state parser."""
    return _state_from_mapping(payload)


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


def read_pending_update_state(home: Path | None = None) -> UpdateState | None:
    return read_update_state(pending_update_state_path(home))


def write_pending_update_state(
    state: UpdateState, home: Path | None = None,
) -> None:
    write_update_state(state, pending_update_state_path(home))


def clear_pending_update_state(home: Path | None = None) -> None:
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        target = pending_update_state_path(home)
        try:
            target.unlink()
        except FileNotFoundError:
            return
        sync_parent(target)


def restore_update_state(
    state: UpdateState | None, home: Path | None = None,
) -> None:
    """Restore active update provenance during journal-led compensation."""
    if state is not None:
        write_update_state(state, update_state_path(home))
        return
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        target = update_state_path(home)
        try:
            target.unlink()
        except FileNotFoundError:
            return
        sync_parent(target)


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


def same_update_provenance(
    left: UpdateState | None, right: UpdateState | None,
) -> bool:
    """Whether two receipts identify the same installed artifact and source."""
    return _provenance_key(left) == _provenance_key(right)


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
    lock = acquire_update_lock(relay.update_lock_path(home()), notice_only=True)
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
    lock = acquire_update_lock(relay.update_lock_path(home()), notice_only=True)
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
    """Result of the staging primitive."""

    status: str  # 'staged' | 'noop' | 'error'
    target_dir: Path | None = None
    detail: str = ''
    reused_existing: bool = False


def install_side_by_side(
    *,
    target_version: str,
    runtime_root: Path | None = None,
    requirement_version: str | None = None,
    create_venv: Callable[[Path], None] | None = None,
    pip_install: Callable[[Path, str], None] | None = None,
    validate: Callable[[Path], None] | None = None,
) -> InstallOutcome:
    """Provision and validate a side-by-side venv without moving any pointer.

    Staging only: the candidate is built (or an existing complete build is
    reused) and fully validated, and the ``current`` pointer never moves.
    Activation — the journaled pointer/record pair swap — is owned by
    ``daecore.daemon.activation``, which is also where an interrupted
    activation recovers.

    ``target_version`` names the runtime DIRECTORY; ``requirement_version``
    is what pip is asked to resolve, defaulting to the same string. They
    diverge for an accelerator flavor: the directory must be distinct per
    flavor (``daecore-1.2.3+cuda``), while the flavor is applied by a
    separate provider install afterwards and is not part of any published
    requirement — asking pip for ``daecore==1.2.3+cuda`` can only fail.

    The callables (``create_venv``, ``pip_install``, ``validate``) carry the
    production defaults but exist as injection seams so tests can run the
    full primitive without spawning subprocesses or touching real
    ``~/.daecore/runtime/``.

    An already-present target dir is NOT a blanket rebuild. A COMPLETE
    runtime that ``current`` already points at is a true ``noop``. A complete
    build the pointer does not name — e.g. a candidate a failed activation
    left behind — is validated and REUSED (``reused_existing``), so a retry
    converges without rebuilding healthy work. A dir that exists but is
    INCOMPLETE (an interrupted install left a venv skeleton without daecore)
    is removed and rebuilt. ``validate`` runs for both fresh and reused
    candidates; a validation failure removes only a freshly built dir.
    """
    from daecore.daemon import runtime as _runtime

    root = runtime_root if runtime_root is not None else default_runtime_root()
    target_dir = root / f'daecore-{target_version}'
    current_now = _runtime.pointer_target(root)

    if target_dir.exists() and _runtime_is_complete(target_dir):
        validation_error = _validation_error(target_dir, validate)
        if validation_error is not None:
            return validation_error
        if current_now is not None and _same_path(current_now, target_dir):
            return InstallOutcome(
                status='noop',
                target_dir=target_dir,
                detail=f'already current: {target_dir}',
            )
        return InstallOutcome(
            status='staged',
            target_dir=target_dir,
            detail=f'staged existing candidate: {target_dir}',
            reused_existing=True,
        )

    # Absent, or an INCOMPLETE dir from an interrupted install: (re)build.
    if target_dir.exists():
        remove_runtime_tree(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    create_fn = create_venv if create_venv is not None else _default_create_venv
    pip_fn = pip_install if pip_install is not None else _default_pip_install
    requirement = (
        requirement_version if requirement_version is not None else target_version
    )
    try:
        create_fn(target_dir)
        pip_fn(target_dir, requirement)
    except Exception as exc:  # noqa: BLE001 untriaged
        # Best-effort cleanup: failed install must leave no half-built dir.
        remove_runtime_tree(target_dir)
        return InstallOutcome(
            status='error',
            target_dir=None,
            detail=f'install failed: {exc}',
        )

    validation_error = _validation_error(target_dir, validate)
    if validation_error is not None:
        remove_runtime_tree(target_dir)
        return InstallOutcome(
            status='error',
            target_dir=None,
            detail=validation_error.detail,
        )

    return InstallOutcome(
        status='staged',
        target_dir=target_dir,
        detail=f'staged candidate: {target_dir}',
    )


def _validation_error(
    target_dir: Path,
    validate: Callable[[Path], None] | None,
) -> InstallOutcome | None:
    """Run the caller's readiness gate against the staged candidate."""
    if validate is None:
        return None
    try:
        validate(target_dir)
    except Exception as exc:  # noqa: BLE001 untriaged
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=f'candidate validation failed: {exc}',
        )
    return None


def validate_runtime_state_compatibility(config) -> None:
    """Prove current encrypted installation state before runtime activation."""
    from daecore.memory.erasure_ledger import (
        daecore_home_for,
        erasure_ledger_path,
        validate_existing_erasure_authority,
    )
    from daecore.security.key_material import resolve_master
    from daecore.storage.meta_store import (
        META_STORE_FILENAME,
        validate_existing_meta_store,
    )

    state_home = daecore_home_for(config)
    paths = (
        state_home / META_STORE_FILENAME,
        erasure_ledger_path(state_home),
    )
    present: set[Path] = set()
    for path in paths:
        try:
            path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(
                f'candidate cannot inspect encrypted state at {path}: {exc}'
            ) from exc
        present.add(path)
    if not present:
        return

    master_key = resolve_master(config=config, home=state_home).key
    if paths[0] in present:
        validate_existing_meta_store(state_home, master_key)
    if paths[1] in present:
        validate_existing_erasure_authority(config, master_key=master_key)


def validate_runtime_candidate(venv_dir: Path) -> None:
    """Fail unless a candidate loads this installation and has clean deps.

    The probe runs in the candidate interpreter. The updater itself is still
    executing old in-memory code, so importing in-process would validate the
    wrong runtime. The candidate receives the exact live home and must load its
    configuration authority, current encrypted-state contracts, and workspace
    registry before activation. State compatibility runs before server import,
    so a key-access or schema refusal names the real boundary and leaves the
    active runtime untouched; validating an empty bootstrap home would not
    prove that the promoted runtime can serve the installation it is about to
    own.
    """
    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    python = venv_dir / sub / f'python{suffix}'
    state_probe = (
        'from daecore.config import _load_daemon_config\n'
        'from daecore.daemon.update import '
        'validate_runtime_state_compatibility\n'
        'validate_runtime_state_compatibility(_load_daemon_config())\n'
    )
    server_probe = (
        'from daecore.config import _load_daemon_config\n'
        'from mcp.server.mcpserver import MCPServer\n'
        '_load_daemon_config()\n'
        'import daecore.server as server\n'
        'assert isinstance(server.mcp, MCPServer), type(server.mcp)\n'
    )
    checks = (
        ([str(python), '-I', '-c', state_probe], 'stored-state compatibility'),
        ([str(python), '-I', '-c', server_probe], 'server import'),
        ([str(python), '-I', '-m', 'pip', 'check'], 'dependency check'),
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
    own install, so its presence is the local install-completion signal.
    ``runtime.find_repair_target`` separately requires one readable installed
    Daecore distribution before it can recover an active pointer. Dependency
    completeness is NOT proven here: the activation owner's candidate
    validation (import probe plus ``pip check``) runs against every staged or
    reused candidate before it can activate, and daemon process control's
    own target re-validation is the net that catches a broken pointer target
    before a daemon spawns against it.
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


def update_in_progress() -> bool:
    """Whether a live explicit updater currently owns ``update.lock``."""
    from daecore.paths import home

    return relay.update_in_progress(home())


def _current_package_version() -> str:
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return '0.0.0'


UPDATE_CONVERGENCE_ENV_VAR = 'DAECORE_UPDATE_CONVERGENCE'
"""Mark a candidate-runtime child launched by the live update coordinator.

The disabled-command gate accepts this marker only while ``update.lock`` is
owned by a live process, and only for the closed set of post-commit convergence
operations. The marker alone is never an override.
"""


def _default_create_venv(target_dir: Path) -> None:
    """Stdlib ``venv.create`` — same behavior as ``python -m venv``."""
    import venv as _venv
    _venv.create(target_dir, with_pip=True, clear=False, upgrade_deps=False)


def _default_pip_install(venv_dir: Path, target_version: str) -> None:
    """Install the pinned release with the runtime installer: uv, else pip."""
    from daecore.package_install import install_packages, runtime_executable

    python = runtime_executable(venv_dir, 'python')
    install_packages(str(python), (f'daecore=={target_version}',), prefer_uv=True, compile=True)


def remove_runtime_tree(path: Path) -> bool:
    """Remove a runtime directory completely; True when nothing remains.

    Best-effort and never raising: read-only entries are made writable and
    retried, and on Windows a tree whose paths exceed the classic 260-character
    limit is retried through the extended-length prefix. A provider install
    that fails on a long path otherwise leaves exactly those files behind as
    residue that the next attempt trips over.
    """
    if not path.exists():
        return True
    import shutil as _shutil
    import stat as _stat

    def _writable_retry(func, failed, _exc):
        try:
            os.chmod(failed, _stat.S_IWRITE)
            func(failed)
        except OSError:
            pass

    try:
        _shutil.rmtree(path, onexc=_writable_retry)
    except OSError:
        pass
    if not path.exists():
        return True
    if os.name == 'nt' and not str(path).startswith('\\\\?\\'):
        extended = Path('\\\\?\\' + os.path.abspath(str(path)))
        try:
            _shutil.rmtree(extended, onexc=_writable_retry)
        except OSError:
            pass
    return not path.exists()


__all__ = [
    'CHANGELOG_URL',
    'DEFAULT_POLL_INTERVAL_SEC',
    'InstallOutcome',
    'POLL_TIMEOUT_SEC',
    'PYPI_JSON_URL',
    'UPDATE_STATE_SCHEMA_VERSION',
    'UPDATE_CONVERGENCE_ENV_VAR',
    'UpdateState',
    'UpdateStateError',
    'VersionPollResult',
    'acquire_update_lock',
    'claim_human_release_notice',
    'committed_revision',
    'default_runtime_root',
    'install_side_by_side',
    'parse_version_tuple',
    'passive_update_checks_enabled',
    'pending_update_state_path',
    'poll_pypi_latest',
    'read_update_state',
    'read_pending_update_state',
    'refresh_release_notice',
    'remove_runtime_tree',
    'restore_update_state',
    'same_update_provenance',
    'start_release_notice_refresh',
    'update_in_progress',
    'update_state_path',
    'update_state_from_payload',
    'update_state_payload',
    'validate_runtime_candidate',
    'validate_runtime_state_compatibility',
    'version_is_newer',
    'write_update_state',
    'write_pending_update_state',
    'clear_pending_update_state',
]
