"""Explicit runtime updates and passive release awareness.

Only ``daecore update`` may install code. The daemon may refresh a bounded
release notice in the background, but that path can only update
``~/.daecore/update-state.json``; it cannot build, flip, restart, or otherwise
change a runtime. This module owns candidate construction — the side-by-side
staging primitive and its validation probes — while the candidate's journaled
update transaction (``daecore.daemon.update_transaction``) moves the runtime
pointer, and ``daecore.daemon.runtime`` owns the stable relay copy and pipx
seed launcher.

In-place ``pipx upgrade`` would overwrite the running venv on disk;
Python's lazy module loading means the running daemon would hit
``ModuleNotFoundError`` on any not-yet-imported module (drainer,
cognitive layer, error paths) and crash instead of draining cleanly.
Side-by-side is the only safe install pattern. ``[updates] check = false``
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
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import file_probe, runtime_use
from daecore.daemon import update_state
from daecore.daemon._version_util import parse_version_tuple
from daecore.daemon.maintenance.events import measure_update_phases
from daecore.held_lock import (
    HeldFileLock,
    acquire_held_lock,
)
from daecore.relay_support import protocol, startup
from daecore.relay_support.environment import child_environment, handoff_value
from daecore.subprocesses import executable_path, no_window_kwargs

PYPI_JSON_URL = 'https://pypi.org/pypi/daecore/json'
"""PyPI's per-project JSON metadata endpoint for daecore."""

POLL_TIMEOUT_SEC: float = 10.0
"""HTTP timeout for the PyPI poll.  Kept short so a network blip does
not stall the daemon's bootstrap path."""

DEFAULT_POLL_INTERVAL_SEC: float = 24 * 3600
"""Minimum interval between passive release checks and human notices."""

CHANGELOG_URL = 'https://github.com/tuan-hg/daecore/blob/main/CHANGELOG.md'


def acquire_update_lock(lock_path: Path, *, notice_only: bool = False) -> HeldFileLock | None:
    """Acquire the persistent update lock without blocking.

    The file is never removed: OS-held ownership prevents concurrent
    updates and lost notice writes. ``notice_only`` keeps this exclusion
    while telling readers that no code or runtime pointer is changing.
    Actual updates continue to block attachment through the live-owner state.
    """
    return acquire_held_lock(
        lock_path,
        purpose=protocol.RELEASE_NOTICE_LOCK_PURPOSE if notice_only else None,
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


def committed_revision(source_path: str | Path) -> str | None:
    """Return a local source tree's committed Git revision, never dirty bytes."""
    try:
        proc = runtime_use.runtime_run(
            [executable_path('git'), '-C', str(Path(source_path)), 'rev-parse', 'HEAD'],
            env=child_environment(), capture_output=True,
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


def version_is_newer(target: str, current: str) -> bool:
    target_key = _stable_release_key(target)
    current_key = _stable_release_key(current)
    if target_key is not None and current_key is not None:
        return target_key > current_key
    try:
        return parse_version_tuple(target) > parse_version_tuple(current)
    except Exception:  # noqa: BLE001 - malformed external metadata cannot claim an update
        return False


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
        probe = runtime_use.runtime_run(
            [
                executable_path('git'), '-C', str(Path(source_path)),
                'merge-base', '--is-ancestor', installed_revision, latest,
            ],
            env=child_environment(), capture_output=True,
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


def _initial_published_state() -> update_state.UpdateState:
    from daecore import __version__
    from daecore.daemon import runtime

    target = runtime.current_target() or Path(sys.executable).resolve().parent.parent
    return update_state.UpdateState(
        source_kind='published',
        installed_version=__version__,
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
    observed_at = time.time() if now is None else float(now)
    try:
        prior = update_state.read_update_state()
    except update_state.UpdateStateError:
        return False
    state = prior or _initial_published_state()
    if state.source_kind == 'artifact':
        # An exact local/direct artifact has no moving release source to poll.
        return False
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
    lock = acquire_update_lock(startup.update_lock_path(home()), notice_only=True)
    if lock is None:
        return False
    try:
        try:
            current = update_state.read_update_state()
        except update_state.UpdateStateError:
            return False
        if not update_state.same_update_provenance(current, prior):
            return False
        update_state.write_update_state(candidate)
        return True
    finally:
        lock.release()


def _notice_target(state: update_state.UpdateState) -> str | None:
    return state.latest_revision if state.source_kind == 'local' else state.latest_version


def _release_notice_text(state: update_state.UpdateState, *, agent: bool) -> str | None:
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
    """Claim a cached notice using the settings accepted at command start."""
    from daecore.config import load_authority, resolve_setting

    if not resolve_setting(load_authority('ordinary').raw, 'updates.check'):
        return None
    observed_at = time.time() if now is None else float(now)
    try:
        state = update_state.read_update_state()
    except update_state.UpdateStateError:
        return None
    if state is None or _notice_target(state) is None:
        return None
    if (
        state.human_notified_at is not None
        and observed_at - state.human_notified_at < DEFAULT_POLL_INTERVAL_SEC
    ):
        return None

    from daecore.paths import home
    lock = acquire_update_lock(startup.update_lock_path(home()), notice_only=True)
    if lock is None:
        return None
    try:
        try:
            current = update_state.read_update_state()
        except update_state.UpdateStateError:
            return None
        if current is None or not update_state.same_update_provenance(current, state):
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
        update_state.write_update_state(replace(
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


def _staging_identity(path: Path) -> Path:
    """Resolve an existing prefix strictly, retaining only proven missing suffixes."""
    missing = []
    while not file_probe.path_exists(path, follow_symlinks=False):
        if path.parent == path:
            raise FileNotFoundError(path)
        missing.append(path.name)
        path = path.parent
    return path.resolve(strict=True).joinpath(*reversed(missing))


def _staging_current(runtime_root: Path) -> Path | None:
    from daecore.daemon import runtime

    current = runtime.pointer_target(runtime_root)
    if current is None and file_probe.path_exists(runtime_root / 'current', follow_symlinks=False):
        raise OSError('current pointer cannot be read; runtime staging stopped')
    return _staging_identity(current) if current is not None else None


def resolve_candidate_target(
    runtime_root: Path,
    target_version: str,
    *,
    current_runtime: Path | None,
    protected: Iterable[Path],
) -> tuple[str, list[tuple[str, str, str]]]:
    """Reclaim an abandoned build, or choose a free, unprotected sibling.

    Resolve every protected identity before deleting anything. Missing active
    and pending targets still own their names. An unreadable identity stops
    staging because a spelling difference does not prove distinct storage.
    """
    reserved = {_staging_identity(path) for path in protected}
    if current_runtime is not None:
        reserved.add(_staging_identity(current_runtime))
    current = _staging_current(runtime_root)
    if current is not None:
        reserved.add(current)
    notes: list[tuple[str, str, str]] = []
    target_dir = runtime_root / f'daecore-{target_version}'
    if _staging_identity(target_dir) not in reserved:
        if not file_probe.path_exists(target_dir, follow_symlinks=False):
            return target_version, notes
        if remove_runtime_tree(target_dir):
            notes.append((
                'info', 'runtime staging',
                f'removed the abandoned candidate {target_dir.name}',
            ))
            return target_version, notes
        notes.append((
            'warn', 'runtime staging',
            f'{target_dir.name} could not be removed; staging beside it',
        ))
    ordinal = 1
    while True:
        version = f'{target_version}.r{ordinal}'
        candidate = runtime_root / f'daecore-{version}'
        if _staging_identity(candidate) not in reserved and not file_probe.path_exists(candidate, follow_symlinks=False):
            return version, notes
        ordinal += 1


@measure_update_phases('candidate_build')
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
    The candidate's journaled update transaction
    (``daecore.daemon.update_transaction``) moves the pointer and recovers an
    interrupted update.

    ``target_version`` names the runtime DIRECTORY; ``requirement_version``
    is what the installer is asked to resolve, defaulting to the same string.
    They diverge for an accelerator flavor: the directory must be distinct per
    flavor (``daecore-1.2.3+cuda``), while the flavor is applied by a
    separate provider install afterwards and is not part of any published
    requirement — asking for ``daecore==1.2.3+cuda`` can only fail.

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
    root = runtime_root if runtime_root is not None else default_runtime_root()
    target_dir = root / f'daecore-{target_version}'
    try:
        current_now = _staging_current(root)
        is_current = current_now is not None and current_now == _staging_identity(target_dir)
        present = file_probe.path_exists(target_dir, follow_symlinks=False)
    except (OSError, RuntimeError) as exc:
        return InstallOutcome(status='error', detail=f'runtime staging stopped: {exc}')

    if present and _runtime_is_complete(target_dir):
        if not is_current:
            from daecore.daemon.runtime import prepare_runtime_candidate

            try:
                prepare_runtime_candidate(target_dir)
            except OSError as exc:
                return InstallOutcome(status='error', target_dir=target_dir, detail=f'runtime staging stopped: {exc}')
        validation_error = _validation_error(target_dir, validate)
        if validation_error is not None:
            return validation_error
        if is_current:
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

    if is_current:
        return InstallOutcome(
            status='error', detail=f'cannot rebuild an incomplete active runtime: {target_dir}',
        )
    # A partial abandoned candidate is reusable only after complete removal.
    if present and not remove_runtime_tree(target_dir):
        return InstallOutcome(
            status='error', detail=f'incomplete candidate could not be removed: {target_dir}',
        )
    root.mkdir(parents=True, exist_ok=True)

    from daecore.package_install import create_runtime

    pip_fn = pip_install if pip_install is not None else _default_pip_install
    requirement = (
        requirement_version if requirement_version is not None else target_version
    )
    try:
        with measure_update_phases('candidate_venv') as next_phase:
            from daecore.daemon.runtime import enroll_runtime

            if create_venv is None:
                create_runtime(target_dir, initialize=enroll_runtime)
            else:
                create_venv(target_dir)
                enroll_runtime(target_dir)
            next_phase('candidate_install')
            pip_fn(target_dir, requirement)
    except Exception as exc:  # noqa: BLE001 - every install failure is cleaned up and reported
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
        with measure_update_phases('candidate_validation'):
            validate(target_dir)
    except Exception as exc:  # noqa: BLE001 - the caller's validation failure is the outcome
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            detail=f'candidate validation failed: {exc}',
        )
    return None


def validate_runtime_state_compatibility(config) -> None:
    """Prove this runtime reads every saved file kept at one exact version.

    Each owner's strict reader checks the live home and changes nothing, so an
    update refuses before activation rather than switching to a runtime that
    cannot open the installation. The search index (rebuilt), discovery results
    (discarded when unreadable) and backups (restore checks them) are not
    checked here. The master key is resolved only when encrypted state exists,
    because resolving it can create key material.
    """
    from daecore.classifier_installation import installation_path, read_installation
    from daecore.corpus_pause import inspect_pause_file, watcher_state_path
    from daecore.daemon.sync_policy import read_sync_policy, sync_policy_path
    from daecore.inference.profile import load_state_strict, state_path
    from daecore.memory.canonical.erasure_ledger import (
        daecore_home_for,
        erasure_ledger_path,
        validate_existing_erasure_authority,
    )
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.memory.consent import consent_path, consent_state
    from daecore.security.key_material import derive_memory_key, resolve_master
    from daecore.setup.record import read_record, record_path
    from daecore.storage.meta_store import (
        META_STORE_FILENAME,
        validate_existing_meta_store,
    )
    from daecore.workspace.registry import load_registry, registry_path

    def check(label: str, path: Path, read: Callable[[], object]) -> None:
        try:
            read()
        except Exception as exc:  # noqa: BLE001 - each owner's refusal names its cause
            raise RuntimeError(f'this runtime cannot read the {label} at {path}: {exc}') from exc

    pauses = watcher_state_path()
    for label, path, read in (
        ('workspace registry', registry_path(), load_registry),
        ('native-memory consent', consent_path(), consent_state),
        ('sync policy', sync_policy_path(), read_sync_policy),
        ('classifier installation', installation_path(), read_installation),
        ('execution profile', state_path(), load_state_strict),
        ('corpus pause state', pauses, lambda: inspect_pause_file(pauses)),
        ('setup record', record_path(), read_record),
    ):
        check(label, path, read)

    state_home = daecore_home_for(config)
    store = resolve_memory_store_location(config).store_dir / 'store.enc'
    present = []
    for label, path in (
        ('memory store', store),
        ('integrity metadata', state_home / META_STORE_FILENAME),
        ('erasure ledger', erasure_ledger_path(state_home)),
    ):
        try:
            path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(
                f'this runtime cannot inspect the {label} at {path}: {exc}'
            ) from exc
        present.append((label, path))
    if not present:
        return

    master_key = resolve_master(config=config, home=state_home).key

    def read_store() -> None:
        with open_store_snapshot(store, derive_memory_key(bytes(master_key))):
            pass

    readers = {
        'memory store': read_store,
        'integrity metadata': lambda: validate_existing_meta_store(state_home, master_key),
        'erasure ledger': lambda: validate_existing_erasure_authority(config, master_key=master_key),
    }
    for label, path in present:
        check(label, path, readers[label])


# The answer schema of :mod:`daecore.server.candidate_check` this updater reads.
_CANDIDATE_CHECK_SCHEMA = 1


def validate_runtime_candidate(venv_dir: Path) -> None:
    """Fail unless a candidate serves this installation and has clean deps.

    The check runs in the candidate interpreter as
    :mod:`daecore.server.candidate_check`. The updater itself is still
    executing old in-memory code, so importing in-process would validate the
    wrong runtime. The candidate receives the exact live home and must read
    every saved file the installation keeps at one exact version, then build
    its server, before activation. State compatibility runs before server
    import, so a key-access or schema refusal names the real boundary and
    leaves the active runtime untouched; validating an empty bootstrap home
    would not prove that the promoted runtime can serve the installation it is
    about to own.
    """
    from daecore.package_install import require_uv
    from daecore.paths import home

    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    python = venv_dir / sub / f'python{suffix}'
    # uv settings belong to installs: configured dependency metadata would
    # replace what the candidate actually has installed and hide a missing
    # requirement. `--no-config` skips discovered configuration files, and
    # dropping UV_* settings also drops UV_CONFIG_FILE, which uv still obeys.
    probe_env = {name: value for name, value in child_environment().items() if not name.upper().startswith('UV_')}
    probe_env.pop('PYTHONPATH', None)
    probe_env.pop('PYTHONHOME', None)
    probe_env['DAECORE_HOME'] = str(home())

    def run(label: str, command: Callable[[], list[str]], timeout: float):
        try:
            return runtime_use.runtime_run(
                command(),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout,
                env=probe_env,
                **no_window_kwargs(),
            )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'{label} could not run: {exc}') from exc

    # One process runs the state and server checks, within the time the two
    # separate probes it replaces had together.
    proc = run('candidate check', lambda: [
        str(python), '-I', '-B', '-X', 'utf8', '-m', 'daecore.server.candidate_check',
    ], 240)
    answer = _candidate_answer(proc)
    if answer is None:
        raise RuntimeError('candidate check failed' + _probe_detail(proc))
    if not answer['ok']:
        raise RuntimeError(f"{answer['check']} failed: {answer['error'][-2000:]}")
    # The uv command is built only now, so a missing uv is reported as the
    # dependency check, after the state and import refusals.
    proc = run('dependency check', lambda: [
        require_uv(str(python)), 'pip', 'check', '--no-config', '--python', str(python),
    ], 120)
    if proc.returncode != 0:
        raise RuntimeError('dependency check failed' + _probe_detail(proc))


def _candidate_answer(proc) -> dict[str, Any] | None:
    """The candidate's one JSON answer, or None when it broke the protocol."""
    try:
        answer = json.loads(proc.stdout)
    except (TypeError, ValueError):
        return None
    if (not isinstance(answer, dict) or answer.get('schema_version') != _CANDIDATE_CHECK_SCHEMA
            or type(answer.get('ok')) is not bool or answer['ok'] != (proc.returncode == 0)):
        return None
    if not answer['ok'] and not all(isinstance(answer.get(key), str) for key in ('check', 'error')):
        return None
    return answer


def _probe_detail(proc) -> str:
    detail = ((proc.stdout or '') + (proc.stderr or '')).strip()
    return f': {detail[-2000:]}' if detail else f' (exit {proc.returncode})'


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
    validation (import probe plus dependency check) runs against every staged or
    reused candidate before it can activate, and daemon process control's
    own target re-validation is the net that catches a broken pointer target
    before a daemon spawns against it.
    """
    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    scripts = venv_dir / sub
    return file_probe.path_exists(scripts / f'daecore{suffix}') and file_probe.path_exists(scripts / f'python{suffix}')


def update_in_progress() -> bool:
    """Whether a live explicit updater currently owns ``update.lock``."""
    from daecore.paths import home

    return startup.update_in_progress(home())


UPDATE_CONVERGENCE_ENV_VAR = 'DAECORE_UPDATE_CONVERGENCE'


def update_owner_is_live(pid: int, start: str) -> bool:
    """Prove the original coordinator still owns this home's OS update lock."""
    from daecore.daemon.runtime_switch import update_lock_path
    from daecore.held_lock import lock_is_held
    from daecore.lifecycle_gate import process_start_identity
    from daecore.relay_support.identity import read_lock_state

    if type(pid) is not int or pid <= 0 or not isinstance(start, str) or not start:
        return False
    try:
        path = update_lock_path()
        state = read_lock_state(path) or {}
        return (state.get('pid') == pid and state.get('state') == 'active'
                and state.get('purpose') in (None, 'update')
                and process_start_identity(pid) == start and lock_is_held(path))
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def update_convergence_owner() -> tuple[int, str] | None:
    """Ignore an ambient marker unless it names this home's live coordinator."""
    from daecore.paths import home

    try:
        value = json.loads(handoff_value(UPDATE_CONVERGENCE_ENV_VAR) or 'null')
        if (not isinstance(value, dict) or set(value) != {'home', 'pid', 'start'}
                or value['home'] != str(home().resolve())
                or not update_owner_is_live(value['pid'], value['start'])):
            return None
        return value['pid'], value['start']
    except (OSError, ValueError, TypeError, RecursionError, RuntimeError):
        return None


def update_convergence_environment() -> dict[str, str]:
    """Forward the original owner through candidate checks and convergence."""
    from daecore.lifecycle_gate import process_start_identity
    from daecore.paths import home

    owner = update_convergence_owner()
    if owner is None:
        pid = os.getpid()
        start = process_start_identity(pid)
        if not update_owner_is_live(pid, start):
            return {}
        owner = pid, start
    env = {UPDATE_CONVERGENCE_ENV_VAR: json.dumps({
        'home': str(home().resolve()), 'pid': owner[0], 'start': owner[1],
    }, separators=(',', ':'))}
    from daecore.daemon.runtime import recorded_seed_venv

    if (seed := recorded_seed_venv()) is not None:
        env['DAECORE_SEED_VENV'] = str(seed)
    return env


def _default_pip_install(venv_dir: Path, target_version: str) -> None:
    """Install the pinned release with the runtime installer."""
    from daecore.package_install import install_packages, runtime_executable

    python = runtime_executable(venv_dir, 'python')
    install_packages(str(python), (f'daecore=={target_version}',), compile=True)


def remove_runtime_tree(path: Path) -> bool:
    """Retire through the shared runtime owner, preserving live or unknown use."""
    from daecore.daemon.runtime_retirement import retire_candidate_runtime

    return retire_candidate_runtime(path)


__all__ = [
    'ConfigUnavailableError',
    'ServedEmbeddingIdentity',
    'embedding_transition_required',
    'index_embedding_identity',
    'profile_record_needs_rewrite',
    'CHANGELOG_URL',
    'DEFAULT_POLL_INTERVAL_SEC',
    'InstallOutcome',
    'POLL_TIMEOUT_SEC',
    'PYPI_JSON_URL',
    'UPDATE_CONVERGENCE_ENV_VAR',
    'update_convergence_environment',
    'update_convergence_owner',
    'update_owner_is_live',
    'VersionPollResult',
    'acquire_update_lock',
    'claim_human_release_notice',
    'committed_revision',
    'default_runtime_root',
    'install_side_by_side',
    'poll_pypi_latest',
    'refresh_release_notice',
    'remove_runtime_tree',
    'resolve_candidate_target',
    'start_release_notice_refresh',
    'update_in_progress',
    'validate_runtime_candidate',
    'validate_runtime_state_compatibility',
    'version_is_newer',
]


class ConfigUnavailableError(RuntimeError):
    """Configuration could not load — a hard stop, not compat uncertainty.

    Candidate convergence needs this same configuration. An unreadable index
    can require a fenced rebuild, but invalid configuration must be repaired
    before the updater can plan that work.
    """


@dataclass(frozen=True)
class ServedEmbeddingIdentity:
    contract: str
    corpus_provider: str
    corpus_realization: str
    query_realization: str
    generation: int | None


_UNREADABLE_EMBEDDING_IDENTITY = ServedEmbeddingIdentity(
    contract='unreadable',
    corpus_provider='unreadable',
    corpus_realization='unreadable',
    query_realization='unreadable',
    generation=None,
)


def embedding_transition_required(
    served: ServedEmbeddingIdentity | None,
    target_profile,
) -> bool:
    """Whether activating ``target_profile`` first owes new corpus vectors."""
    if served is None:
        return False
    from daecore.inference.profile import ModelRole

    target_corpus = target_profile.placement(ModelRole.CORPUS_EMBEDDING)
    target_query = target_profile.placement(ModelRole.QUERY_EMBEDDING)
    return (
        served.generation is None
        or served.contract != target_profile.embedding_compatibility.contract_id
        or served.corpus_provider != target_corpus.provider
        or served.corpus_realization != target_corpus.realization
        or served.query_realization != target_query.realization
    )


def _runtime_targets_match(recorded: object, current: Path | None) -> bool:
    if recorded is None or current is None:
        return recorded is None and current is None
    try:
        return Path(str(recorded)).resolve() == Path(current).resolve()
    except OSError:
        return False


def profile_record_needs_rewrite(
    record,
    *,
    target_profile,
    requested_mode: str,
    requested_source: str,
    current_runtime: Path | None,
    runtime_version: str,
    runtime_distribution: str,
    profile_suspect: bool,
) -> bool:
    """Whether verified runtime reality differs from the persisted authority."""
    if record is None:
        return True
    runtime = record.active_runtime
    return bool(
        record.active_profile != target_profile.profile_id
        or record.requested_mode != requested_mode
        or record.requested_source != requested_source
        or runtime.get('onnx_runtime_version') != runtime_version
        or runtime.get('distribution') != runtime_distribution
        or not _runtime_targets_match(runtime.get('runtime_target'), current_runtime)
        or record.verification.get('result') != 'pass'
        or record.acceleration_unfinished is not None
        or profile_suspect
    )


def index_embedding_identity() -> ServedEmbeddingIdentity | None:
    """The complete execution identity of the served index.

    ``None`` means no index exists. A present generation must carry every
    execution field; missing or unreadable metadata returns one explicit
    unreadable identity so the caller requires candidate-owned convergence.
    This never treats incomplete stamps as a compatible no-op.
    """
    from daecore.config import load_config

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 - the caller names the fault
        from daecore.term import reason

        raise ConfigUnavailableError(reason(exc)) from exc
    try:
        from daecore.storage.index import connections, metadata
        from daecore.storage.index.generations import index_exists

        if not index_exists(config.index_path):
            return None
        from daecore.storage.index.pointer import read_pointer

        pointer = read_pointer(config.index_path)
        conn = connections.open_db_readonly(config.index_path, allow_wal=True)
        try:
            values = {
                key: metadata.get_meta(conn, key)
                for key in (
                    'embed_compat_contract',
                    'corpus_embed_provider',
                    'corpus_embed_realization',
                    'query_embed_realization',
                )
            }
        finally:
            conn.close()
        if any(value is None for value in values.values()):
            return _UNREADABLE_EMBEDDING_IDENTITY
        return ServedEmbeddingIdentity(
            contract=str(values['embed_compat_contract']),
            corpus_provider=str(values['corpus_embed_provider']),
            corpus_realization=str(values['corpus_embed_realization']),
            query_realization=str(values['query_embed_realization']),
            generation=pointer.generation if pointer is not None else None,
        )
    except Exception:  # noqa: BLE001 - uncertainty must not skip the gate
        return _UNREADABLE_EMBEDDING_IDENTITY
