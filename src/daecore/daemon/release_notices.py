"""Knowing a newer release exists, and saying so once.

The daemon may refresh a bounded release notice in the background, but that path can only write
``~/.daecore/update-state.json``; it cannot build, flip, restart or otherwise change a runtime. ``[updates] check =
false`` disables these checks and notices only; it never changes an explicit update.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import runtime_use
from daecore.daemon import update_ownership, update_state
from daecore.daemon._version_util import parse_version_tuple
from daecore.relay_support import startup
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import executable_path, no_window_kwargs

PYPI_JSON_URL = 'https://pypi.org/pypi/daecore/json'
"""PyPI's per-project JSON metadata endpoint for daecore."""

POLL_TIMEOUT_SEC: float = 10.0
"""HTTP timeout for the PyPI poll.  Kept short so a network blip does
not stall the daemon's bootstrap path."""

DEFAULT_POLL_INTERVAL_SEC: float = 24 * 3600
"""Minimum interval between passive release checks and human notices."""

CHANGELOG_URL = 'https://github.com/tuan-hg/daecore/blob/main/CHANGELOG.md'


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
    re-reads the state under the lock, drops a stale result if an explicit
    update changed the active source while the probe was in flight, and
    otherwise adds the result to what it read, so a notice claimed meanwhile
    stays claimed.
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
        found = dict(latest_revision=latest_revision, check_error=check_error)
    else:
        poll = poll_pypi_latest(urlopen=urlopen)
        found = dict(
            latest_version=(
                poll.latest_version
                if poll.latest_version is not None
                and version_is_newer(poll.latest_version, state.installed_version)
                else None
            ),
            check_error=poll.error,
        )

    from daecore.paths import home
    lock = update_ownership.acquire_update_lock(startup.update_lock_path(home()), notice_only=True)
    if lock is None:
        return False
    try:
        try:
            current = update_state.read_update_state()
        except update_state.UpdateStateError:
            return False
        if not update_state.same_update_provenance(current, prior):
            return False
        # With no saved state yet, the receipt built before the probe is the base.
        update_state.write_update_state(replace(current or state, checked_at=observed_at, **found))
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
    lock = update_ownership.acquire_update_lock(startup.update_lock_path(home()), notice_only=True)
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


__all__ = [
    'CHANGELOG_URL',
    'DEFAULT_POLL_INTERVAL_SEC',
    'POLL_TIMEOUT_SEC',
    'PYPI_JSON_URL',
    'VersionPollResult',
    'claim_human_release_notice',
    'committed_revision',
    'direct_artifact_origin',
    'poll_pypi_latest',
    'refresh_release_notice',
    'start_release_notice_refresh',
    'version_is_newer',
]
