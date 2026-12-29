"""Which agent memory the user connected or refused: the saved file, its one writer, and recall eligibility."""
from __future__ import annotations

import json
import threading
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, read_posture
from daecore.file_replace import read_while_replaced
from daecore.memory.consent.entries import (
    LIFECYCLE_CURRENT,
    LIFECYCLE_DISCONNECTED,
    LIFECYCLE_DISCONNECTING,
    LIFECYCLE_PENDING,
    require_distinct_sources,
    validate_entry,
    validated_entries,
)
from daecore.memory.consent.state_files import (
    AgentMemoryFileError,
    SourceConsentError,
    SourceTransitionBusy,
    source_transition_guard,
    state_write_guard,
)
from daecore.paths import home
from daecore.time_utils import utc_now
from daecore.workspace.identity import root_key

if TYPE_CHECKING:
    from daecore.memory.native_import import NativeMemorySource

CONSENT_FILENAME = 'external_imports.json'
# Native-source consent describes the sources this installation can read on
# this machine. Nothing else writes it: continuity transfer converts another
# device's native memory into owned memory and leaves this ledger untouched.
CONSENT_SCHEMA_VERSION = 3
_CONSENT_WRITE_LOCK = threading.RLock()


class NativeConsentError(AgentMemoryFileError):
    """The saved connections cannot be used."""


class DamagedConsentError(NativeConsentError):
    """The saved connections hold what no Daecore could have written. Only the user knows what they chose, so
    setup asks again."""


def utc_timestamp() -> str:
    return utc_now().isoformat(timespec='seconds').replace('+00:00', 'Z')


def consent_path() -> Path:
    return home() / CONSENT_FILENAME


def consent_state() -> dict[str, dict[str, Any]]:
    """The saved connections and refusals by consent key. A file that cannot be used raises: read as empty, it
    would forget every refusal."""
    view = read_posture.current()
    if view is not None:
        return view.consent
    path = consent_path()
    try:
        raw = read_while_replaced(path)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise NativeConsentError(
            f'the agent memory connections cannot be read at {path}: {exception_text.reason(exc)}') from exc
    try:
        return _parsed(json.loads(raw.decode('utf-8')), path)
    except (ValueError, RecursionError) as exc:
        raise DamagedConsentError(
            f'the agent memory connections are damaged at {path}: {exc}', repair='daecore setup') from exc


def _parsed(document: object, path: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(document, dict):
        raise ValueError('it does not match the current document schema')
    version = document.get('schema_version')
    if type(version) is not int:
        raise ValueError(f'unsupported schema {version!r}')
    if version != CONSENT_SCHEMA_VERSION:
        raise NativeConsentError(
            f'the agent memory connections at {path} have unsupported schema {version}; '
            f'this Daecore expects {CONSENT_SCHEMA_VERSION}')
    if set(document) != {'schema_version', 'sources'}:
        raise ValueError('it does not match the current document schema')
    return validated_entries(document['sources'])


def keep_damaged_copy() -> Path:
    """Copy the connection file beside itself, for a person to look at, before setup replaces it."""
    from daecore._atomic_file import atomic_write_bytes

    path = consent_path()
    copy = path.with_name('external_imports.damaged.json')
    if not atomic_write_bytes(copy, read_while_replaced(path)):
        raise OSError(f'could not keep a copy of the damaged agent memory connections at {copy}')
    return copy


def save_consent_entries(entries: Mapping[str, dict[str, Any]]) -> None:
    """Publish the whole file; the caller holds `consent_write_guard`."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    try:
        for key, entry in entries.items():
            validate_entry(entry, subject=f'entry {key!r}')
            if entry['consent_key'] != key:
                raise ValueError(f'entry {key!r} has a mismatched key')
        require_distinct_sources(entries.values())
    except ValueError as exc:
        raise NativeConsentError(f'the agent memory connections were not saved: {exc}') from exc
    path = consent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema_version': CONSENT_SCHEMA_VERSION, 'sources': [entries[key] for key in sorted(entries)]}
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
        if not atomic_write_bytes(path, encoded):
            raise OSError(f'could not save the agent memory connections at {path}')


@contextmanager
def consent_write_guard() -> Iterator[None]:
    """Serialize consent read/modify/write across threads and processes."""
    with state_write_guard(consent_path(), _CONSENT_WRITE_LOCK):
        yield


def entry_segments(consent_key: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """One entry's folders, each with the segment that keeps its record identities apart."""
    segments = entry.get('source_segments')
    if not isinstance(segments, dict):
        raise NativeConsentError(f'native source {consent_key!r} has no segment identity map')
    return segments


def record_import_complete(
    sources: Sequence[NativeMemorySource],
    *,
    imported_count: int,
    complete_source_set: bool = True,
    departed: Collection[str] = frozenset(),
) -> bool:
    """Update one source after a complete scan or one partial route refresh.

    ``departed`` holds the ``root_key`` of each folder that outlived its wait
    and leaves the connection here.
    """
    if len({source.consent_key for source in sources}) != 1:
        raise ValueError('native import completion requires the folders of one source')
    if type(imported_count) is not int or imported_count < 0:
        raise ValueError('native import completion count must be a non-negative integer')
    key = sources[0].consent_key
    with consent_write_guard():
        entries = consent_state()
        entry = entries.get(key)
        if not _consent_entry_is_eligible(entry):
            return False
        segments = {} if complete_source_set else _segments_beside(entry, sources)
        segments |= {str(source.path): source.segment_key for source in sources if root_key(source.path) not in departed}
        now = utc_timestamp()
        entries[key] = {
            **entry,
            'last_indexed_at': now,
            'updated_at': now,
            # One watcher route cannot complete a pending whole-source replay.
            'lifecycle': LIFECYCLE_CURRENT if complete_source_set else entry['lifecycle'],
            'imported_count': imported_count,
            'source_paths': sorted(segments),
            'source_segments': segments,
        }
        save_consent_entries(entries)
        return True


def _segments_beside(entry: Mapping[str, Any], sources: Iterable[NativeMemorySource]) -> dict[str, str]:
    """The segments of the entry's folders that ``sources`` does not hold."""
    refreshed = {root_key(source.path) for source in sources}
    return {path: segment for path, segment in entry['source_segments'].items() if root_key(path) not in refreshed}


def _consent_entry_is_eligible(entry: Mapping[str, Any] | None) -> bool:
    return (
        entry is not None and entry.get('enabled') is True
        and entry.get('lifecycle') not in {LIFECYCLE_DISCONNECTING, LIFECYCLE_DISCONNECTED}
    )


def eligible_consent_keys(state: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    """Resolve a consent snapshot once for a native population query."""
    return tuple(key for key, entry in state.items() if _consent_entry_is_eligible(entry))


def imported_record_is_eligible(record: Any, state: Mapping[str, Mapping[str, Any]] | None = None) -> bool:
    """Recall eligibility for one imported record follows current consent."""
    from daecore.memory.records.coordinates import Origin

    if getattr(record, 'origin', None) is not Origin.IMPORTED:
        return True
    metadata = getattr(record, 'metadata', None) or {}
    consent_key = metadata.get('_daecore_source_consent_key')
    if not isinstance(consent_key, str) or not consent_key:
        return False
    entry = (state if state is not None else consent_state()).get(consent_key)
    return _consent_entry_is_eligible(entry) and metadata.get('_daecore_source_id') == entry['source_id']


__all__ = [
    'CONSENT_FILENAME',
    'CONSENT_SCHEMA_VERSION',
    'LIFECYCLE_CURRENT',
    'LIFECYCLE_DISCONNECTED',
    'LIFECYCLE_DISCONNECTING',
    'LIFECYCLE_PENDING',
    'AgentMemoryFileError',
    'DamagedConsentError',
    'NativeConsentError',
    'SourceConsentError',
    'SourceTransitionBusy',
    'consent_path',
    'consent_state',
    'consent_write_guard',
    'eligible_consent_keys',
    'entry_segments',
    'imported_record_is_eligible',
    'keep_damaged_copy',
    'record_import_complete',
    'save_consent_entries',
    'source_transition_guard',
    'state_write_guard',
    'utc_timestamp',
]
