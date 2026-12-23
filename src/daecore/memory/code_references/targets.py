"""The files a memory's text names, bound to the text as its author last asserted it."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from daecore.file_read import lexical_path
from daecore.memory.records.continuity_provenance import is_native_absorption
from daecore.memory.records.contracts import (
    ASSERTION_EVENT_TYPES,
    MemoryEventType,
    latest_arrival_index,
)
from daecore.memory.records.origin_rights import recorded_time
from daecore.memory.records.schema import parse_time
from daecore.named_references import NamedReference, extract_names

ASSERTION_BASIS_EVENT_TYPES = ASSERTION_EVENT_TYPES | {
    MemoryEventType.ARRIVED, MemoryEventType.CORRECTION_REVERTED, MemoryEventType.HOLD_RELEASED,
}


@dataclass(frozen=True, slots=True)
class AssertionBasis:
    identity: str
    asserted_at: float
    content_digest: str
    # The latest arrival, undone correction or released hold since the assertion, in the order the store wrote
    # them: a result or file match counts for the text only when its evidence was gathered under this release.
    # None when there is none.
    release: str | None = None


def _authored_assertion(event) -> bool:
    if event.event_type not in ASSERTION_EVENT_TYPES or is_native_absorption(event) or event.is_duplicate_arrival:
        return False
    # Conversion wrote these events without anyone endorsing the text again.
    # The names keep the date of the last authored assertion.
    return not (event.event_type is MemoryEventType.REAFFIRMED
                and event.reason == 'memory-core.v6: active at lifecycle cutover'
                and event.metadata == {'migration_id': 'memory-core.v6'})


def assertion_basis(record, events, undone) -> AssertionBasis:
    """Bind text to its current authored assertion, preserving an undone one.

    Authored assertions survive transfer. Arrival changes the local binding
    and requires a fresh local check; it does not replace the author's date.
    A note, label or mechanical copy contributes no new assertion.
    """
    written, _basis = recorded_time(record.origin, record.created_at, record.metadata)
    asserted_at = parse_time(written).timestamp()
    arrival = latest_arrival_index(events)
    local = events[arrival + 1:] if arrival is not None else events
    cancelled = undone.assertions(events)
    assertions = [event for event in events if _authored_assertion(event)
                  and event.event_id not in cancelled]
    anchor = assertions[-1] if assertions else None
    if anchor is not None:
        asserted_at = anchor.created_at.timestamp()
    # The latest release in the order the store wrote them, never by their times, which a clock set back can
    # reorder; an arrival comes before every local event.
    releases = [event for event in local
                if event.event_type in {MemoryEventType.CORRECTION_REVERTED, MemoryEventType.HOLD_RELEASED}]
    if releases:
        release = releases[-1].event_id
    else:
        release = events[arrival].event_id if arrival is not None else None
    digest = hashlib.sha256(record.content.encode('utf-8')).hexdigest()
    identity = hashlib.sha256(json.dumps((record.incarnation_id, digest, written,
                                          events[arrival].event_id if arrival is not None else None,
                                          anchor.event_id if anchor is not None else None),
                                         separators=(',', ':')).encode()).hexdigest()
    return AssertionBasis(identity, asserted_at, digest, release)


@dataclass(frozen=True, slots=True)
class NameTarget:
    record_id: str
    incarnation_id: str
    assertion_id: str
    asserted_at: float
    content_digest: str
    reference: NamedReference
    key: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'key', hashlib.sha256(json.dumps(
            (self.reference.value, sorted(self.reference.kinds)),
            ensure_ascii=False, separators=(',', ':')).encode()).hexdigest())


_ABSOLUTE = re.compile(r'/|[A-Za-z]:/')


def root_parts(root_paths) -> tuple[tuple[str, ...], ...]:
    """Enabled projects' roots as path parts, spelled the way checks spell the files under them."""
    return tuple(PurePosixPath(lexical_path(path).as_posix()).parts for path in root_paths)


def outside_every_root(reference: NamedReference, roots) -> bool:
    """Whether no check could find ``reference``: a home path, a path holding ``..``, or an absolute path no
    enabled project's root holds.

    A check places each file under its project's registered root and matches a
    path's parts exactly, never expanding ``~`` or resolving ``..``. Such a path
    is set aside: kept, with any history it has, but neither checked nor counted
    while no check could find it. ``roots`` comes from ``root_parts``.
    """
    if 'path' not in reference.kinds:
        return False
    parts = PurePosixPath(reference.value).parts
    if parts[:1] == ('~',) or '..' in parts:
        return True
    if not _ABSOLUTE.match(reference.value):
        return False
    return not any(parts[:len(root)] == root for root in roots)


def tracks_code_references(record) -> bool:
    """Whether Daecore checks the files this memory names: owned memories only.

    An imported memory belongs to the agent that wrote it, which keeps it up to
    date, so it has no tracked names, counts, flags or file matches.
    """
    return record.is_owned


def current_targets(record, basis) -> tuple[NameTarget, ...]:
    return tuple(NameTarget(record.id, record.incarnation_id, basis.identity, basis.asserted_at,
                            basis.content_digest, reference) for reference in extract_names(record.content))


def target_key(target: NameTarget) -> tuple[str, str, str]:
    return target.record_id, target.assertion_id, target.key


__all__ = ['ASSERTION_BASIS_EVENT_TYPES', 'AssertionBasis', 'NameTarget', 'assertion_basis', 'current_targets',
           'outside_every_root', 'root_parts', 'target_key', 'tracks_code_references']
