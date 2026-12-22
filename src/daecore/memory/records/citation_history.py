"""A record's citation changes in order: the revision they reach, the set they replay to, and how to undo some of them."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from daecore.memory.records.citations import CitationError
from daecore.memory.records.contracts import (
    REVISION_TOKEN_WIDTH,
    MemoryEventType,
    is_revision_token,
)


class CitationRevertConflict(CitationError):
    """A correction's citation delta has no safe inverse in the retained history."""

    def __init__(self, message: str) -> None:
        super().__init__('citation_revert_conflict', message)


def _token(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:REVISION_TOKEN_WIDTH]


def initial_citations_revision(incarnation_id: str) -> str:
    """The token of an empty, never-edited citation set for one incarnation."""
    return _token(f'citations.v1\n{incarnation_id}')


def citations_revision_for(record: Any) -> str:
    return record.citations_revision or initial_citations_revision(str(record.incarnation_id))


def next_citations_revision(previous: str, delta: dict[str, Any]) -> str:
    """Advance the chain: every change, including a reassertion, moves it."""
    written = json.dumps(delta, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return _token(f'citations.v1\n{previous}\n{written}')


def same_assertion(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Reassertion time can differ; endpoint bindings and locators must agree."""
    return {key: value for key, value in first.items() if key != 'at'} == {
        key: value for key, value in second.items() if key != 'at'
    }


class _CitationHistory:
    """A record's ordered citation events. Reduction tolerates and reports a broken chain; inversion refuses one, and
    proves the current set only when canceling the chosen effects can change it."""

    def __init__(self, events, incarnation_id):
        self._events = events
        self._incarnation_id = incarnation_id
        self._order()

    def _order(self):
        changes = [event for event in self._events if event.event_type is MemoryEventType.CITATIONS_CHANGED]
        self._by_previous = {}
        for event in changes:
            self._by_previous.setdefault((event.metadata or {}).get('previous_revision'), []).append(event)
        self._ordered, self._consistent = [], True
        self._revision = initial_citations_revision(self._incarnation_id)
        self._follow_chain()
        if len(self._ordered) != len(changes):
            self._consistent = False

    def _follow_chain(self):
        while (event := self._next_event()) is not None:
            self._ordered.append(event)
            next_token = (event.metadata or {}).get('revision')
            if not is_revision_token(next_token):
                self._consistent = False
                return
            self._revision = next_token

    def _next_event(self):
        candidates = self._by_previous.pop(self._revision, [])
        if not candidates:
            return None
        if len(candidates) > 1:
            self._consistent = False
            candidates.sort(key=lambda event: (event.created_at, event.event_id))
        return candidates[0]

    @staticmethod
    def _apply(entries, added, removed):
        for edge in removed:
            entries.pop(edge, None)
        entries.update(added)

    def _replay(self):
        entries = {}
        for event in self._ordered:
            metadata = event.metadata or {}
            added = {entry['edge_id']: dict(entry) for entry in metadata.get('added') or []
                     if isinstance(entry, dict) and isinstance(entry.get('edge_id'), str)}
            self._apply(entries, added, (str(edge) for edge in metadata.get('removed') or []))
        return list(entries.values())

    def reduced(self):
        return self._replay(), self._revision, self._consistent

    def _require_effects(self, record, effect_ids):
        if not self._consistent or not effect_ids <= {event.event_id for event in self._ordered}:
            self._refuse_inverse(record)

    @staticmethod
    def _refuse_inverse(record):
        raise CitationRevertConflict(
            f'the citation history of {record.id} does not replay to its current set; '
            'the correction cannot be undone safely',
        )

    def _scope(self, effect_ids):
        touched, material = set(), False
        for event in self._ordered:
            if event.event_id in effect_ids:
                touched.update(entry['edge_id'] for entry in event.metadata['added'])
                touched.update(event.metadata['removed'])
                touched.update(event.metadata['reasserted'])
                material |= bool(event.metadata['added'] or event.metadata['removed'])
        return touched, material

    def _needs_replay(self, touched, material, canceled):
        if material:
            return True
        for event in self._ordered:
            if event.event_id not in canceled:
                continue
            changed = {entry['edge_id'] for entry in event.metadata['added']} | set(event.metadata['removed'])
            if touched & changed:
                return True
        return False

    def _require_current(self, record):
        if self._revision != citations_revision_for(record):
            self._refuse_inverse(record)
        if not citations_match(self._replay(), record.citations):
            self._refuse_inverse(record)

    def _surviving_assertions(self, canceled, compensating):
        self._canceled = canceled
        self._compensating = compensating
        self._actual, self._desired = {}, {}
        for event in self._ordered:
            self._apply_inverse_event(event)
        return self._actual, self._desired

    def _apply_inverse_event(self, event):
        metadata = event.metadata
        added = {entry['edge_id']: entry for entry in metadata['added']}
        self._apply(self._actual, added, metadata['removed'])
        if event.event_id in self._canceled:
            return
        if event.event_id in self._compensating:
            return
        self._apply(self._desired, added, metadata['removed'])
        for edge in metadata['reasserted']:
            if edge not in self._actual:
                raise CitationRevertConflict('an independent citation assertion has no retained binding')
            self._desired[edge] = self._actual[edge]

    def inverse(self, record, effect_ids, undone):
        self._require_effects(record, effect_ids)
        canceled = undone.citations(self._events)
        touched, material = self._scope(effect_ids)
        if not self._needs_replay(touched, material, canceled):
            return [], []
        self._require_current(record)
        actual, desired = self._surviving_assertions(canceled | effect_ids, undone.compensating(self._events))
        restore = [desired[edge] for edge in sorted(touched) if edge in desired and desired[edge] != actual.get(edge)]
        remove = sorted(edge for edge in touched if edge in actual and edge not in desired)
        return restore, remove


def reduce_citations(events: list[Any], *, incarnation_id: str) -> tuple[list[dict[str, Any]], str, bool]:
    """Reduce the retained chain, reporting inconsistency without repairing it."""
    return _CitationHistory(events, incarnation_id).reduced()


def citations_match(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> bool:
    """Equal assertion sets include bindings and locators, not just edge names."""
    return sorted(first, key=lambda entry: entry['edge_id']) == sorted(
        second, key=lambda entry: entry['edge_id'],
    )


def correction_citation_inverse(record: Any, events: list[Any], *, effect_ids: frozenset[str], undone) -> tuple[list, list[str]]:
    """Undo correction-owned effects while retaining independent assertions."""
    if not effect_ids:
        return [], []
    return _CitationHistory(events, str(record.incarnation_id)).inverse(record, effect_ids, undone)


__all__ = [
    'CitationRevertConflict', 'citations_match', 'citations_revision_for', 'correction_citation_inverse',
    'initial_citations_revision', 'next_citations_revision', 'reduce_citations', 'same_assertion',
]
