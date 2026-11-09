"""Shared memory meaning for evidence reads, separate from retry receipts.

Readers supply their admitted canonical snapshot. This owner never changes a
record, renews a citation, or mistakes a past operation for the current route.
"""
from __future__ import annotations

import json
from typing import Any, Literal, NotRequired, TypedDict

from daecore.link_contract import SUPPORT_PRIORITY
from daecore.memory.correction_state import resolve_successor
from daecore.memory.records.annotations import (
    NoteDisclosure,
    annotation_previews,
    latest_change_order,
    note_preview_block,
)
from daecore.memory.records.schema import workspace_origins
from daecore.memory.support import MemorySupport
from daecore.time_utils import parse_time

SUMMARY_RELATIONSHIPS = 4
LINEAGE_RELATIONSHIPS = 32
SUCCESSOR_HOPS = 256


class CorrectionRoute(TypedDict):
    id: str
    replaced_by: str


class CorrectionGroup(TypedDict):
    correction_id: str
    operation: Literal['replace', 'merge', 'retire']
    at: str
    reason: str | None
    replaces: list[str]
    replacement: NotRequired[str]
    replacement_unavailable: NotRequired[bool]
    replaced_forgotten: NotRequired[int]
    current_replacements: NotRequired[list[CorrectionRoute]]
    reason_citations_total: NotRequired[int]
    reason_evidence: NotRequired[dict[str, Any]]
    reason_support: NotRequired[dict[str, Any]]
    reason_citations: NotRequired[list[dict[str, str]]]


class CorrectionSummary(TypedDict):
    scope: Literal['direct']
    resolution: Literal['current', 'retired', 'unavailable', 'cycle', 'limit_reached']
    replaced_by: NotRequired[str]
    current_id: NotRequired[str]
    events: list[CorrectionGroup]
    events_total: int | None
    relationships_shown: int
    relationships_total: int | None
    older_history: NotRequired[bool]
    history: dict[str, Any]
    links_without_history: NotRequired[list[CorrectionRoute]]


class MemoryDecisionFacts(TypedDict, total=False):
    current: bool
    corrected: bool
    correction: CorrectionSummary
    support: MemorySupport
    adoption: dict[str, Any]


class MemoryReadDetails(TypedDict, total=False):
    correction: CorrectionSummary
    # Every active note, latest change first, as the reply's previews draw them.
    notes: list[dict[str, Any]]


class MemoryReadFacts(MemoryDecisionFacts, total=False):
    details: MemoryReadDetails
    annotations: NoteDisclosure


CORRECTION_TIME_PATHS = (('correction', 'events', '[]', 'at'), ('adoption', 'at'),
                         ('details', 'correction', 'events', '[]', 'at'))


def group_relationships(rows) -> list[CorrectionGroup]:
    """Group only facts from the same correction; preserve page order."""
    grouped = {}
    for row in rows:
        identity = row['correction_id']
        if identity is None:
            continue
        facts = {key: row[key] for key in ('correction_id', 'operation', 'at', 'reason')}
        if row['replacement'] is not None:
            facts['replacement'] = row['replacement']
        if row['unavailable']:
            facts['replacement_unavailable'] = True
        if identity not in grouped:
            grouped[identity] = {**facts, 'replaces': []}
        elif {key: value for key, value in grouped[identity].items() if key not in {'replaces', 'current_replacements'}} != facts:
            raise ValueError('a correction has inconsistent retained descriptors')
        grouped[identity]['replaces'].append(row['predecessor'])
        if row['current_replacement'] is not None and row['current_replacement'] != row['replacement']:
            grouped[identity].setdefault('current_replacements', []).append({
                'id': row['predecessor'], 'replaced_by': row['current_replacement'],
            })
    return list(grouped.values())


def note_facts(notes) -> dict[str, Any]:
    """What every view's entry carries for a memory holding ``notes``: the
    count every reply shows, and the notes its previews draw on."""
    if not notes:
        return {}
    return {'annotations': note_preview_block(notes), 'details': {'notes': latest_change_order(notes)}}


def show_note_times(item: dict, calendar) -> dict:
    """``item`` with the notes its previews draw on dated as ``calendar`` shows them."""
    notes = (item.get('details') or {}).get('notes')
    if not notes:
        return item
    return {**item, 'details': {**item['details'], 'notes': [
        {**note, 'at': calendar.show(parse_time(note['at']))} for note in notes]}}


def _unattributed(rows):
    return [{'id': row['predecessor'], 'replaced_by': row['current_replacement']}
            for row in rows if row['correction_id'] is None]


def replacement_link(row):
    """One visible predecessor/winner link from retained history or its route.

    A surviving route is used only when the original winner is unavailable;
    it never acquires the missing correction's meaning or changes current_id.
    """
    winner = row['link_winner']
    if winner is None:
        return None
    detail = ({'correction': row['operation'], 'correction_id': row['correction_id']}
              if row['replacement'] is not None else {'route': True})
    return row['predecessor'], winner, detail


class MemoryRead:
    """One snapshot's cached records and their shared public read facts."""

    def __init__(self, reader, *, admit=lambda record: record.is_owned, citations=None, names=None):
        self.reader = reader
        self.admit = admit
        self.citations = citations
        self.names = names
        self._records = {}
        self._reason_facts = {}
        self._successors = {}
        self._lineage_sizes = {}

    def successor(self, record):
        """The existing exact successor proof, reused within this snapshot."""
        if record.id not in self._successors:
            self._successors[record.id] = resolve_successor(record, self.record, max_hops=SUCCESSOR_HOPS)
        return self._successors[record.id]

    def lineage_members(self, record_id: str) -> int:
        """Count each visible replacement component once for this reader."""
        if record_id not in self._lineage_sizes:
            members = self.reader.replacement_component(record_id)
            self._lineage_sizes.update(dict.fromkeys(members, len(members)))
        return self._lineage_sizes[record_id]

    def _reason_evidence(self, row):
        """Historical reason support is distinct from editable body citations."""
        from daecore.memory.citation_upkeep import citation_states

        identity = row['correction_id']
        if identity not in self._reason_facts:
            entries = json.loads(row.get('reason_citations') or '[]')
            facts, references = {}, []
            if entries:
                states = citation_states(entries, self.citations, self.record, self.admit)
                # Event citations have no guaranteed status-cache projection.
                # Missing judgments remain unknown, never implicitly current.
                states = ['unavailable' if state == 'pending' else state for state in states]
                references = [{'target_id': entry['target_id'], 'status': state}
                              for entry, state in zip(entries, states, strict=True)]
                facts = {'reason_citations_total': len(entries),
                         'reason_evidence': {'tool': 'inspect', 'id': row['predecessor'], 'include': ['events']}}
                problems = [reference for reference in references if reference['status'] != 'current']
                if problems:
                    order = (*SUPPORT_PRIORITY, 'unavailable')
                    worst = min(problems, key=lambda item: order.index(item['status']))
                    facts['reason_support'] = {**worst, 'more': len(problems) > 1}
            self._reason_facts[identity] = facts, references
        return self._reason_facts[identity]

    def _relationships(self, rows, *, references=False):
        events = group_relationships(rows)
        by_id = {row['correction_id']: row for row in rows if row['correction_id'] is not None}
        for event in events:
            facts, citations = self._reason_evidence(by_id[event['correction_id']])
            event.update(facts)
            if references and citations:
                event['reason_citations'] = citations
        return events

    def record(self, identity):
        if identity not in self._records:
            record = self.reader.get_record(identity)
            self._records[identity] = (record if record is not None and not record.pending_winner_for
                                       and self.admit(record) else None)
        return self._records[identity]

    def facts(self, observation) -> dict[str, Any]:
        from daecore.memory.support import memory_support

        record = observation.record
        origins = sorted(origin for origin in workspace_origins(
            record.workspace_id, record.metadata.get('corroboration_origins')) if origin is not None)
        facts = {'current': record.is_current, 'workspace_id': record.workspace_id}
        if len(origins) > 1 or origins and record.workspace_id is None:
            facts['origin_workspace_ids'] = origins
        if record.is_owned:
            rows = self.reader.correction_relationships(record.id, limit=LINEAGE_RELATIONSHIPS, newest=True)
            summary = self._summary(record, rows)
            if summary is not None:
                facts['correction'] = summary
                facts['corrected'] = True
                if rows.total <= LINEAGE_RELATIONSHIPS and (rows.total > SUMMARY_RELATIONSHIPS or
                        any(event.get('reason_citations_total') for event in summary['events'])):
                    expanded = {**summary, 'events': self._relationships(rows.rows, references=True),
                                'relationships_shown': len(rows.rows)}
                    # These rows may show what the short summary only pointed past.
                    expanded.pop('older_history', None)
                    if missing := _unattributed(rows.rows):
                        expanded['links_without_history'] = missing
                    if self._reaches_further_back(record, rows.rows):
                        expanded['older_history'] = True
                    facts['details'] = {'correction': expanded}
            from daecore.memory.correction_state import adoption_fact
            from daecore.memory.records.contracts import MemoryEventType

            latest = self.reader.latest_transition_for_record(record.id)
            if latest is not None and latest[1].event_type is MemoryEventType.READOPTED:
                facts['adoption'] = adoption_fact(latest[1])
        support = memory_support(observation, self.citations, self.record, self.admit,
                                 missing_names=self.names.missing(record) if self.names is not None else ())
        if support is not None:
            facts['support'] = support
        if notes := note_facts(annotation_previews(record)):
            facts['annotations'] = notes['annotations']
            facts['details'] = {**facts.get('details', {}), **notes['details']}
        return facts

    def names_details(self, record):
        from daecore.memory.name_support import names_details

        if self.names is None:
            return names_details(())
        missing = self.names.missing(record)
        return names_details(missing, self.names.acknowledged.get(record.id, ()))

    def summary(self, record) -> CorrectionSummary | None:
        rows = self.reader.correction_relationships(record.id, limit=SUMMARY_RELATIONSHIPS, newest=True)
        return self._summary(record, rows)

    def _summary(self, record, rows) -> CorrectionSummary | None:
        selected = rows.rows[:SUMMARY_RELATIONSHIPS]
        resolution = self.successor(record)
        if not rows.total and record.is_current:
            # Privacy removal can leave winner-side provenance after every
            # predecessor event has gone. It proves a correction, not a list
            # of missing identities or a complete retained event history.
            from daecore.memory.correction import correction_summary

            retained = correction_summary(record)
            if retained is None:
                return None
        else:
            retained = None
        summary: CorrectionSummary = {
            'scope': 'direct',
            'resolution': 'unavailable' if resolution.state == 'pending' else resolution.state,
            'events': self._relationships(selected), 'events_total': rows.corrections,
            'relationships_shown': len(selected), 'relationships_total': rows.total,
            'history': {'tool': 'inspect', 'id': record.id, 'include': ['lineage', 'bodies']},
        }
        if missing := _unattributed(selected):
            summary['links_without_history'] = missing
        if self._reaches_further_back(record, selected):
            summary['older_history'] = True
        if retained is not None:
            summary.update(events_total=None, relationships_total=None)
            if retained.get('correction_id') and retained.get('at'):
                summary['events'] = [{
                    'correction_id': retained['correction_id'], 'at': retained['at'],
                    'reason': retained.get('reason'), 'operation': 'merge' if
                    'corrected_memory_ids' in retained else 'replace', 'replaces': [], 'replacement': record.id,
                }]
                if retained.get('forgotten'):
                    summary['events'][0]['replaced_forgotten'] = retained['forgotten']
        if not record.is_current:
            row = self.reader.replacement_relationship(record.id)
            link = replacement_link(row) if row is not None else None
            if link is not None:
                summary['replaced_by'] = link[1]
        if resolution.state == 'current' and resolution.last_available.id != record.id:
            summary['current_id'] = resolution.last_available.id
        return summary

    def _reaches_further_back(self, record, rows) -> bool:
        """Whether a memory these rows show as replaced by this one replaced a memory they do not show."""
        shown = {record.id} | {row[key] for row in rows for key in ('predecessor', 'replacement', 'current_replacement')}
        replaced = {row['predecessor'] for row in rows if record.id in (row['replacement'], row['current_replacement'])}
        return any(set(self.reader.replaced_memories(identity)) - shown for identity in sorted(replaced - {record.id}))

    def lineage(self, record, *, after: int = 0) -> dict[str, Any]:
        page = self.reader.correction_relationships(record.id, after=after,
                                                   limit=LINEAGE_RELATIONSHIPS + 1, component=True)
        rows = page.rows[:LINEAGE_RELATIONSHIPS]
        more = len(page.rows) > len(rows)
        return {'scope': 'component', 'events': self._relationships(rows, references=True),
                'relationships_total': page.total, 'relationships_shown': len(rows),
                'events_total': page.corrections, 'complete': not more,
                **({'links_without_history': missing} if (missing := _unattributed(rows)) else {}),
                **({'after': rows[-1]['position']} if more else {}), 'membership': page.membership}


__all__ = ['replacement_link', 'MemoryRead', 'MemoryDecisionFacts', 'MemoryReadFacts', 'CorrectionSummary', 'CorrectionGroup',
           'CORRECTION_TIME_PATHS', 'note_facts', 'show_note_times']
