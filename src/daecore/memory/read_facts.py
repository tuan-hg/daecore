"""Shared memory meaning for evidence reads, separate from retry receipts.

Readers supply their admitted canonical snapshot. This owner never changes a
record, renews a citation, or mistakes a past operation for the current route.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, NotRequired, TypedDict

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


class CorrectionSummary(TypedDict):
    # A reply leaves out what a reader already knows: the fixed scope, a
    # resolution of `current`, and counts equal to what it shows.
    scope: NotRequired[Literal['direct']]
    resolution: NotRequired[Literal['current', 'retired', 'unavailable', 'cycle', 'limit_reached']]
    replaced_by: NotRequired[str]
    current_id: NotRequired[str]
    events: list[CorrectionGroup]
    events_total: NotRequired[int | None]
    relationships_shown: NotRequired[int]
    relationships_total: NotRequired[int | None]
    older_history: NotRequired[bool]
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


# The times a memory's read facts hold, as key paths a reply shows in local time.
READ_FACT_TIME_PATHS = (('correction', 'events', '[]', 'at'), ('adoption', 'at'),
                        ('support', 'code_references', 'since'), ('details', 'correction', 'events', '[]', 'at'))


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


def show_note_time(note: dict, calendar) -> dict:
    """``note`` dated as ``calendar`` shows it."""
    return {**note, 'at': calendar.show(parse_time(note['at']))}


def show_note_times(item: dict, calendar) -> dict:
    """``item`` with the notes its previews draw on dated as ``calendar`` shows them."""
    notes = (item.get('details') or {}).get('notes')
    if not notes:
        return item
    return {**item, 'details': {**item['details'], 'notes': [show_note_time(note, calendar) for note in notes]}}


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
        self._successors = {}
        self._lineage_sizes = {}
        self._judgments = {}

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

    def record(self, identity):
        if identity not in self._records:
            record = self.reader.get_record(identity)
            self._records[identity] = (record if record is not None and not record.pending_winner_for
                                       and self.admit(record) else None)
        return self._records[identity]

    def citation_judgments(self, record, *, fresh: bool = False):
        """The condition of each of ``record``'s citations, judged once in this snapshot.

        The index's last judgment serves a current memory, so its ``support``
        and every view of its citations agree; ``fresh`` judges now, as a
        retired memory needs, since the index keeps no judgment of its citations.
        """
        from daecore.memory.citation_upkeep import citation_judgments

        key = record.id, fresh
        if key not in self._judgments:
            self._judgments[key] = citation_judgments(record.citations, self.citations, self.record, self.admit,
                                                      fresh=fresh)
        return self._judgments[key]

    def facts(self, observation, *, location: bool = False) -> dict[str, Any]:
        """What a read shows about a memory beside its body. ``location`` adds, for an imported memory, where it
        sits now (``location``), for a reader that names its place."""
        from daecore.memory.support import memory_support

        record = observation.record
        origins = sorted(origin for origin in workspace_origins(
            record.workspace_id, record.metadata.get('corroboration_origins')) if origin is not None)
        facts = {'current': record.is_current, 'workspace_id': record.workspace_id}
        if len(origins) > 1 or origins and record.workspace_id is None:
            facts['origin_workspace_ids'] = origins
        if record.is_owned:
            rows = self.reader.correction_relationships(record.id, limit=LINEAGE_RELATIONSHIPS, newest=True)
            forgotten = self.reader.forgotten_predecessors(record.id)
            summary = self._summary(record, rows, forgotten)
            if summary is not None:
                facts['correction'] = summary
                facts['corrected'] = True
                if SUMMARY_RELATIONSHIPS < rows.total <= LINEAGE_RELATIONSHIPS:
                    expanded = {**summary, 'events': self._groups(rows.rows, forgotten, limit=LINEAGE_RELATIONSHIPS),
                                'relationships_shown': len(rows.rows)}
                    # These rows may show what the short summary only pointed past.
                    expanded.pop('older_history', None)
                    if missing := _unattributed(rows.rows):
                        expanded['links_without_history'] = missing
                    if self._reaches_further_back(record, rows.rows):
                        expanded['older_history'] = True
                    facts['details'] = {'correction': expanded}
            from daecore.memory.correction_state import adoption_fact

            latest = self.reader.latest_transition_for_record(record.id)
            if latest is not None and latest.kind == 'readopted':
                facts['adoption'] = adoption_fact(latest)
        support = memory_support(observation, self.citation_judgments(record),
                                 missing_names=self.names.missing(record) if self.names is not None else ())
        if support is not None:
            facts['support'] = support
        if notes := note_facts(annotation_previews(record)):
            facts['annotations'] = notes['annotations']
            facts['details'] = {**facts.get('details', {}), **notes['details']}
        if location and not record.is_owned:
            facts['location'] = self.imported_location(record)
        return facts

    def imported_location(self, record) -> dict[str, str]:
        """An imported memory's file within its source and heading path; only its file while the file's accepted
        version no longer places it, as while it awaits withdrawal."""
        from daecore.memory.records.origin_rights import mirrored_location

        found = mirrored_location(record.metadata)
        place = self.reader.read_file_place(record.id)
        if place is None or place.words is None:
            found.pop('section_path', None)
        return found

    def names_details(self, record):
        from daecore.memory.code_references.support import names_details

        return names_details(()) if self.names is None else self.names.details(record)

    def summary(self, record) -> CorrectionSummary | None:
        rows = self.reader.correction_relationships(record.id, limit=SUMMARY_RELATIONSHIPS, newest=True)
        return self._summary(record, rows, self.reader.forgotten_predecessors(record.id))

    def _groups(self, selected, forgotten, *, limit):
        groups = group_relationships(selected)
        by_id = {group['correction_id']: group for group in groups}
        for row in forgotten:
            group = by_id.get(row['correction_id'])
            if group is not None:
                group['replaced_forgotten'] = row['replaced_forgotten']
            elif not row['visible_predecessors'] and len(groups) < limit:
                # A surviving decision supplies these facts without adding a position to the memory's timeline.
                groups.append({key: value for key, value in row.items() if key != 'visible_predecessors'} | {'replaces': []})
        return groups

    def _summary(self, record, rows, forgotten) -> CorrectionSummary | None:
        selected = rows.rows[:SUMMARY_RELATIONSHIPS]
        resolution = self.successor(record)
        if not rows.total and not forgotten and record.is_current:
            return None
        summary: CorrectionSummary = {
            'scope': 'direct',
            'resolution': 'unavailable' if resolution.state == 'pending' else resolution.state,
            'events': self._groups(selected, forgotten, limit=SUMMARY_RELATIONSHIPS), 'events_total': rows.corrections,
            'relationships_shown': len(selected), 'relationships_total': rows.total,
        }
        if missing := _unattributed(selected):
            summary['links_without_history'] = missing
        if self._reaches_further_back(record, selected):
            summary['older_history'] = True
        if any(not group['visible_predecessors'] for group in forgotten):
            # The original relationship history may be incomplete even when every surviving fact is shown.
            summary.update(events_total=None, relationships_total=None)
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

    def lineage(self, record, *, after: int | str = 0) -> dict[str, Any]:
        """Page retained relationships in timeline order, then the decisions whose earlier entries are gone.

        A row position resumes the timeline. A correction id resumes the separate list of surviving decisions
        in date order. The page token binds both populations, including each decision's visible facts.
        """
        positioned = isinstance(after, int)
        page = self.reader.correction_relationships(record.id, after=after if positioned else 0,
                                                   limit=LINEAGE_RELATIONSHIPS + 1 if positioned else 1, component=True)
        rows = page.rows[:LINEAGE_RELATIONSHIPS] if positioned else ()
        forgotten = self.reader.forgotten_predecessors(record.id, component=True)
        remaining = [row for row in forgotten if not row['visible_predecessors']]
        count = len(remaining)
        if not positioned:
            # If the resume point disappeared, the changed membership invalidates the caller's cursor.
            offset = next((i + 1 for i, row in enumerate(remaining) if row['correction_id'] == after), count)
            remaining = remaining[offset:]
        facts = remaining[:LINEAGE_RELATIONSHIPS - len(rows)]
        more_rows = positioned and len(page.rows) > len(rows)
        more_facts = len(remaining) > len(facts)
        next_after = None
        if more_rows or (more_facts and not facts):
            next_after = rows[-1]['position']
        elif more_facts:
            next_after = facts[-1]['correction_id']
        groups = self._groups(rows, (row for row in forgotten if row['visible_predecessors']), limit=len(rows))
        membership = page.membership
        if forgotten:
            membership = hashlib.sha256(json.dumps([membership, forgotten], sort_keys=True).encode()).hexdigest()
        return {'scope': 'component', 'events': groups,
                'relationships_total': page.total, 'relationships_shown': len(rows),
                'events_total': page.corrections + count, 'complete': next_after is None,
                **({'corrections_with_forgotten_predecessors': [
                    {key: value for key, value in row.items() if key != 'visible_predecessors'} for row in facts
                ]} if facts else {}),
                **({'links_without_history': missing} if (missing := _unattributed(rows)) else {}),
                **({'after': next_after} if next_after is not None else {}),
                'membership': membership}


__all__ = ['replacement_link', 'MemoryRead', 'MemoryDecisionFacts', 'MemoryReadFacts', 'CorrectionSummary', 'CorrectionGroup',
           'READ_FACT_TIME_PATHS', 'note_facts', 'show_note_times']
