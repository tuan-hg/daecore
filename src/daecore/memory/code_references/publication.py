"""Capture, stage and verify one code reference round without holding the store writer across reads."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from itertools import batched

from daecore.memory.code_references import limits, listings
from daecore.memory.code_references.check_record import CHANGED
from daecore.memory.code_references.results import decide_result
from daecore.memory.code_references.rounds import NameCapture, RoundFence, RoundReport
from daecore.memory.code_references.rows import decide_rows
from daecore.memory.code_references.targets import (
    assertion_basis,
    current_targets,
    target_key,
    tracks_code_references,
)
from daecore.name_coverage import coverage_comparison_round


def _capture_batch(reader, records, assertions):
    ids = [record.id for record in records]
    events = reader.subject_events_for_records(ids)
    undone = reader.undone_effects(ids)
    targets = []
    for record in records:
        basis = assertion_basis(record, events[record.id], undone[record.id])
        assertions[record.id, basis.identity] = basis.release
        targets.extend(current_targets(record, basis))
    return ids, targets


def capture_targets(reader, cancelled):
    """Include retired memories so file filters can still find their current names."""
    removals = reader.name_removal_revision()
    before = reader.name_published_round()
    assertions, targets, witnesses = {}, [], {}
    for batch in reader.iter_record_batches(batch_size=256):
        if cancelled is not None and cancelled():
            raise InterruptedError('name target capture cancelled')
        tracked = [record for record in batch if tracks_code_references(record)]
        if not tracked:
            continue
        ids, current = _capture_batch(reader, tracked, assertions)
        targets.extend(current)
        keys = {target_key(target) for target in current}
        witnesses.update((tuple(row[:4]), row[4]) for row in reader.name_git_witnesses(before, ids)
                         if tuple(row[:3]) in keys)
    carried, listings = _previous_listings(reader, before)
    return NameCapture(before, removals, assertions, tuple(targets), witnesses, reader.name_floors(before), carried, listings)


def _previous_listings(reader, before):
    projects = reader.name_round_projects(before)
    carried = {key: p.scan_finished if p.unchecked is None else p.carried_since for key, p in projects.items()}
    listings = {key: (p.alias_map, p.root) for key, p in projects.items() if p.alias_map is not None}
    return {key: value for key, value in carried.items() if value is not None}, listings


def _round_entries(capture, decisions):
    """Pack decisions across read pages into short writes, including a header for assertions without names."""
    from daecore.memory.code_references.limits import ROUND_BATCH_ROWS, ROUND_RECORD_ROWS
    from daecore.memory.code_references.rounds import round_batches

    written = set()
    for batch in round_batches(decisions):
        entries = {}
        for target, rows, result in batch:
            entries.setdefault((target.record_id, target.assertion_id), []).append((target, rows, result))
        entry_list = []
        for (record_id, assertion_id), entry in entries.items():
            first = (record_id, assertion_id) not in written
            written.add((record_id, assertion_id))
            entry_list.append((record_id, assertion_id, first, entry))
        yield entry_list
    empty = ((record, assertion, True, []) for record, assertion in capture.assertions
             if (record, assertion) not in written)
    yield from batched(empty, max(1, ROUND_BATCH_ROWS // ROUND_RECORD_ROWS))


def _live_page(page, dropped, set_aside, counts):
    live = []
    for target in page:
        key = target_key(target)
        changed = key[:2] in dropped
        if not changed:
            live.append(target)
        if key in set_aside:
            continue
        _count_target(counts, changed)
    return live


def _count_target(counts, changed):
    for values in counts.values():
        values['eligible'] += 1
        if changed:
            values[CHANGED] = values.get(CHANGED, 0) + 1


class NamePublication:
    """Keep the predecessor and removal revision fixed across every short writer turn."""

    def __init__(self, database, snapshot, turn, cancelled):
        self.database = database
        self.snapshot = snapshot
        self.turn = turn
        self.cancelled = cancelled

    def publish(self, round_id, capture, projects, observations, set_aside, still_valid, clock):
        self.round_id = round_id
        self.capture = capture
        self.fence = RoundFence(round_id, capture.predecessor, capture.removals)
        self.enabled = {p.workspace_id for p in projects}
        self.checked = {p.workspace_id for p in projects if p.unchecked is None}
        self.set_aside = set_aside
        self.stored, self.listings, self.unwritten = [], [], []
        for project in projects:
            self._prepare_project(project)
        if not self._stage_listings():
            return RoundReport(False)
        if not self._stage_names(observations) or not self._retain():
            return RoundReport(False)
        return self._finish(still_valid, clock)

    def _stored_listing(self, project, kept):
        """Only a mutable listing with a small change can be patched in place."""
        listing = project.listing
        if kept is None:
            return listing.stored_as(project.workspace_id, self.round_id), None
        with self.snapshot() as reader:
            identity = reader.name_listing_identity(kept)
            if identity == listing.identity:
                return kept, None
            if identity != kept:
                with closing(reader.name_alias_pairs(kept)) as pairs:
                    change = listings.ListingChange.between(
                        kept, pairs, listing, limit=limits.LISTING_CHANGE_FILES)
                if change is not None:
                    return kept, change
        return listing.stored_as(project.workspace_id, self.round_id), None

    def _prepare_project(self, project):
        key = project.workspace_id
        alias_map, root = self.capture.listings.get(key, (None, None))
        latest = self.capture.floors.get(key)
        carried = None
        if project.unchecked is None:
            if project.listing is None:
                raise ValueError('a checked project needs its captured file listing')
            kept, root = alias_map, project.root
            alias_map, change = self._stored_listing(project, kept)
            self.listings.append((project.listing, alias_map, change))
            if alias_map != kept:
                self.unwritten.append((project.listing, alias_map))
            latest = max(value for value in (latest, project.finished_at) if value is not None)
        else:
            carried = self.capture.carried.get(key)
        self.stored.append((key, project.scan_id, project.boot_id, project.started_at, project.finished_at,
                            project.coverage_hash, None if project.unchecked is None else str(project.unchecked),
                            carried, latest, alias_map, root))

    def _stage_listings(self):
        # Claim each listing before writing any page so concurrent cleanup cannot remove it.
        with self.turn(1, self.cancelled):
            if not self.database.write_name_projects(self.fence, self.stored):
                return False
        for listing, alias_map in self.unwritten:
            with closing(listing.verified_pages()) as pages:
                for pairs in pages:
                    with self.turn(1, self.cancelled):
                        if not self.database.write_name_alias_pairs(self.fence, alias_map, pairs):
                            return False
        return True

    def _decisions(self, observations):
        descriptions = {}
        for page in batched(self.capture.targets, limits.ROUND_READ_NAMES):
            with self.snapshot() as reader:
                previous, results = reader.name_round_evidence(self.capture.predecessor, page, descriptions)
            for target in page:
                key = target_key(target)
                aside = key in self.set_aside
                seen = {} if aside else observations(target)
                release = self.capture.assertions[key[:2]]
                checks = {ws: seen.get(ws) if ws in self.checked else None for ws in self.enabled}
                rows = decide_rows(previous.get(key, {}), checks, round_id=self.round_id,
                                   asserted_at=target.asserted_at, reference=target.reference, release=release)
                result = decide_result(rows, results.get(key), enabled=self.enabled, target_key=key,
                                       release=release, set_aside=aside)
                cost = 1 + sum(1 + len(row.files) for row in rows.values())
                yield target.record_id, cost, (target, rows, result)

    def _stage_names(self, observations):
        with coverage_comparison_round():
            for batch in _round_entries(self.capture, self._decisions(observations)):
                with self.turn(1, self.cancelled):
                    if not self.database.write_name_batch(self.fence, batch):
                        return False
        return True

    def _retain(self):
        before = self.capture.predecessor
        if before is not None:
            with self.snapshot() as reader:
                if not reader.name_needs_retained(self.round_id, before):
                    return True
        return self._copy_previous()

    def _copy_previous(self):
        after, position = 0, 1
        while after is not None:
            with self.turn(position, self.cancelled):
                after = self.database.copy_name_retained(self.fence, after, max(1, limits.ROUND_BATCH_ROWS // 4))
            if after is False:
                return False
            position += 1
        return True

    def _report(self, reader):
        """Count against the independent capture, including extra identities outside requested pages."""
        staged = reader.name_staged_round(self.round_id)
        assertions = set(self.capture.assertions)
        inherited_missing, inherited_unexpected = staged.inherited
        broken = sum(reader.name_listing_identity(alias_map, change) != listing.identity
                     for listing, alias_map, change in self.listings)
        written = {tuple(project) for project in reader.name_round_projects(self.round_id).values()}
        built = set(self.stored)
        missing = (len(assertions - staged.headers - staged.dropped) + inherited_missing
                   + len(built - written) + broken)
        unexpected = (staged.rows + staged.results + len((staged.headers | staged.dropped) - assertions)
                      + len(staged.headers & staged.dropped) + inherited_unexpected + len(written - built))
        fresh = reader.name_outcome_counts(self.round_id)
        counts = {ws: {'eligible': 0, **fresh.get(ws, {})} for ws in self.checked}
        for page in batched(self.capture.targets, limits.ROUND_READ_NAMES):
            if self.cancelled is not None and self.cancelled():
                raise InterruptedError('name history verification cancelled')
            live = _live_page(page, staged.dropped, self.set_aside, counts)
            absent, matched = reader.check_staged_names(
                self.capture.predecessor, self.round_id, live, self.checked, self.set_aside, staged.headers)
            missing += absent
            unexpected -= matched
        return RoundReport(False, counts, missing=missing, unexpected=unexpected)

    def _finish(self, still_valid, clock):
        with self.snapshot() as reader:
            if not reader.name_round_may_write(self.fence):
                return RoundReport(False)
            stuck = reader.name_stuck_counts(self.round_id)
            report = self._report(reader)
        if report.missing or report.unexpected:
            return report
        with self.turn(1, self.cancelled):
            if not self.database.seal_name_round(self.fence):
                return RoundReport(False)
        if not still_valid():
            return RoundReport(False)
        with self.turn(1, None):
            if not self.database.publish_name_round(
                    self.fence, published_at=clock(),
                    listing_changes=tuple(change for *_, change in self.listings if change is not None)):
                return RoundReport(False)
        return replace(report, published=True, stuck=stuck)
