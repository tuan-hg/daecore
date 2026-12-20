"""Compose captured memory assertions with completed workspace inventories."""
from __future__ import annotations

import json
import os
import time
from contextlib import ExitStack, closing
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

from daecore.config import load_authority, resolve_workspace_policy
from daecore.file_read import lexical_path
from daecore.memory.name_state import (
    AliasListing,
    ListingChanged,
    NameCapture,
    NameObservation,
    RoundProject,
    RoundReport,
    UncheckedReason,
    outside_every_root,
    root_parts,
    target_key,
)
from daecore.memory.name_support import current_name_support
from daecore.memory.records.authorship import MemoryAuthor
from daecore.name_presence import NameMatcher
from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.name_moves import NameMoves
from daecore.storage.database import DB_ERRORS
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.name_inventory import (
    EMPTY_TOKENS,
    decode_tokens,
    inventory_files,
    inventory_path_pages,
    inventory_signature,
    read_scan,
)
from daecore.storage.index.pointer import resolve_index_path


def _stored_path(signature):
    fields = json.loads(signature)
    if not isinstance(fields, list) or len(fields) < 2:
        raise ValueError('invalid name inventory path')
    if not isinstance(fields[1], str):
        raise ValueError('invalid name inventory path')
    return fields[1]


def _physical(signature):
    return lexical_path(_stored_path(signature))


def _listing_pages(index, scan, check_cancelled, size):
    """Reopen a missing listing in short reads. The store checks every page before writing it."""
    try:
        with closing(open_db_readonly(index, allow_wal=True, metadata_only=True, require_current_schema=True)) as conn:
            for rows in inventory_path_pages(conn, scan, size):
                check_cancelled()
                yield tuple((path, _physical(signature).as_posix()) for path, signature in rows)
    except InterruptedError:
        raise
    except (OSError, ValueError, IndexError, *DB_ERRORS) as exc:
        raise ListingChanged('could not reread the captured listing') from exc


class _MoveDestinations:
    """Test physical paths in the same scan without copying every ordinary path."""

    # Only a Git move needs membership. Keep a small shortcut for destinations
    # seen through aliases, then use the snapshot even for those exceptional hits.
    _ALIAS_LIMIT = 4096

    def __init__(self, conn, scan, root, check_cancelled):
        self.conn, self.scan, self.root = conn, scan, root
        self.check_cancelled = check_cancelled
        self.aliases = set()

    def observe(self, logical, actual):
        if logical != actual and self.aliases is not None:
            self.aliases.add(actual)
            if len(self.aliases) > self._ALIAS_LIMIT:
                self.aliases = None

    def __contains__(self, path):
        if self.aliases is not None and path in self.aliases:
            return True
        signature = inventory_signature(self.conn, self.scan, path)
        if signature is not None and _physical(signature).relative_to(self.root).as_posix() == path:
            return True
        # An unusually dense alias listing can still prove a destination that
        # has no row under its own spelling. Never accept a logical hit alone.
        if self.aliases is None:
            for item in inventory_files(self.conn, self.scan):
                self.check_cancelled()
                if _physical(item.signature).relative_to(self.root).as_posix() == path:
                    return True
        return False


def _simple_relative(value):
    if ':' in value or '\\' in value:
        return False
    if '\x00' in value:
        return False
    return all(part not in ('', '.', '..') for part in value.split('/'))


class _Inventory:
    """Accumulate one project's witnesses while streaming its listing in order."""

    def __init__(self, root, matcher, destinations):
        self.root = lexical_path(root)
        self.resolved = lexical_path(self.root.resolve())
        self.matcher = matcher
        self.destinations = destinations(self.resolved)
        self.matched = {}
        self.files = {}
        self._prefix = str(self.resolved) + os.sep
        self._logical = self.root.as_posix().removesuffix('/') + '/'
        self._physical = self.resolved.as_posix() + '/'

    def _paths(self, relative, stored):
        # Only an exact canonical spelling under the resolved root proves containment without a Path.
        exact = stored == self._prefix + relative.replace('/', os.sep)
        if exact and _simple_relative(relative):
            if os.path.abspath(stored) == stored:
                return relative, self._physical + relative, self._logical + relative
        physical = lexical_path(stored)
        return physical.relative_to(self.resolved).as_posix(), physical.as_posix(), (self.root / relative).as_posix()

    def pairs(self, items, check_cancelled):
        for item in items:
            check_cancelled()
            actual, physical, path = self._paths(item.path, _stored_path(item.signature))
            if self.destinations is not None:
                self.destinations.observe(item.path, actual)
            path_matches = self.matcher.matching_references(path)
            for reference in path_matches:
                self.files.setdefault(reference, set()).add(physical)
            # Every other encoding still needs token validation, even for non-code files.
            matches = (path_matches if item.tokens == EMPTY_TOKENS else
                       self.matcher.matching_references(path, decode_tokens(item.tokens)))
            self._witnesses(matches, path_matches, actual)
            yield item.path, physical

    def _witnesses(self, matches, path_matches, actual):
        for reference in matches:
            witness = actual if reference in path_matches else None
            if reference not in self.matched:
                self.matched[reference] = witness
            elif self.matched[reference] != witness:
                self.matched[reference] = None

    def sighting(self, reference, moves, absent):
        path = self.matched[reference]
        return replace(
            absent, present=True, witness_path=path,
            git_witness=moves.witness(self.resolved, path) if path is not None else None,
            file_paths=tuple(sorted(self.files.get(reference, ()))))


class _Reconciliation:
    """Keep one observation per spelling and project, with moves specific to each assertion."""

    def __init__(self, capture, registry, boot_id, cancelled):
        entries = {} if registry is None else {entry.workspace_id: entry for entry in registry.workspaces}
        self.enabled = sorted((key, entry) for key, entry in entries.items() if not entry.disabled)
        roots = root_parts(entry.root_path for _, entry in self.enabled)
        self.set_aside = frozenset(target_key(t) for t in capture.targets if outside_every_root(t.reference, roots))
        self.tracked = tuple(t for t in capture.targets if target_key(t) not in self.set_aside)
        self.matcher = NameMatcher(frozenset(t.reference for t in self.tracked))
        self.capture = capture
        self.boot_id = boot_id
        self.cancelled = cancelled
        self.findings, self.moved = {}, {}
        self.validated, self.projects = [], []

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError('name history observation cancelled')

    def _unscanned(self, scan, entry, same_registry):
        if not same_registry:
            return UncheckedReason.REGISTRY_CHANGED
        if entry.availability != 'available':
            return UncheckedReason.WORKSPACE_UNAVAILABLE
        if scan is None:
            return UncheckedReason.NOT_SCANNED
        if not scan.complete:
            return UncheckedReason.SCAN_INCOMPLETE
        if scan.boot_id != self.boot_id:
            return UncheckedReason.SCAN_FROM_EARLIER_START
        floor = self.capture.floors.get(entry.workspace_id)
        if floor is not None and scan.started_at < floor:
            return UncheckedReason.CLOCK_SET_BACK
        return None

    def _inventory(self, entry, scan, authority):
        from daecore.workspace.filesystem import root_identity

        def destinations(root):
            if self.capture.witnesses:
                return _MoveDestinations(self.connection, scan, root, self.check_cancelled)
            return None

        try:
            if resolve_workspace_policy(authority, entry.workspace_id).policy_hash != scan.policy_hash:
                return UncheckedReason.POLICY_CHANGED, None, None
            if root_identity(Path(entry.root_path)) != scan.root_identity:
                return UncheckedReason.ROOT_CHANGED, None, None
            if read_scan(self.connection, entry.workspace_id) != scan:
                return UncheckedReason.SCAN_REPLACED, None, None
            inventory = _Inventory(entry.root_path, self.matcher, destinations)
            items = inventory_files(self.connection, scan) if self.tracked else ()
            pairs = inventory.pairs(items, self.check_cancelled)
            listing = AliasListing.capture(pairs, partial(_listing_pages, self.index, scan, self.check_cancelled))
            return None, inventory, listing
        except InterruptedError:
            raise
        except (OSError, ValueError, IndexError, *DB_ERRORS):
            return UncheckedReason.INVENTORY_UNREADABLE, None, None

    def _observe(self, entry, scan, inventory, listing):
        workspace = entry.workspace_id
        self.validated.append((entry, scan))
        finished = scan.finished_at or scan.started_at
        self.projects.append(RoundProject(workspace, scan.scan_id, scan.boot_id, scan.started_at, finished,
                                          scan.coverage_hash, listing=listing, root=inventory.root.as_posix()))
        absent = NameObservation(workspace, scan.scan_id, scan.boot_id, scan.started_at, finished,
                                 scan.coverage_hash, False, coverage=scan.coverage)
        present = {}
        for target in self.tracked:
            reference = target.reference
            if reference in inventory.matched:
                if reference not in present:
                    present[reference] = inventory.sighting(reference, self.moves, absent)
                continue
            self._find_move(target, workspace, inventory, absent)
        self.findings[workspace] = present, absent

    def _find_move(self, target, workspace, inventory, absent):
        key = (*target_key(target), workspace)
        witness = self.capture.witnesses.get(key)
        if witness is not None:
            destination = self.moves.moved_to(inventory.resolved, witness, eligible_paths=inventory.destinations)
            if destination is not None:
                self.moved[key] = replace(absent, moved_to=destination)

    def collect(self, index, scans, same_registry, authority, unchecked):
        self.index = index
        if not self.enabled:
            return
        with ExitStack() as stack:
            self.connection = stack.enter_context(closing(open_db_readonly(
                index, allow_wal=True, metadata_only=True, require_current_schema=True)))
            git = stack.enter_context(closing(GitState(deadline=time.monotonic() + 30, cancelled=self.cancelled)))
            self.moves = NameMoves(git)
            self.connection.execute('BEGIN')
            for workspace, entry in self.enabled:
                self.check_cancelled()
                scan = scans.get(workspace)
                reason = self._unscanned(scan, entry, same_registry)
                if reason is None:
                    reason, inventory, listing = self._inventory(entry, scan, authority)
                if reason is None:
                    self._observe(entry, scan, inventory, listing)
                    continue
                detail = scan.error if reason is UncheckedReason.SCAN_INCOMPLETE else None
                self.projects.append(RoundProject(workspace, unchecked=reason, detail=detail))
                if unchecked is not None:
                    unchecked.append((workspace, reason, detail))
            self.connection.rollback()

    def empty_report(self, valid):
        return RoundReport(valid, {p.workspace_id: {'eligible': 0} for p in self.projects if p.unchecked is None})

    def observations(self, target):
        key = target_key(target)
        return {workspace: self.moved.get((*key, workspace)) or present.get(target.reference, absent)
                for workspace, (present, absent) in self.findings.items()}

    def current(self, authority):
        from daecore.workspace.filesystem import root_identity

        return all(resolve_workspace_policy(authority, entry.workspace_id).policy_hash == scan.policy_hash
                   and root_identity(Path(entry.root_path)) == scan.root_identity for entry, scan in self.validated)


def reconcile_name_history(store, config, scans, *, registry, boot_id: str, cancelled=None, capture=None,
                           unchecked: list | None = None, clock=time.time) -> RoundReport:
    """Match outside the writer lock and recheck authority before publishing."""
    from daecore.workspace.registry import load_registry

    started = clock()
    if capture is None:
        capture = store.capture_name_targets(cancelled=cancelled) if store is not None else NameCapture(None, 0, {}, ())
    checks = _Reconciliation(capture, registry, boot_id, cancelled)
    by_workspace = {scan.workspace_id: scan for scan in scans}
    same_registry = load_registry() == registry
    authority = load_authority('ordinary')
    opened_path = resolve_index_path(config.index_path)
    checks.collect(opened_path, by_workspace, same_registry, authority, unchecked)
    checks.check_cancelled()

    def still_valid():
        current = load_authority('ordinary')
        try:
            if load_registry() != registry or resolve_index_path(config.index_path) != opened_path:
                return False
            return checks.current(current)
        except (OSError, ValueError):
            return False

    if store is None:
        return checks.empty_report(still_valid())
    authorities = {'index': str(opened_path),
                   'projects': {entry.workspace_id: [scan.policy_hash, scan.root_identity]
                                for entry, scan in checks.validated}}
    return store.publish_name_round(capture, tuple(checks.projects), checks.observations, started_at=started,
                                    authorities=authorities, set_aside=checks.set_aside, still_valid=still_valid,
                                    cancelled=cancelled, clock=clock)


def observation_epoch(pid: int, start_token: str | None) -> str | None:
    """Encode the caller's verified process identity; this performs no probe."""
    return (f'{pid}:{start_token}' if type(pid) is int and pid > 0 and isinstance(start_token, str)
            and start_token and start_token == start_token.strip() else None)


def current_observation_epoch() -> str | None:
    from daecore.relay_support.processes import process_start_token

    pid = os.getpid()
    return observation_epoch(pid, process_start_token(pid))


# Readers' acknowledgments that a memory stays valid although written names
# disappeared: machine-local name history, like the observations they answer.


class NameReviewError(ValueError):
    """An acknowledgment request cannot apply as asked; ``code`` is stable and
    ``names`` lists the references it could not apply to."""

    def __init__(self, code: str, message: str, *, names=()) -> None:
        super().__init__(message)
        self.code = code
        self.names = list(names)


def _coverage_unknown() -> NameReviewError:
    return NameReviewError('code_references_unavailable', 'no code reference check has finished yet, so no '
                           'disappearance can be acknowledged now; retry after the next check')


def _review_state(store, config, record_id, requested, withdraw):
    from daecore.memory.name_state import assertion_basis, current_targets
    from daecore.memory.support_reads import upkeep_snapshot

    with upkeep_snapshot(store, None, config=config) as (reader, _index):
        view = current_name_support(reader)
        record = reader.get_record(record_id)
        if view is None or not view.complete:
            raise _coverage_unknown()
        if record is None:
            raise _coverage_unknown()
        flagged = {name.name for name in view.missing(record)}
        acknowledged = {name.name for name, _ in view.acknowledged.get(record.id, ())}
        _require_reviewable(requested, flagged | acknowledged)
        basis = assertion_basis(record, view.events[record.id], view.undone[record.id])
        keys = {target.reference.value: target.key for target in current_targets(record, basis)}
        remaining = flagged - requested.keys()
        if withdraw:
            removed = frozenset(keys[name] for name in requested if name in acknowledged)
            remaining = {name.name for name in view.assess(record, without_reviews=removed).gone}
        return basis, keys, acknowledged, remaining


def _require_reviewable(requested, known):
    unknown = [name for name in requested if name not in known]
    if unknown:
        raise NameReviewError('code_references_not_flagged', 'these references are neither flagged nor '
                              'acknowledged on this memory now', names=unknown)


def change_name_reviews(
    store,
    record_id: str,
    *,
    memory_revision: str,
    references: dict[str, str],
    reason: str | None,
    withdraw: bool,
    author: MemoryAuthor,
    config,
    now: datetime,
) -> dict:
    """Change only reviews whose disappearance still matches the one the caller saw."""
    from daecore.memory.canonical.errors import NameReviewChanged
    from daecore.memory.name_state import NameReview

    requested = dict(references)
    basis, keys, acknowledged, still_flagged = _review_state(store, config, record_id, requested, withdraw)
    if withdraw:
        entries, withdrawn = {}, [keys[name] for name in requested if name in acknowledged]
    else:
        reviewed_at = now.timestamp()
        entries = {keys[name]: NameReview(disappearance, reason, reviewed_at, author.client, author.model)
                   for name, disappearance in requested.items()}
        withdrawn = []
    try:
        store.database.change_name_reviews(
            record_id, memory_revision=memory_revision, assertion_id=basis.identity,
            seen={keys[name]: disappearance for name, disappearance in requested.items()},
            entries=entries, withdraw=withdrawn)
    except NameReviewChanged as exc:
        names = {keys[name]: name for name in requested}
        raise NameReviewError('code_references_changed', 'these references returned or disappeared again since '
                              'they were read, so nothing changed', names=sorted(names[key] for key in exc.name_keys)) from exc
    return {'names': list(requested), 'still_flagged': sorted(still_flagged)}


__all__ = ['reconcile_name_history', 'observation_epoch', 'current_observation_epoch',
           'NameReviewError', 'change_name_reviews']
