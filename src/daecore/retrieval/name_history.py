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
    if not isinstance(fields, list) or len(fields) < 2 or not isinstance(fields[1], str):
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


def _match_inventory(items, root, resolved_root, matcher, matched, file_matches, destinations, check_cancelled):
    """Match one ordered inventory as its logical and physical pairs feed the listing digest."""
    prefix = str(resolved_root) + os.sep
    logical_prefix = root.as_posix().removesuffix('/') + '/'
    physical_prefix = resolved_root.as_posix() + '/'
    for item in items:
        check_cancelled()
        stored = _stored_path(item.signature)
        relative = item.path
        # Only identical, normalized spellings can bypass path resolution and the containment check.
        if (relative and ':' not in relative and '\\' not in relative and '\x00' not in relative
                and all(part not in ('', '.', '..') for part in relative.split('/'))
                and stored == prefix + relative.replace('/', os.sep)
                and os.path.abspath(stored) == stored):
            actual = relative
            physical_path = physical_prefix + relative
            path = logical_prefix + relative
        else:
            physical = lexical_path(stored)
            physical_path = physical.as_posix()
            actual = physical.relative_to(resolved_root).as_posix()
            path = (root / relative).as_posix()
        if destinations is not None:
            destinations.observe(item.path, actual)
        path_matches = matcher.matching_references(path)
        for reference in path_matches:
            file_matches.setdefault(reference, set()).add(physical_path)
        # Only the encoder's exact empty payload proves there are no extra code hits.
        # Other encodings still go through validation, even for non-code files.
        all_matches = (path_matches if item.tokens == EMPTY_TOKENS else
                       matcher.matching_references(path, decode_tokens(item.tokens)))
        for reference in all_matches:
            # Only one distinct physical path, never a code-only hit, can name a move.
            witness = actual if reference in path_matches else None
            if reference not in matched:
                matched[reference] = witness
            elif matched[reference] != witness:
                matched[reference] = None
        yield item.path, physical_path


def reconcile_name_history(store, config, scans, *, registry, boot_id: str, cancelled=None, capture=None,
                           unchecked: list | None = None, clock=time.time) -> RoundReport:
    """Match outside the writer lock and recheck authority before publishing. Unchecked projects keep prior results."""
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry

    started = clock()
    if capture is None:
        capture = (store.capture_name_targets(cancelled=cancelled) if store is not None
                   else NameCapture(None, 0, {}, ()))
    entries = {} if registry is None else {entry.workspace_id: entry for entry in registry.workspaces}
    enabled = sorted((workspace_id, entry) for workspace_id, entry in entries.items() if not entry.disabled)
    # A path no enabled project's root holds is set aside: no project checks it, and its history stays.
    roots = root_parts(entry.root_path for _workspace_id, entry in enabled)
    set_aside = frozenset(target_key(target) for target in capture.targets
                          if outside_every_root(target.reference, roots))
    tracked = tuple(target for target in capture.targets if target_key(target) not in set_aside)
    matcher = NameMatcher(frozenset(target.reference for target in tracked))
    # The same reference can appear in many memories. Keep one observation per match, a shared
    # absence per checked workspace, and only the move hints specific to a memory's earlier sighting.
    findings, moved = {}, {}
    by_workspace = {scan.workspace_id: scan for scan in scans}
    same_registry = load_registry() == registry
    authority = load_authority('ordinary')
    projects, validated = [], []

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise InterruptedError('name history observation cancelled')

    def unscanned(scan, entry) -> str | None:
        """Why this project has no scan this round can use, before its inventory is opened."""
        if not same_registry:
            return UncheckedReason.REGISTRY_CHANGED
        if entry.availability != 'available':
            return UncheckedReason.WORKSPACE_UNAVAILABLE
        if scan is None:
            return UncheckedReason.NOT_SCANNED
        if not scan.complete:
            return UncheckedReason.SCAN_INCOMPLETE
        if scan.boot_id != boot_id:
            return UncheckedReason.SCAN_FROM_EARLIER_START
        floor = capture.floors.get(entry.workspace_id)
        if floor is not None and scan.started_at < floor:
            return UncheckedReason.CLOCK_SET_BACK
        return None

    opened_path = resolve_index_path(config.index_path)
    with ExitStack() as stack:
        if enabled:
            # Only an enabled project needs the index: a fresh installation may have none yet.
            connection = stack.enter_context(closing(open_db_readonly(
                opened_path, allow_wal=True, metadata_only=True, require_current_schema=True)))
            moves = NameMoves(stack.enter_context(closing(GitState(deadline=time.monotonic() + 30,
                                                                   cancelled=cancelled))))
            connection.execute('BEGIN')
        for workspace_id, entry in enabled:
            check_cancelled()
            scan = by_workspace.get(workspace_id)
            matched, file_matches = {}, {}
            reason = unscanned(scan, entry)
            if reason is None:
                try:
                    if resolve_workspace_policy(authority, workspace_id).policy_hash != scan.policy_hash:
                        reason = UncheckedReason.POLICY_CHANGED
                    elif root_identity(Path(entry.root_path)) != scan.root_identity:
                        reason = UncheckedReason.ROOT_CHANGED
                    elif read_scan(connection, workspace_id) != scan:
                        reason = UncheckedReason.SCAN_REPLACED
                    else:
                        root = lexical_path(entry.root_path)
                        resolved_root = lexical_path(root.resolve())
                        eligible_paths = (_MoveDestinations(connection, scan, resolved_root, check_cancelled)
                                          if capture.witnesses else None)
                        pairs = _match_inventory(inventory_files(connection, scan) if tracked else (),
                                                 root, resolved_root, matcher, matched, file_matches,
                                                 eligible_paths, check_cancelled)
                        listing = AliasListing.capture(pairs, partial(_listing_pages, opened_path, scan, check_cancelled))
                except InterruptedError:
                    raise
                except (OSError, ValueError, IndexError, *DB_ERRORS):
                    reason = UncheckedReason.INVENTORY_UNREADABLE
            if reason is not None:
                detail = scan.error if reason is UncheckedReason.SCAN_INCOMPLETE else None
                projects.append(RoundProject(workspace_id, unchecked=reason, detail=detail))
                if unchecked is not None:
                    unchecked.append((workspace_id, reason, detail))
                continue
            validated.append((entry, scan))
            finished = scan.finished_at or scan.started_at
            projects.append(RoundProject(workspace_id, scan.scan_id, scan.boot_id, scan.started_at, finished,
                                         scan.coverage_hash, listing=listing,
                                         root=root.as_posix()))
            absent = NameObservation(workspace_id, scan.scan_id, scan.boot_id, scan.started_at, finished,
                                     scan.coverage_hash, False, coverage=scan.coverage)
            present = {}
            for target in tracked:
                reference = target.reference
                if reference in matched:
                    if reference not in present:
                        path = matched[reference]
                        present[reference] = replace(
                            absent, present=True, witness_path=path,
                            git_witness=moves.witness(resolved_root, path) if path is not None else None,
                            file_paths=tuple(sorted(file_matches.get(reference, ()))))
                    continue
                key = (*target_key(target), workspace_id)
                witness = capture.witnesses.get(key)
                if witness is not None:
                    destination = moves.moved_to(resolved_root, witness, eligible_paths=eligible_paths)
                    if destination is not None:
                        moved[key] = replace(absent, moved_to=destination)
            findings[workspace_id] = (present, absent)
        if enabled:
            connection.rollback()
    check_cancelled()

    def still_valid() -> bool:
        """Whether the registry, policies, roots and index this round used still stand."""
        current = load_authority('ordinary')
        try:
            return (load_registry() == registry and resolve_index_path(config.index_path) == opened_path
                    and all(resolve_workspace_policy(current, entry.workspace_id).policy_hash == scan.policy_hash
                            and root_identity(Path(entry.root_path)) == scan.root_identity
                            for entry, scan in validated))
        except (OSError, ValueError):
            return False

    if store is None:
        return RoundReport(still_valid(), {project.workspace_id: {'eligible': 0} for project in projects
                                           if project.unchecked is None})
    authorities = {'index': str(opened_path),
                   'projects': {entry.workspace_id: [scan.policy_hash, scan.root_identity] for entry, scan in validated}}

    def observations(target):
        key = target_key(target)
        return {workspace: moved.get((*key, workspace)) or present.get(target.reference, absent)
                for workspace, (present, absent) in findings.items()}

    return store.publish_name_round(capture, tuple(projects), observations, started_at=started,
                                    authorities=authorities, set_aside=set_aside, still_valid=still_valid,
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
    """Acknowledge flagged names, or withdraw their acknowledgments, on one reviewed memory.

    ``references`` maps each name, as inspect shows it, to the disappearance the reader saw. Each sets the
    requested state, so a name may already hold it and a repeat changes nothing more. A name the memory neither
    flags nor acknowledges now is refused, as every name is on a memory that is no longer current, and so is the
    whole request when any name's disappearance changed since it was read: it returned, and perhaps went again.
    """
    from daecore.memory.canonical.errors import NameReviewChanged
    from daecore.memory.name_state import NameReview, assertion_basis, current_targets
    from daecore.memory.support_reads import upkeep_snapshot

    requested = dict(references)
    with upkeep_snapshot(store, None, config=config) as (reader, _index):
        view = current_name_support(reader)
        record = reader.get_record(record_id)
        if view is None or not view.complete or record is None:
            raise _coverage_unknown()
        flagged = {name.name: name for name in view.missing(record)}
        acknowledged = {name.name: name for name, _review in view.acknowledged.get(record.id, ())}
        unknown = [name for name in requested if name not in flagged and name not in acknowledged]
        if unknown:
            raise NameReviewError('code_references_not_flagged', 'these references are neither flagged nor '
                                  'acknowledged on this '
                                  'memory now', names=unknown)
        # A flagged or acknowledged name means the memory was assessed, so its events are loaded.
        events = view.events[record.id]
        basis = assertion_basis(record, events, view.undone[record.id])
        keys = {target.reference.value: target.key for target in current_targets(record, basis)}
        if withdraw:
            # A withdrawn acknowledgment returns its name to its state now, which need not be flagged:
            # a name no enabled workspace ever held, for one, is not tracked at all.
            withdrawn_keys = frozenset(keys[name] for name in requested if name in acknowledged)
            still_flagged = {name.name for name in view.assess(record, without_reviews=withdrawn_keys).gone}
        else:
            still_flagged = set(flagged) - set(requested)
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
