"""Compose captured memory assertions with completed workspace inventories."""
from __future__ import annotations

import json
import os
import time
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path

from daecore.config import load_authority, resolve_workspace_policy
from daecore.file_read import lexical_path
from daecore.memory.name_state import (
    FinishedNameScan,
    NameCapture,
    NameObservation,
    UncheckedReason,
    outside_every_root,
    root_parts,
)
from daecore.memory.name_support import NamesHealth
from daecore.memory.records.authorship import MemoryAuthor
from daecore.name_presence import NameMatcher
from daecore.request_deadline import check_read_budget, read_budget
from daecore.retrieval.corpus_date import GitState
from daecore.retrieval.name_moves import NameMoves
from daecore.storage.database import DB_ERRORS
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.name_inventory import decode_tokens, inventory_files, read_scan
from daecore.storage.index.pointer import resolve_index_path


def reconcile_name_history(store, config, scans, *, registry, boot_id: str, cancelled=None, capture=None,
                           unchecked: list | None = None, tally=None):
    """No filesystem walk or store writer lock spans the matching work.

    The registry captured before scanning still owns the source paths. A
    workspace whose scan, registry entry, policy or root this round cannot
    vouch for is not checked at all: nothing is written for it, so its rows keep
    the scan that last concluded about them and its absence intervals resume later.
    ``unchecked`` receives ``(workspace_id, reason, detail)`` for each
    registered, enabled workspace left out, for the caller to record, and
    ``tally`` (a ``RoundTally``) the names observed in each checked workspace
    and what the round did with each of them. Without a store, no memory
    names anything: each workspace is checked with no names and nothing is
    written.
    """
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry

    if capture is None:
        capture = (store.capture_name_targets(cancelled=cancelled) if store is not None
                   else NameCapture((), {}, 0, 0, frozenset(), frozenset()))
    entries = {} if registry is None else {entry.workspace_id: entry for entry in registry.workspaces}
    enabled = sorted((workspace_id, entry) for workspace_id, entry in entries.items() if not entry.disabled)
    # A path no enabled project's root holds is set aside: no observation, so no new row, and its history stays.
    roots = root_parts(entry.root_path for _workspace_id, entry in enabled)
    tracked = tuple(target for target in capture.targets if not outside_every_root(target.reference, roots))
    references = frozenset(target.reference for target in tracked)
    matcher = NameMatcher(references)
    observations = {target: [] for target in capture.targets}
    by_workspace = {scan.workspace_id: scan for scan in scans}
    same_registry = load_registry() == registry
    authority = load_authority('ordinary')

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise InterruptedError('name history observation cancelled')

    def unscanned(scan, entry) -> str | None:
        """Why this workspace has no scan this round can use, before its inventory is opened."""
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
        return None

    opened_path = resolve_index_path(config.index_path)
    validated = []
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
            matched, eligible_paths, file_matches = {}, set(), {}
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
                        for item in inventory_files(connection, scan) if references else ():
                            check_cancelled()
                            physical = lexical_path(json.loads(item.signature)[1])
                            # Inventory producer already checked containment;
                            # malformed cached identity cannot supply a witness.
                            actual = physical.relative_to(resolved_root).as_posix()
                            eligible_paths.add(actual)
                            path = (root / item.path).as_posix()
                            path_matches = matcher.matching_references(path)
                            for reference in path_matches:
                                file_matches.setdefault(reference, set()).add(physical.as_posix())
                            all_matches = matcher.matching_references(path, decode_tokens(item.tokens))
                            for reference in all_matches:
                                # None means present as code, or several distinct
                                # physical path witnesses: neither can name one move.
                                witness = actual if reference in path_matches else None
                                if reference not in matched:
                                    matched[reference] = witness
                                elif matched[reference] != witness:
                                    matched[reference] = None
                except InterruptedError:
                    raise
                except (OSError, ValueError, IndexError, *DB_ERRORS):
                    reason = UncheckedReason.INVENTORY_UNREADABLE
            if reason is not None:
                if unchecked is not None:
                    unchecked.append((workspace_id, reason, scan.error if reason is UncheckedReason.SCAN_INCOMPLETE else None))
                continue
            validated.append((entry, scan))
            if tally is not None:
                tally.observed(workspace_id, len(tracked))
            for target in tracked:
                reference = target.reference
                witness, moved_to = None, None
                path = matched.get(reference)
                if path is not None:
                    witness = moves.witness(resolved_root, path)
                elif reference not in matched:
                    previous = capture.histories.get((target.record_id, target.assertion_id, target.key), {}).get(workspace_id)
                    if previous is not None:
                        moved_to = moves.moved_to(resolved_root, previous.git_witness, eligible_paths=eligible_paths)
                observations[target].append(NameObservation(
                    workspace_id, scan.scan_id, scan.boot_id, scan.started_at, scan.finished_at or scan.started_at,
                    scan.coverage_hash, reference in matched, witness_path=matched.get(reference),
                    git_witness=witness, moved_to=moved_to, coverage=scan.coverage,
                    file_paths=tuple(sorted(file_matches.get(reference, ()))),
                ))
        if enabled:
            connection.rollback()
    check_cancelled()
    current = load_authority('ordinary')
    try:
        valid = (load_registry() == registry and resolve_index_path(config.index_path) == opened_path
                 and all(resolve_workspace_policy(current, entry.workspace_id).policy_hash == scan.policy_hash
                         and root_identity(Path(entry.root_path)) == scan.root_identity for entry, scan in validated))
    except (OSError, ValueError):
        valid = False
    if not valid:
        # The registry, policy, index or a root changed while this round matched: it concluded nothing.
        return None
    if store is None:
        return 0
    completed = tuple(FinishedNameScan(scan.workspace_id, scan.scan_id, scan.finished_at)
                      for _entry, scan in validated)
    return store.commit_name_observations(capture, observations, cancelled=cancelled, completed=completed,
                                          tally=tally)


def observation_epoch(pid: int, start_token: str | None) -> str | None:
    """Encode the caller's verified process identity; this performs no probe."""
    return (f'{pid}:{start_token}' if type(pid) is int and pid > 0 and isinstance(start_token, str)
            and start_token and start_token == start_token.strip() else None)


def current_observation_epoch() -> str | None:
    from daecore.relay_support.processes import process_start_token

    pid = os.getpid()
    return observation_epoch(pid, process_start_token(pid))


def read_name_support(reader, index, *, boot_id):
    """Bind an optional index read to current registered discovery policy.

    The caller owns the process-identity proof. Central policy/registry reads
    are local control reads; no workspace path is probed on this path.
    """
    if index is None or boot_id is None:
        return None
    from daecore.memory.name_support import NameSupportRead
    from daecore.workspace.registry import load_registry_cached

    try:
        registry = load_registry_cached()
        authority = load_authority('ordinary')
        policies = {entry.workspace_id: resolve_workspace_policy(authority, entry.workspace_id).policy_hash
                    for entry in registry.workspaces if not entry.disabled}
    except (OSError, ValueError):
        # An incomplete configuration observation is unknown coverage.
        return None
    return NameSupportRead(reader, index, registry=registry, policy_hashes=policies, boot_id=boot_id)


def current_name_support(reader, index):
    """A serving reader requires observations from this process incarnation."""
    if index is None:
        return None
    return read_name_support(reader, index, boot_id=current_observation_epoch())


@read_budget()
def read_names_upkeep(store, index_path, *, config, boot_id, recent: list | None = None) -> NamesHealth:
    """Count current, visible memories' names by state with the ordinary read predicate.

    ``recent`` receives ``(record_id, name, since)`` for each recently missing name.
    Every count is None when the configuration or index cannot be read. Only owned
    memories are tracked, and a reader may always see them, so no import consent
    bounds the count.
    """
    from daecore.memory.support_reads import upkeep_snapshot

    with upkeep_snapshot(store, index_path, config=config, withdrawals_only=True) as (reader, index):
        totals = count_names(reader, read_name_support(reader, index, boot_id=boot_id), recent=recent)
    check_read_budget()
    return totals


def count_names(reader, view, *, recent: list | None = None) -> NamesHealth:
    """``read_names_upkeep``'s counts, within a snapshot ``view`` already reads: every count None when the
    observations could not be read."""
    totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive', 'not_tracked'))
    if view is None or not view.readable:
        return totals
    totals = dict.fromkeys(totals, 0)
    for batch in reader.iter_record_batches(batch_size=128):
        check_read_budget()
        page = view.counts((record for record in batch if record.is_current and not record.pending_winner_for),
                           recent=recent)
        totals = {key: totals[key] + page[key] for key in totals}
    return totals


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
    return NameReviewError('code_references_unavailable', 'current code reference coverage is unknown, so no '
                           'disappearance can be acknowledged now; retry after the next complete scan')


def change_name_reviews(
    store,
    index_path,
    record_id: str,
    *,
    memory_revision: str,
    names,
    reason: str | None,
    withdraw: bool,
    author: MemoryAuthor,
    config,
    boot_id: str | None,
    now: datetime,
) -> dict:
    """Acknowledge flagged names, or withdraw their acknowledgments, on one reviewed memory.

    Each sets the requested state, so a name may already hold it and a repeat
    changes nothing more. A name the memory neither flags nor acknowledges
    now is refused, as every name is on a memory that is no longer current.
    """
    from daecore.memory.name_state import NameReview, assertion_basis, current_targets
    from daecore.memory.name_support import latest_sighting
    from daecore.memory.support_reads import upkeep_snapshot

    requested = list(dict.fromkeys(names))
    if index_path is None:
        raise _coverage_unknown()
    with upkeep_snapshot(store, index_path, config=config) as (reader, index):
        view = read_name_support(reader, index, boot_id=boot_id)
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
        entries = {keys[name]: NameReview(latest_sighting(flagged.get(name) or acknowledged[name]),
                                          reason, reviewed_at, author.client, author.model)
                   for name in requested}
        withdrawn = []
    store.database.change_name_reviews(record_id, memory_revision=memory_revision, assertion_id=basis.identity,
                                      entries=entries, withdraw=withdrawn)
    return {'names': requested, 'still_flagged': sorted(still_flagged)}


__all__ = ['reconcile_name_history', 'observation_epoch', 'current_observation_epoch',
           'read_name_support', 'current_name_support', 'read_names_upkeep', 'count_names',
           'NameReviewError', 'change_name_reviews']
