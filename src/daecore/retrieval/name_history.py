"""Compose captured memory assertions with completed workspace inventories."""
from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

from daecore.config import load_authority, resolve_workspace_policy
from daecore.file_read import lexical_path
from daecore.memory.name_state import FinishedNameScan, NameObservation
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


def reconcile_name_history(store, config, scans, *, registry, boot_id: str, cancelled=None, capture=None):
    """No filesystem walk or store writer lock spans the matching work.

    The registry captured before scanning still owns the source paths. Any
    changed registry, policy, root or scan makes that coverage unknown before
    observations can influence memory support.
    """
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry

    capture = capture or store.capture_name_targets(cancelled=cancelled)
    references = frozenset(target.reference for target in capture.targets)
    matcher = NameMatcher(references)
    observations = {target: [] for target in capture.targets}
    now = time.time()
    unknown_id = 'unavailable-' + uuid.uuid4().hex
    old_workspaces = {workspace for history in capture.histories.values() for workspace in history}
    by_workspace = {scan.workspace_id: scan for scan in scans}
    entries = {} if registry is None else {entry.workspace_id: entry for entry in registry.workspaces}
    current_registry = load_registry()
    same_registry = current_registry == registry
    authority = load_authority('ordinary')

    def check_cancelled():
        if cancelled is not None and cancelled():
            raise InterruptedError('name history observation cancelled')

    opened_path = resolve_index_path(config.index_path)
    validated = []
    with (closing(open_db_readonly(opened_path, allow_wal=True, metadata_only=True,
                                   require_current_schema=True)) as connection,
          closing(GitState(deadline=time.monotonic() + 30, cancelled=cancelled)) as git):
        moves = NameMoves(git)
        connection.execute('BEGIN')
        for workspace_id in sorted(old_workspaces | set(entries) | set(by_workspace)):
            check_cancelled()
            scan, entry = by_workspace.get(workspace_id), entries.get(workspace_id)
            eligible = (same_registry and scan is not None and scan.complete and scan.boot_id == boot_id and entry is not None
                        and not entry.disabled and entry.availability == 'available')
            matched, eligible_paths, file_matches = {}, set(), {}
            if eligible:
                try:
                    eligible = (resolve_workspace_policy(authority, workspace_id).policy_hash == scan.policy_hash
                                and root_identity(Path(entry.root_path)) == scan.root_identity
                                and read_scan(connection, workspace_id) == scan)
                    if eligible:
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
                except (OSError, ValueError, IndexError, *DB_ERRORS):
                    eligible = False
            if eligible:
                validated.append((entry, scan))
            for target in capture.targets:
                reference = target.reference
                witness, moved_to = None, None
                if eligible:
                    path = matched.get(reference)
                    if path is not None:
                        witness = moves.witness(resolved_root, path)
                    elif reference not in matched:
                        previous = capture.histories.get((target.record_id, target.assertion_id, target.key), {}).get(workspace_id)
                        if previous is not None:
                            moved_to = moves.moved_to(resolved_root, previous.git_witness, eligible_paths=eligible_paths)
                observations[target].append(NameObservation(
                    workspace_id, scan.scan_id if scan is not None else unknown_id, scan.boot_id if scan is not None else boot_id,
                    scan.started_at if scan is not None else now,
                    (scan.finished_at or scan.started_at) if scan is not None else now,
                    scan.coverage_hash if eligible else None,
                    reference in matched if eligible else None,
                    witness_path=matched.get(reference) if eligible else None,
                    git_witness=witness, moved_to=moved_to, coverage=scan.coverage if eligible else None,
                    file_paths=tuple(sorted(file_matches.get(reference, ()))) if eligible else (),
                ))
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
        return store.invalidate_name_observations(capture, cancelled=cancelled)
    completed = tuple(FinishedNameScan(scan.workspace_id, scan.scan_id, scan.finished_at)
                      for _entry, scan in validated)
    return store.commit_name_observations(capture, observations, cancelled=cancelled, completed=completed)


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
def read_names_upkeep(store, index_path, *, config, boot_id, flagged: list | None = None) -> NamesHealth:
    """Count current, visible flagged memories with the ordinary read predicate.

    ``flagged`` receives ``(record_id, names)`` for each one counted.
    """
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import record_is_consented
    from daecore.memory.support_reads import upkeep_snapshot

    consent = consent_state()
    with upkeep_snapshot(store, index_path, config=config, withdrawals_only=True) as (reader, index):
        view = read_name_support(reader, index, boot_id=boot_id)
        count, unknown = None, None
        if view is not None and (view.scans or not view.entries):
            count, unknown = 0, 0
            for batch in reader.iter_record_batches(batch_size=128):
                check_read_budget()
                found, unresolved = view.counts((record for record in batch if record.is_current
                    and not record.pending_winner_for and record_is_consented(record, consent)), flagged=flagged)
                count += found
                unknown += unresolved
    check_read_budget()
    if consent_state() != consent:
        raise RuntimeError('memory source access changed during the names count; retry')
    return {'flagged_memories': count, 'unknown_memories': unknown}


# Readers' acknowledgments that a memory stays valid although written names
# disappeared: machine-local name history, like the observations they answer.
REASON_LIMIT = 512


class NameReviewError(ValueError):
    """An acknowledgment request cannot apply as asked; ``code`` is stable and
    ``names`` lists the names it could not apply to."""

    def __init__(self, code: str, message: str, *, names=()) -> None:
        super().__init__(message)
        self.code = code
        self.names = list(names)


def _coverage_unknown() -> NameReviewError:
    return NameReviewError('names_unavailable', 'current name coverage is unknown, so no disappearance '
                           'can be acknowledged now; retry after the next complete scan')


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
        if view is None or not view.scans or record is None:
            raise _coverage_unknown()
        flagged = {name.name: name for name in view.missing(record)}
        acknowledged = {name.name: name for name, _review in view.acknowledged.get(record.id, ())}
        unknown = [name for name in requested if name not in flagged and name not in acknowledged]
        if unknown:
            raise NameReviewError('names_not_missing', 'these names are neither flagged nor acknowledged on this '
                                  'memory now', names=unknown)
        # A flagged or acknowledged name means the memory was assessed, so its events are loaded.
        events = view.events[record.id]
        basis = assertion_basis(record, events)
        keys = {target.reference.value: target.key for target in current_targets(record, events)}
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
    still_flagged = set(flagged) | set(requested) if withdraw else set(flagged) - set(requested)
    return {'names': requested, 'still_flagged': sorted(still_flagged)}


__all__ = ['reconcile_name_history', 'observation_epoch', 'current_observation_epoch',
           'read_name_support', 'current_name_support', 'read_names_upkeep',
           'NameReviewError', 'REASON_LIMIT', 'change_name_reviews']
