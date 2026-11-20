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
    NameCapture,
    NameObservation,
    RoundProject,
    RoundReport,
    UncheckedReason,
    outside_every_root,
    root_parts,
    target_key,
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
                           unchecked: list | None = None, clock=time.time) -> RoundReport:
    """Match one round's scans against the names memories hold, then publish the round.

    No filesystem walk or store writer lock spans the matching work. The
    registry captured before scanning still owns the source paths. A project
    whose scan, registry entry, policy or root this round cannot vouch for, or
    whose scan began before the latest check its rows record, is not checked:
    its rows carry their earlier result. ``unchecked`` receives ``(workspace_id,
    reason, detail)`` for each, for the caller to record. The round publishes
    only if the registry, policies, roots and index it used still stand at its
    last step. Without a store, no memory names anything: each project is
    checked with no names and nothing is written.
    """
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
    references = frozenset(target.reference for target in tracked)
    matcher = NameMatcher(references)
    observations = {target: {} for target in tracked}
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
            matched, eligible_paths, file_matches, aliases = {}, set(), {}, []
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
                            aliases.append((item.path, physical.as_posix()))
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
                detail = scan.error if reason is UncheckedReason.SCAN_INCOMPLETE else None
                projects.append(RoundProject(workspace_id, unchecked=reason, detail=detail))
                if unchecked is not None:
                    unchecked.append((workspace_id, reason, detail))
                continue
            validated.append((entry, scan))
            finished = scan.finished_at or scan.started_at
            projects.append(RoundProject(workspace_id, scan.scan_id, scan.boot_id, scan.started_at, finished,
                                         scan.coverage_hash, alias_paths=tuple(sorted(aliases)),
                                         root=root.as_posix()))
            for target in tracked:
                reference = target.reference
                witness, moved_to = None, None
                path = matched.get(reference)
                if path is not None:
                    witness = moves.witness(resolved_root, path)
                elif reference not in matched:
                    previous = capture.rows.get(target_key(target), {}).get(workspace_id)
                    if previous is not None:
                        moved_to = moves.moved_to(resolved_root, previous.history.git_witness,
                                                  eligible_paths=eligible_paths)
                observations[target][workspace_id] = NameObservation(
                    workspace_id, scan.scan_id, scan.boot_id, scan.started_at, finished,
                    scan.coverage_hash, reference in matched, witness_path=matched.get(reference),
                    git_witness=witness, moved_to=moved_to, coverage=scan.coverage,
                    file_paths=tuple(sorted(file_matches.get(reference, ()))),
                )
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


def current_name_support(reader):
    """The published code name results a read sees, within its store snapshot; None when the project registry
    cannot be read. No workspace path is probed on this path."""
    from daecore.memory.name_support import NameSupportRead
    from daecore.workspace.registry import load_registry_cached

    try:
        registry = load_registry_cached()
    except (OSError, ValueError):
        return None
    return NameSupportRead(reader, registry=registry)


@read_budget()
def read_names_upkeep(store, *, config, recent: list | None = None) -> NamesHealth:
    """Count current, visible memories' names by state with the ordinary read predicate.

    ``recent`` receives ``(record_id, name, since)`` for each recently missing name.
    Every count is None when the project registry cannot be read. Only owned
    memories are tracked, and a reader may always see them, so no import consent
    bounds the count.
    """
    from daecore.memory.support_reads import upkeep_snapshot

    with upkeep_snapshot(store, None, config=config, withdrawals_only=True) as (reader, _index):
        totals = count_names(reader, current_name_support(reader), recent=recent)
    check_read_budget()
    return totals


def count_names(reader, view, *, recent: list | None = None) -> NamesHealth:
    """``read_names_upkeep``'s counts, within a snapshot ``view`` already reads, with when the check they
    come from was published: every count None when the results could not be read."""
    totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive', 'not_tracked',
                            'out_of_view'))
    if view is None:
        return {**totals, 'published_at': None}
    totals = dict.fromkeys(totals, 0)
    for batch in reader.iter_record_batches(batch_size=128):
        check_read_budget()
        page = view.counts((record for record in batch if record.is_current and not record.pending_winner_for),
                           recent=recent)
        totals = {key: totals[key] + page[key] for key in totals}
    return {**totals, 'published_at': view.round.published_at()}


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
           'current_name_support', 'read_names_upkeep', 'count_names', 'NameReviewError', 'change_name_reviews']
