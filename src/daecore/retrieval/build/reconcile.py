"""Source reconciliation around the pointer flip: converge onto current bytes.

Publication spans two windows, and this module owns both. Before the flip a
candidate is converged onto the current bytes; after the flip the now-SERVED
generation is converged once more and only then attested complete. A build
parses from a snapshot frozen at admission, so by the time a candidate is ready
the sources may have moved. Publishing the admitted snapshot ships an index
that is knowably behind disk; this module instead brings the candidate to the
CURRENT bytes as far as a bounded number of rounds allows.

The authority is a complete normalized inventory re-hashed from disk. File
events are never consulted to decide what to read: only their counts and
watcher-health evidence are retained. That is why a
missing watcher, a dead observer, or a lost event cannot cause a silent stale
publication -- the comparison is the proof, and it always runs in full.

Publication is claimed only after TWO CONSECUTIVE inventories agree. One
capture proves nothing: a file could change between the capture and the applies
that answer it, which is exactly the race a single pass would publish through.
Round one's pair is (what the build sealed, what is on disk now), so a tree that
never moved settles immediately.

Agreement between captures is still not enough on its own: the bytes a delta
actually parsed can differ from both captures (the file moved under the apply
and moved back). Every injected delta therefore reports what it verifiably did
-- the engine's action and the digest of the bytes it parsed -- and the
baseline advances only over rounds whose every item landed exactly as
captured. An unsettled item costs another round; a delta that cannot reach the
index at all refuses publication outright.

Files edited during a build never stop it (user decision, 2026-10-20): when
changes are still arriving after the last round, publication settles on the
last inventory that verifiably landed and reports the drift for the next sync.
A fail-closed capture error, such as a missing workspace root, aborts BEFORE
the pointer flip without destroying the candidate -- the completed
parse/embed work stays adoptable.

After the flip the asymmetry inverts. The served generation is strictly fresher
than the predecessor it replaced, and rollback heals corruption, never
staleness, so a failure there is reported and never undone: the completion is
withheld, the generation keeps serving, and the next reconcile finishes the
publication. That is why the post-flip loop RETURNS its verdict instead of
raising one -- the caller reports, and nothing here can trigger a rollback.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

from daecore import term
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.inventory import (
    InventoryCaptureError,
    InventoryDiff,
    InventoryItem,
    SourceInventory,
    capture_current_inventory,
    diff_inventories,
)
from daecore.retrieval.build.state import (
    read_earned_publication_state,
    read_publication_inventory_json,
    read_source_revision,
    rebase_source_revision,
    record_publication_phase,
    reseal_stages_from_corpus,
)

PRE_FLIP_COMPLETE = "pre-flip-complete"
PUBLICATION_COMPLETE = "complete"

DEFAULT_MAX_ROUNDS = 3

#: Engine verdicts that prove a present-file delta landed in the reconciled
#: index. ``no_chunks`` is an applied outcome: the file's current bytes parse
#: to nothing indexable, and the engine has already removed any stale rows.
_PRESENT_APPLY_ACTIONS = frozenset({"created", "modified", "no_chunks"})
_APPLY_ACTIONS = _PRESENT_APPLY_ACTIONS | {"deleted"}


@dataclass(frozen=True)
class DeltaApplication:
    """What one injected delta actually did to the index being reconciled.

    ``action`` is the delta engine's verdict for the item. ``content_sha256``
    is the digest of the bytes the engine parsed for a present-file apply —
    ``None`` when nothing was parsed (a deletion) or when the file would not
    hold still around the parse, in which case the item cannot count as
    settled. The digest comes back through this return value so the loop
    itself stays free of I/O.
    """

    action: str
    content_sha256: str | None = None


class DeltaApplicationFailedError(Exception):
    """A delta reported it could not update the index being reconciled.

    The structural verdicts (``no_index``, ``no_match``, or a callback result
    that is not a :class:`DeltaApplication`) mean the apply machinery is aimed
    wrong; retrying the round cannot help, so the pre-flip loop aborts
    fail-closed with this error while the candidate stays resumable.
    """


@dataclass(frozen=True)
class ReconcileOutcome:
    """What the reconcile loop observed and did before the flip.

    ``drift`` describes sources still changing when the loop settled, which
    belong to the next sync; ``None`` means the candidate matched disk.
    """

    rounds: int
    quiescent: bool
    inventory_sha256: str
    applied_created: int
    applied_changed: int
    applied_deleted: int
    hints_observed: int
    hint_coverage: bool
    drift: str | None = None
    source_basis: str = 'live'


@dataclass(frozen=True)
class PublicationOutcome:
    """What the post-flip completion pass observed and did.

    Non-success is a value, not an exception: the generation is already served
    and must stay served, so the caller reports ``reason`` rather than acting
    on a raise. A completion can carry ``drift``, as before the flip.
    """

    complete: bool
    reason: str | None = None
    rounds: int = 0
    inventory_sha256: str | None = None
    applied_created: int = 0
    applied_changed: int = 0
    applied_deleted: int = 0
    hints_observed: int = 0
    hint_coverage: bool = False
    requires_rebuild: bool = False
    drift: str | None = None
    source_basis: str = 'live'

    @property
    def summary(self) -> str:
        """One factual receipt shared by the maintenance journal and command."""
        if not self.complete:
            return str(self.reason or 'the sources did not settle')
        if self.source_basis == 'captured':
            return 'published the checked source snapshot'
        return (
            f'reconciled in {term.count(self.rounds, "round")} '
            f'({self.applied_created} created, {self.applied_changed} '
            f'changed, {self.applied_deleted} deleted)'
        )


def _sealed_inventory(conn) -> tuple[SourceInventory, SourceRevision]:
    """Read the candidate's sealed source state as a comparable inventory."""
    revision = read_source_revision(conn)
    return (
        SourceInventory.from_items(
            InventoryItem(
                workspace_id=item.workspace_id,
                source_name=item.source_name,
                normalized_path=item.normalized_path,
                content_sha256=item.content_sha256,
            )
            for item in revision.items
        ),
        revision,
    )


def _stamp(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _canonical_inventory_json(inventory: SourceInventory) -> str:
    """The exact payload :attr:`SourceInventory.sha256` digests.

    Persisting the ITEMS is what makes a later diff possible at all: the sealed
    ``build_sources`` rows are dropped at finalization and the published corpus
    cannot reproduce per-file content hashes. Producing the payload here and
    letting the writer verify it against the digest keeps one enforcement point
    -- should the inventory's canonical form ever change, the write fails loudly
    instead of storing a baseline that silently reads as untrusted.
    """
    return json.dumps(
        [asdict(item) for item in inventory.items],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _inventory_from_canonical_json(payload: str) -> SourceInventory:
    entries = json.loads(payload)
    return SourceInventory.from_items(
        InventoryItem(
            workspace_id=str(entry["workspace_id"]),
            source_name=str(entry["source_name"]),
            normalized_path=str(entry["normalized_path"]),
            content_sha256=str(entry["content_sha256"]),
        )
        for entry in entries
    )


@dataclass(frozen=True)
class _AppliedRound:
    """What one round's applies verifiably did."""

    created: int
    changed: int
    deleted: int
    settled: bool        # every diff item provably landed as captured
    failure: str | None  # structural: another round cannot help


@dataclass(frozen=True)
class _RoundLoopOutcome:
    """Mechanics shared by the pre-flip and post-flip policies."""

    status: str
    rounds: int
    inventory_sha256: str | None
    applied_created: int
    applied_changed: int
    applied_deleted: int
    hints_observed: int
    hint_coverage: bool
    last_diff: tuple[int, int, int] = (0, 0, 0)
    failure: str | None = None
    capture_error: InventoryCaptureError | None = None
    drift: str | None = None


def _apply_diff(diff, apply_delta) -> _AppliedRound:
    """Apply one round's diff and classify what verifiably landed.

    Deletions first so a rename's old identity is gone before its new one
    arrives, then creations, then in-place content changes. An item counts as
    applied only when the callback's verdict proves the reconciled index now
    reflects the captured item: an applied action consistent with the change
    kind, and — for present files — a parsed-content digest equal to the
    captured ``content_sha256``. A digest mismatch means the source moved
    between the capture and the parse (the A-B-A shape a later capture cannot
    see), so the round is simply not settled and the loop takes another one.
    A structural verdict is reported as ``failure``: the apply machinery is
    aimed at the wrong index or cannot see the source at all, and no number of
    rounds will change that.
    """
    created = changed = deleted = 0
    settled = True
    failure = None
    for kind, items in (
        ("deleted", diff.deleted),
        ("created", diff.created),
        ("changed", diff.changed),
    ):
        for item in items:
            application = apply_delta(item, kind)
            if not isinstance(application, DeltaApplication):
                settled = False
                failure = failure or (
                    f"the delta for {item.normalized_path!r} returned "
                    f"{type(application).__name__} instead of a DeltaApplication"
                )
                continue
            action = application.action
            if action not in _APPLY_ACTIONS:
                settled = False
                failure = failure or (
                    f"the delta for {item.normalized_path!r} reported {action!r}, "
                    "which cannot have updated the index being reconciled"
                )
                continue
            if kind == "deleted":
                if action == "deleted":
                    deleted += 1
                else:
                    # The file reappeared under the apply; the next capture
                    # sees it and the next round converges on it.
                    settled = False
            elif action == "deleted":
                # The file vanished under the apply; same treatment.
                settled = False
            elif application.content_sha256 != item.content_sha256:
                # The bytes the engine parsed are not the bytes the capture
                # recorded: the index now holds content no inventory attests.
                settled = False
            elif kind == "created":
                created += 1
            else:
                changed += 1
    return _AppliedRound(
        created=created,
        changed=changed,
        deleted=deleted,
        settled=settled,
        failure=failure,
    )


def _record_settled_inventory(
    conn,
    *,
    phase: str,
    generation: int,
    inventory: SourceInventory,
    captured_at: float | None = None,
    completed_at: float | None = None,
    source_basis: str = 'live',
) -> None:
    record_publication_phase(
        conn,
        phase=phase,
        generation=generation,
        inventory_sha256=inventory.sha256,
        inventory_json=_canonical_inventory_json(inventory),
        captured_at=captured_at,
        completed_at=completed_at,
        source_basis=source_basis,
    )


def attest_captured_inventory(conn, captured, *, generation, after_flip=False):
    """Bind publication to checked bytes without claiming the live files settled."""
    if after_flip:
        state = read_earned_publication_state(conn, generation=generation)
        payload = read_publication_inventory_json(conn)
        if (state is None or state.source_basis != 'captured' or payload is None
                or _inventory_from_canonical_json(payload) != captured):
            raise ValueError('the generation no longer matches its checked source snapshot')
    else:
        baseline, _sealed = _sealed_inventory(conn)
        if baseline != captured:
            raise ValueError('the candidate was built from a different source snapshot')
    _record_settled_inventory(conn, phase=PUBLICATION_COMPLETE if after_flip else PRE_FLIP_COMPLETE,
                              generation=generation, inventory=captured, source_basis='captured',
                              **({'completed_at': time.time()} if after_flip else {'captured_at': time.time()}))
    if after_flip:
        return PublicationOutcome(complete=True, inventory_sha256=captured.sha256, source_basis='captured')
    return ReconcileOutcome(rounds=0, quiescent=False, inventory_sha256=captured.sha256,
                            applied_created=0, applied_changed=0, applied_deleted=0,
                            hints_observed=0, hint_coverage=False, source_basis='captured')


def _seal_publication(
    conn,
    *,
    generation: int,
    sealed: SourceRevision,
    inventory: SourceInventory,
    mutated: bool,
    captured_at: float,
) -> None:
    """Make the manifest match the settled inventory, then record the phase.

    ``pre-flip-complete`` attests that what the candidate seals is what is on
    disk, so the manifest is rebased whenever the two diverged. A rebase clears
    the stage seals, and finalization requires them, so they are recomputed from
    the corpus the applies actually produced.
    """
    final = SourceRevision.from_items(inventory.as_source_revision_items())
    if mutated or final.sha256 != sealed.sha256:
        rebase_source_revision(conn, final)
        reseal_stages_from_corpus(conn, completed_at=_stamp(captured_at))
    _record_settled_inventory(
        conn,
        phase=PRE_FLIP_COMPLETE,
        generation=generation,
        inventory=inventory,
        captured_at=captured_at,
    )


def _run_reconcile_rounds(
    conn,
    configs: Iterable[object],
    *,
    previous: SourceInventory,
    session,
    apply_delta: Callable[[InventoryItem, str], object],
    max_rounds: int,
    settle_seconds: float,
    allow_empty: bool,
    refuse_empty_reduction: bool,
    on_first_mutation: Callable[[], None],
    on_quiescent: Callable[[SourceInventory, bool], None],
    after_apply: Callable[[], None],
) -> _RoundLoopOutcome:
    """Run the one authoritative capture/diff/apply/convergence loop.

    The wrappers supply policy: before the flip failures raise and the settled
    inventory seals the candidate; after the flip failures become an
    incomplete-publication value and the settled inventory records completion.
    Keeping the mechanics here prevents those policies from drifting into two
    subtly different reconciliation algorithms.

    Files edited during a build never stop it (user decision, 2026-10-20). A
    file still changing when captured keeps its settled state, and changes
    still arriving after the last round settle on the last inventory that
    verifiably landed (status ``drifted``); ``drift`` names both for the
    caller, and the next sync picks the changes up. Either way the settled
    inventory leaves out every file an unsettled round touched, so a later
    comparison applies it again rather than trusting content no capture saw.
    """
    if max_rounds < 1:
        raise ValueError("reconcile requires at least one round")
    configs = list(configs)
    created = changed = deleted = 0
    hints = 0
    mutation_window_open = False
    last_diff = (0, 0, 0)
    unsettled: set[str] = set()
    # Applied without verifiably landing and not reapplied as captured since:
    # what the index holds for them is unknown, so no attestation may claim them.
    touched: set[tuple[str, str, str]] = set()

    def _verified(inventory: SourceInventory) -> SourceInventory:
        return SourceInventory.from_items(
            (item for item in inventory.items if item.identity not in touched), unsettled=inventory.unsettled,
        )

    def _outcome(
        status: str,
        round_number: int,
        *,
        current: SourceInventory | None = None,
        failure: str | None = None,
        capture_error: InventoryCaptureError | None = None,
    ) -> _RoundLoopOutcome:
        notes = [f'{term.count(len(unsettled), "file")} kept changing while read'] if unsettled else []
        if status == "drifted":
            notes.insert(0, f'sources kept changing across {term.count(round_number, "catch-up round")} '
                            f'(last: {last_diff[0]} created, {last_diff[1]} changed, {last_diff[2]} deleted)')
        return _RoundLoopOutcome(
            status=status,
            rounds=round_number,
            inventory_sha256=(None if current is None else current.sha256),
            applied_created=created,
            applied_changed=changed,
            applied_deleted=deleted,
            hints_observed=hints,
            hint_coverage=bool(session.alive),
            last_diff=last_diff,
            failure=failure,
            capture_error=capture_error,
            drift='; '.join(notes) or None,
        )

    for round_number in range(1, max_rounds + 1):
        if settle_seconds > 0 and round_number > 1:
            time.sleep(settle_seconds)
        hints += session.drain_count()
        conn.commit()

        try:
            current = capture_current_inventory(
                configs, allow_missing_roots=allow_empty, previous=previous,
            )
        except InventoryCaptureError as exc:
            return _outcome(
                "capture-failed", round_number, capture_error=exc,
            )
        unsettled.update(current.unsettled)
        diff = diff_inventories(previous, current)
        # A touched file gone from both captures is invisible to that comparison,
        # yet the index may hold rows for it, so it is withdrawn like any deletion.
        listed = {item.identity for item in (*previous.items, *current.items)}
        vanished = [InventoryItem(*identity, content_sha256='') for identity in touched - listed
                    if identity[2] not in current.unsettled]
        if vanished:
            diff = InventoryDiff(diff.created, diff.changed, tuple(sorted((*diff.deleted, *vanished))))

        if diff.is_empty:
            landed = _verified(current)
            on_quiescent(landed, mutation_window_open)
            hints += session.drain_count()
            conn.commit()
            return _outcome("quiescent", round_number, current=landed)

        if refuse_empty_reduction and current.is_empty and not previous.is_empty:
            return _outcome("empty-refused", round_number, current=current)

        if not mutation_window_open:
            on_first_mutation()
            conn.commit()
            mutation_window_open = True

        applied = _apply_diff(diff, apply_delta)
        after_apply()
        created += applied.created
        changed += applied.changed
        deleted += applied.deleted
        last_diff = (len(diff.created), len(diff.changed), len(diff.deleted))
        if applied.failure is not None:
            hints += session.drain_count()
            conn.commit()
            return _outcome(
                "apply-failed", round_number, current=current,
                failure=applied.failure,
            )
        identities = {item.identity for item in (*diff.created, *diff.changed, *diff.deleted)}
        if applied.settled:
            previous = current
            touched -= identities
        else:
            touched |= identities

    landed = _verified(previous)
    on_quiescent(landed, mutation_window_open)
    hints += session.drain_count()
    conn.commit()
    return _outcome("drifted", max_rounds, current=landed)


def reconcile_before_flip(
    conn,
    configs: Iterable[object],
    *,
    generation: int,
    session,
    apply_delta: Callable[[InventoryItem, str], object],
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    settle_seconds: float = 0.0,
    allow_empty: bool = False,
    now: Callable[[], float] = time.time,
) -> ReconcileOutcome:
    """Converge the candidate onto the current sources before it is published.

    ``configs`` is the resolved-workspace iterable the sealed source revision
    was built from. ``generation`` is the number the candidate will be installed
    at; the attestation is bound to it so a database copied out of this one can
    never be read as having earned it. ``apply_delta(item, change_kind)``
    applies one item to the candidate, with ``change_kind`` in
    ``{'created', 'changed', 'deleted'}``, and returns a
    :class:`DeltaApplication` reporting the engine's verdict and the digest of
    the bytes it parsed. The baseline advances only over a round whose every
    item verifiably landed as captured; anything else costs another round.

    Returns a :class:`ReconcileOutcome` with the publication phase recorded;
    when the budget is spent with changes still arriving, it is not
    ``quiescent`` and the candidate seals the last inventory that verifiably
    landed, with ``drift`` saying what moved. Raises
    :class:`DeltaApplicationFailedError` when a delta reports it cannot update
    the candidate at all, or propagates ``InventoryCaptureError`` when the
    tree cannot be read completely. Both leave the candidate resumable and the
    pointer untouched.

    ``allow_empty`` is the caller's explicit destructive authorization, the
    same one the post-flip loop takes: it authorizes capturing past a missing
    workspace root or source anchor (whose files then apply as deletions)
    instead of failing the capture closed. The caller owns how the
    authorization is obtained; this stays a pure function of its arguments.

    The caller owns the connection; every write is committed here so no lock is
    held across ``apply_delta``, which opens its own connection.
    """
    baseline, sealed = _sealed_inventory(conn)
    loop = _run_reconcile_rounds(
        conn,
        configs,
        previous=baseline,
        session=session,
        apply_delta=apply_delta,
        max_rounds=max_rounds,
        settle_seconds=settle_seconds,
        allow_empty=allow_empty,
        refuse_empty_reduction=False,
        on_first_mutation=lambda: rebase_source_revision(conn, sealed),
        on_quiescent=lambda current, mutated: _seal_publication(
            conn,
            generation=generation,
            sealed=sealed,
            inventory=current,
            mutated=mutated,
            captured_at=now(),
        ),
        after_apply=lambda: None,
    )
    if loop.status == "capture-failed":
        assert loop.capture_error is not None
        raise loop.capture_error
    if loop.status == "apply-failed":
        raise DeltaApplicationFailedError(
            f"reconciliation could not update the candidate: {loop.failure}. "
            "The candidate is retained and resumable."
        )
    assert loop.status in {"quiescent", "drifted"} and loop.inventory_sha256 is not None
    return ReconcileOutcome(
        rounds=loop.rounds,
        quiescent=loop.status == "quiescent",
        inventory_sha256=loop.inventory_sha256,
        applied_created=loop.applied_created,
        applied_changed=loop.applied_changed,
        applied_deleted=loop.applied_deleted,
        hints_observed=loop.hints_observed,
        hint_coverage=loop.hint_coverage,
        drift=loop.drift,
    )


def reconcile_after_flip(
    conn,
    configs: Iterable[object],
    *,
    generation: int,
    session,
    apply_delta: Callable[[InventoryItem, str], object],
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    settle_seconds: float = 0.0,
    allow_empty: bool = False,
    now: Callable[[], float] = time.time,
) -> PublicationOutcome:
    """Complete the publication of the generation now being SERVED.

    The candidate was complete as of the pre-flip cutoff, so everything that
    landed afterwards is an ordinary delta -- the same loop, run against the
    served generation and diffed from the inventory that generation attested.
    Convergence records ``complete``, and so do changes still arriving after
    the last round: completion then attests the last inventory that verifiably
    landed and carries ``drift``, because files edited during a build never
    stop it; nothing else records completion.

    ``generation`` is the number being served, and no work starts until the
    stored attestation proves it belongs to it: an inherited row (a copied
    database) describes a different generation's settled inventory, and diffing
    against it would apply another generation's deltas here.

    ``allow_empty`` authorizes destructive reduction: a round that would
    reconcile the served generation down to no sources at all, and capturing
    past a missing workspace root or source anchor (whose files then apply as
    deletions). Unauthorized, the empty round is refused and the missing root
    fails the capture closed. The caller owns how the authorization is
    obtained, so this stays a pure function of its arguments.

    Returns a :class:`PublicationOutcome`. An unreadable capture, a missing
    baseline, an unauthorized total emptying, and a delta that reports it could
    not update the served generation at all -- every one of these returns
    ``complete=False`` with a
    reason and changes nothing about what is served. Nothing raises: the
    pointer already moved, the served generation is strictly fresher than its
    predecessor, and rollback heals corruption rather than staleness -- so the
    only correct responses are "finish it" and "report that it is not
    finished". ``apply_delta`` follows the same :class:`DeltaApplication`
    contract as the pre-flip loop, and the baseline advances only over a round
    whose every item verifiably landed as captured.
    """
    if max_rounds < 1:
        raise ValueError("reconcile requires at least one round")
    configs = list(configs)
    attested = read_earned_publication_state(conn, generation=generation)
    if attested is not None and attested.source_basis == 'captured':
        return PublicationOutcome(complete=False,
                                  reason='The checked source publication must be completed by its restore or transfer owner.',
                                  source_basis='captured')
    if attested is None:
        return PublicationOutcome(
            complete=False,
            reason=(
                f"generation {generation} carries no publication attestation of "
                "its own, so there is no settled inventory to complete against"
            ),
        )
    payload = read_publication_inventory_json(conn)
    if payload is None:
        return PublicationOutcome(
            complete=False,
            reason=(
                f"generation {generation} recorded no verifiable settled "
                "inventory, so a post-flip comparison has no baseline"
            ),
        )
    try:
        previous = _inventory_from_canonical_json(payload)
    except (KeyError, TypeError, ValueError) as exc:
        return PublicationOutcome(
            complete=False,
            reason=f"the attested inventory could not be read: {exc}",
        )

    def _record_completion(current: SourceInventory, _mutated: bool) -> None:
        from daecore.testing.crashpoints import crashpoint

        crashpoint("post-flip-reconcile-settled")
        _record_settled_inventory(
            conn,
            phase=PUBLICATION_COMPLETE,
            generation=generation,
            inventory=current,
            completed_at=now(),
        )

    def _post_apply_crashpoint() -> None:
        from daecore.testing.crashpoints import crashpoint

        crashpoint("post-flip-replay-applied")

    loop = _run_reconcile_rounds(
        conn,
        configs,
        previous=previous,
        session=session,
        apply_delta=apply_delta,
        max_rounds=max_rounds,
        settle_seconds=settle_seconds,
        allow_empty=allow_empty,
        refuse_empty_reduction=not allow_empty,
        on_first_mutation=lambda: None,
        on_quiescent=_record_completion,
        after_apply=_post_apply_crashpoint,
    )
    common = dict(
        rounds=loop.rounds,
        applied_created=loop.applied_created,
        applied_changed=loop.applied_changed,
        applied_deleted=loop.applied_deleted,
        hints_observed=loop.hints_observed,
        hint_coverage=loop.hint_coverage,
    )
    if loop.status in {"quiescent", "drifted"}:
        return PublicationOutcome(
            complete=True,
            inventory_sha256=loop.inventory_sha256,
            drift=loop.drift,
            **common,
        )
    if loop.status == "capture-failed":
        return PublicationOutcome(
            complete=False,
            reason=(
                "the source inventory could not be captured: "
                f"{loop.capture_error}"
            ),
            **common,
        )
    if loop.status == "empty-refused":
        return PublicationOutcome(
            complete=False,
            reason=(
                "every indexed source disappeared while this generation was "
                "being published, so completing it would leave the served "
                "index empty; the generation keeps serving its current "
                "contents and its publication is recorded as incomplete"
            ),
            **common,
        )
    assert loop.status == "apply-failed"
    return PublicationOutcome(
        complete=False,
        reason=f"a post-flip delta could not be applied: {loop.failure}",
        **common,
    )


__all__ = [
    "DEFAULT_MAX_ROUNDS",
    "DeltaApplication",
    "DeltaApplicationFailedError",
    "PRE_FLIP_COMPLETE",
    "PUBLICATION_COMPLETE",
    "PublicationOutcome",
    "ReconcileOutcome",
    "reconcile_after_flip",
    "reconcile_before_flip",
]
