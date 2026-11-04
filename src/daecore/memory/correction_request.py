"""One requested correction, from its checks to the committed change.

Every caller that corrects owned memory applies it here: the target checks,
the replacement memory a replace or merge mints, and the store's supersede or
merge, inside the one transaction the caller's mutation invocation owns.
Callers keep their own argument shapes, attribution and replies.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryStoreWriteError, MemoryWriteTimeError
from daecore.memory.correction import CorrectionTargetChangedError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.memory.records.revisions import MemoryRevisionError
from daecore.time_utils import utc_now

Operation = Literal['replace', 'retire', 'merge']


class CorrectionRefused(Exception):
    """A request refused before any change, or with ``refused=False`` Daecore's own failure."""

    def __init__(self, code: str, message: str, *, refused: bool = True):
        super().__init__(message)
        self.code, self.refused = code, refused


@dataclass(frozen=True)
class CorrectionAuthor:
    """Who makes a correction, as its events and any replacement record them."""

    producer_id: str
    client: str | None
    session: str | None
    model: str | None
    workspace_id: str | None


@dataclass(frozen=True)
class AppliedCorrection:
    """A committed correction: its outcome and what the store returned."""

    outcome: str
    result: dict[str, Any]

    @property
    def target_ids(self) -> list[str]:
        return list(self.result['target_ids']) if self.outcome == 'merged' else [self.result['target_id']]

    @property
    def winner_id(self) -> str | None:
        return self.result.get('winner_id')


def require_reason(reason, *, merge: bool) -> None:
    """Every correction says why; a caller may check this before reading anything else."""
    if not reason or not isinstance(reason, str):
        raise CorrectionRefused('invalid_request', 'correction_reason must be a non-empty string explaining the '
                                + ('merge.' if merge else 'correction.'))


def require_citable(citations, new_content, *, merge: bool) -> None:
    """Citations need a replacement body; a caller may check this before opening the store."""
    if not merge and citations and not (isinstance(new_content, str) and new_content.strip()):
        raise CorrectionRefused('invalid_request',
                                'citations need new_content; a retire has no replacement body to cite from.')


def require_shape(operation, target_count: int, new_content) -> None:
    """Each operation's own rules, so no caller can turn one into another."""
    if operation not in ('replace', 'retire', 'merge'):
        raise CorrectionRefused('invalid_request', f'operation must be replace, retire or merge, not {operation!r}.')
    if operation == 'retire':
        if new_content is not None:
            raise CorrectionRefused('invalid_request',
                                    'retire takes no new_content; replace the memory to give it new text.')
    elif not (isinstance(new_content, str) and new_content.strip()):
        raise CorrectionRefused('invalid_request', f'{operation} needs new_content.')
    if operation == 'merge' and target_count < 2:
        raise CorrectionRefused('invalid_request', 'merge takes two or more targets.')
    if operation != 'merge' and target_count != 1:
        raise CorrectionRefused('invalid_request', f'{operation} takes exactly one target.')


def replacement_content(new_content: str) -> str:
    """The body a correction's new text becomes: trimmed and validated, as the correction applies it."""
    from daecore.memory.records.schema import validate_memory_content

    return validate_memory_content(new_content.strip())


@dataclass(frozen=True)
class CheckedCorrection:
    """A correction that passed every check made before anything is written."""

    target_ids: tuple[str, ...]
    targets: tuple[Any, ...]
    content: str | None
    reason: str


def check_correction(
    store, operation: Operation, references: Sequence[str], *, new_content: str | None, reason: str,
    citations: tuple = (),
) -> CheckedCorrection:
    """Every check a correction passes before it writes; refusals raise :class:`CorrectionRefused`.

    The operation's own rules, its reason and citability, each target's
    identity, authority and state, and replacement text that differs from
    every target. A caller that asks for confirmation runs these before
    asking, and :func:`apply_correction` runs them before it mints anything.
    """
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.correction import is_source_anchored
    from daecore.memory.records.contracts import memory_id

    merge = operation == 'merge'
    require_shape(operation, len(references), new_content)
    require_reason(reason, merge=merge)
    require_citable(citations, new_content, merge=merge)

    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE if merge else MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=list(references),
        content=new_content,
        correction_reason=reason,
    )
    if isinstance(prepared, MemoryActionRefusal):
        raise CorrectionRefused(prepared.code, prepared.message)
    target_ids = tuple(prepared.target_memory_ids)
    assert prepared.correction_reason is not None

    # Cheap deterministic guards before any mint: exists, owned and current. The
    # core checks again under the commit lock; refusing here means a refused
    # correction never leaves an orphan replacement.
    targets = []
    for target_id in target_ids:
        target = store.get(target_id)
        if target is None:
            raise CorrectionRefused('not_found', f"memory record {target_id!r} not found.")
        if is_source_anchored(target):
            raise CorrectionRefused('source_anchored', (
                f"`{target_id}` is source-anchored ({target.origin.value}). Its content re-syncs from the source "
                "document, so a correction would be undone by the next reindex — edit the source document instead."
            ))
        if not target.is_current:
            raise CorrectionRefused('already_retired', f"`{target_id}` is already retired; " + (
                'cannot merge a retired memory.' if merge else 'nothing to correct.'))
        targets.append(target)

    content = None
    if prepared.content is not None and prepared.content.strip():
        # Mirror remember's content-addressed id to detect a replacement identical
        # to a target and a fresh mint as opposed to a collapse onto an existing record.
        try:
            content = replacement_content(prepared.content)
        except ValueError as exc:
            raise CorrectionRefused('invalid_content', str(exc)) from exc
        if memory_id(content) in set(target_ids):
            raise CorrectionRefused('identical_content', (
                'new_content is identical to one of the merge targets. Change it so the consolidated memory is '
                'distinct from every target.' if merge else
                'new_content is identical to the target memory. Change it, or retire the memory instead.'))
    return CheckedCorrection(target_ids, tuple(targets), content, prepared.correction_reason)


def reviewed_targets(store, target_ids, values, *, replacement_id=None, replacement_revision=None):
    """Bind supplied observations before a compound mutation stages any writes.

    Short input references resolve once; their tokens are never refreshed. A
    replacement absent during preparation must still be absent at the first
    write, so a concurrent save cannot become an unreviewed reused winner.
    """
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.canonical.retry_outcomes import current_invocation
    from daecore.memory.records.revisions import require_exact_revisions, require_revision_token
    from daecore.memory.reference import resolve_record_reference

    if not isinstance(values, Mapping):
        return require_exact_revisions(target_ids, values)  # raises the public refusal
    normalized = {}
    for reference, token in values.items():
        try:
            record_id = resolve_record_reference(store, reference, expected={EvidenceKind.MEMORY, EvidenceKind.IMPORTED},
                                                 operation='reviewed memory change')
        except (EvidenceIdentityError, TypeError) as exc:
            raise MemoryRevisionError('memory_revision_targets', 'A reviewed-state token names an invalid target.') from exc
        if record_id in normalized:
            raise MemoryRevisionError('memory_revision_targets', 'Provide each reviewed target exactly once.')
        normalized[record_id] = token
    expected = require_exact_revisions(target_ids, normalized)
    absent = ()
    if replacement_id is not None:
        if store.get(replacement_id) is None:
            if replacement_revision is not None:
                raise MemoryRevisionError('memory_changed', 'The reviewed replacement is unavailable; inspect it again.')
            absent = (replacement_id,)
        else:
            try:
                expected[replacement_id] = require_revision_token(replacement_revision, field='replacement_revision')
            except MemoryRevisionError as exc:
                raise MemoryRevisionError(
                    exc.code, f'Replacement {replacement_id} already exists. Inspect it and copy its memory_revision '
                    'into replacement_revision before choosing to reuse it.',
                ) from exc
    elif replacement_revision is not None:
        raise MemoryRevisionError('memory_revision_targets', 'A retirement has no replacement to review.')
    invocation = current_invocation(store.database)
    if invocation is None:
        raise RuntimeError('reviewed tool targets require the mutation transaction owner')
    invocation.expect_revisions(expected, absent=absent)
    return expected


def check_replacement(store, *, citations, source, reason_citations, reason, corpus_resolver,
                      retired=frozenset()) -> None:
    """Check time and requested citations before a replacement is minted.

    The commit resolves them again under its lock; this cheap pass keeps an
    unusable citation from minting a hidden winner first. ``source`` is the
    prospective body when there is one, and ``retired`` names the records
    this correction is about to retire: they still read current here, so the
    commit's rule is applied to them now rather than after the mint.
    """
    from daecore.memory.citation_resolution import (
        resolve_citation_entries,
        resolve_reason_citation_entries,
    )
    from daecore.memory.records.citations import refuse_retired_targets

    with store._locked():
        now = utc_now()
        store.database.require_write_time((*retired, source.id), now)
    if citations:
        refuse_retired_targets(resolve_citation_entries(
            citations, source_record=source, store=store,
            corpus_resolver=corpus_resolver, now=now,
        ), frozenset(retired))
    if reason_citations:
        resolve_reason_citation_entries(
            reason_citations, correction_id='0' * 32, reason=reason, store=store,
            corpus_resolver=corpus_resolver, now=now,
        )


def prepare_replacement(store, content, prospective_winner, targets, *, author: CorrectionAuthor, now):
    """Retain an existing winner's preimage; stage only a genuinely new body.

    The correction writer owns every change to a retained winner. Calling ordinary
    remember first would change its provenance and lifecycle before the snapshot.
    The invocation's absence precondition still refuses a concurrent exact insert.
    """
    from daecore.memory.correction import build_author_entry
    from daecore.memory.records.authorship import AUTHORS_CAP, AUTHORS_KEY, author_chain
    from daecore.memory.records.remember import RememberDisposition

    if prospective_winner is not None:
        return prospective_winner, False
    remembered = store.remember(
        content, producer_id=author.producer_id, client=author.client, model=author.model, session=author.session,
        linked_memory_ids=[target.id for target in targets],
        metadata={AUTHORS_KEY: [*author_chain(targets[0]), build_author_entry(
            runtime=author.client, session=author.session, model=author.model, action='authored', now=now,
        )][-AUTHORS_CAP:]},
        _pending_winner_for=targets[0].id, workspace_id=author.workspace_id,
    )
    return remembered.record, remembered.disposition is RememberDisposition.CREATED


def apply_correction(
    store, operation: Operation, references: Sequence[str], revisions: Mapping[str, str], *,
    new_content: str | None, reason: str, replacement_revision: str | None,
    citations: tuple, reason_citations: tuple, carry_citations: bool, author: CorrectionAuthor,
    corpus_resolver_for: Callable[[tuple], Any], judge_documents: Callable[[list[dict]], list[str | None]],
) -> AppliedCorrection:
    """Replace or retire one target, or merge two or more, under one correction.

    ``references`` are the targets as the caller named them and ``revisions``
    the reviewed ``memory_revision`` of each, keyed the same way. Refusals raise
    :class:`CorrectionRefused`; citation, clock, changed-target and isolation
    failures raise their own errors for the caller to describe, and revision
    and store-acquisition failures propagate to the invocation that owns the
    transaction, which rolls back any replacement already minted.
    """
    from daecore.memory.correction import CorrectionError, merge_records, supersede_record
    from daecore.memory.records.citations import CitationError
    from daecore.memory.records.contracts import memory_id

    checked = check_correction(store, operation, references, new_content=new_content, reason=reason,
                               citations=citations)
    merge = operation == 'merge'
    target_ids, targets, reason = list(checked.target_ids), list(checked.targets), checked.reason

    now = utc_now()
    # The replace path keys its reviewed revision by the resolved id, a merge by
    # the references as named; both resolve to the same records.
    reviewed = revisions if merge else {targets[0].id: revisions[references[0]]}
    winner, winner_created, expected = None, False, None
    if checked.content is not None:
        # winner_created binds ownership, so it is true ONLY for a genuinely new
        # record: a revert removing a collapse would remove a bystander.
        accepted_content = checked.content
        prospective_id = memory_id(accepted_content)
        source = SimpleNamespace(id=prospective_id, content=accepted_content, incarnation_id='0' * 64)
        check_replacement(store, citations=citations, source=source, reason_citations=reason_citations,
                          reason=reason, corpus_resolver=corpus_resolver_for((*citations, *reason_citations)),
                          retired=frozenset(target_ids))
        prospective_winner = store.get(prospective_id)
        expected = reviewed_targets(store, target_ids, reviewed,
                                    replacement_id=prospective_id, replacement_revision=replacement_revision)
        try:
            winner, winner_created = prepare_replacement(store, accepted_content, prospective_winner, targets,
                                                         author=author, now=now)
        except (MemoryWriteTimeError, CorrectionTargetChangedError):
            raise
        except (MemoryRevisionError, *MEMORY_STORE_ACQUISITION_ERRORS):
            raise
        except (MemoryStoreWriteError, OSError, ValueError) as exc:
            raise CorrectionRefused('correction_failed', str(exc), refused=False) from exc
    if expected is None:
        expected = reviewed_targets(store, target_ids, reviewed, replacement_revision=replacement_revision)

    shared = dict(
        expected_revisions=expected, reason=reason, winner_created=winner_created, runtime=author.client,
        session=author.session, model=author.model, producer_id=author.producer_id,
        workspace_id=author.workspace_id, citations=citations, reason_citations=reason_citations,
        corpus_resolver=corpus_resolver_for((*citations, *reason_citations)), carry_citations=carry_citations,
        judge_documents=judge_documents,
    )
    try:
        if merge:
            result = merge_records(store, target_ids, winner=winner, activate_winner=True, **shared)
        else:
            result = supersede_record(store, target_ids[0], winner=winner, activate_winner=winner is not None,
                                      **shared)
    except (CitationError, MemoryWriteTimeError, CorrectionTargetChangedError, CorrectionIsolationError):
        raise
    except MEMORY_STORE_ACQUISITION_ERRORS:
        raise
    except (CorrectionError, MemoryStoreWriteError, OSError) as exc:
        # The invocation transaction rolls the minted replacement back with the
        # rest, so a failed correction leaves nothing behind.
        raise CorrectionRefused('correction_failed', str(exc), refused=False) from exc
    if merge:
        return AppliedCorrection('merged', result)
    return AppliedCorrection('replaced' if result['mode'] == 'replace' else 'retired', result)


__all__ = [
    'AppliedCorrection', 'CheckedCorrection', 'CorrectionAuthor', 'CorrectionRefused', 'Operation',
    'apply_correction', 'check_correction', 'check_replacement', 'prepare_replacement', 'replacement_content',
    'require_citable', 'require_reason', 'require_shape', 'reviewed_targets',
]
