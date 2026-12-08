"""One requested correction, from its checks to the committed change.

Every caller that corrects owned memory applies it here: the target checks,
the replacement memory a replace or merge mints, and the store's supersede or
merge, inside the one transaction the caller's mutation invocation owns.
Callers keep their own argument shapes, attribution and replies.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Literal

from daecore.memory.canonical.access_lock import MEMORY_STORE_ACQUISITION_ERRORS
from daecore.memory.canonical.errors import MemoryStoreWriteError, MemoryWriteTimeError
from daecore.memory.correction_dependencies import CorrectionIsolationError
from daecore.memory.correction_errors import CorrectionTargetChangedError
from daecore.memory.records.authorship import UNATTRIBUTED, MemoryAuthor
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    replacement_exists,
    require_revision_token,
)
from daecore.time_utils import utc_now

Operation = Literal['replace', 'retire', 'merge']


@dataclass(frozen=True)
class CorrectionRequest:
    """What a caller asks of one correction, unchanged from the tool to the atomic write.

    ``reason`` says why, and ``expected_revisions`` binds the request to the
    state its caller reviewed. ``citations`` back the replacement's body; the
    reason is prose and cites nothing. With ``carry_citations`` the
    replacement inherits the targets' citations instead, and
    ``judge_documents`` judges their document citations.
    ``corpus_resolver_for`` builds a resolver for one write, because a resolver
    is never kept across writes. ``now`` fixes the commit's time for a caller
    that must choose it.
    """

    reason: str
    expected_revisions: Mapping[str, str]
    author: MemoryAuthor = UNATTRIBUTED
    citations: tuple[Any, ...] = ()
    carry_citations: bool = False
    corpus_resolver_for: Callable[[tuple], Any] | None = None
    judge_documents: Callable[[list[dict]], list[str | None]] | None = None
    now: datetime | None = None

    def corpus_resolver(self) -> Any | None:
        """A fresh resolver for one write, for exactly what this request cites."""
        if self.corpus_resolver_for is None:
            return None
        return self.corpus_resolver_for(self.citations)


@dataclass(frozen=True)
class Replacement:
    """The memory that takes over from a correction's targets.

    ``created`` is true only for a record this correction genuinely authored,
    never one whose text collapsed onto an existing memory. ``activate`` closes
    the crash window: the caller mints the replacement hidden, and the commit
    opens it in the same write that hides the targets.
    """

    record: Any
    created: bool = False
    activate: bool = False


@dataclass(frozen=True)
class NamedReplacement:
    """A memory already saved that a caller names to take over, with the revision the caller reviewed."""

    id: str
    memory_revision: str


class CorrectionRefused(Exception):
    """A request refused before any change, or with ``refused=False`` Daecore's own failure.

    A refusal over a retired target carries ``retirement``: how it was retired and what replaced it.
    """

    def __init__(self, code: str, message: str, *, refused: bool = True, retirement: dict | None = None,
                 field: str | None = None):
        super().__init__(message)
        self.code, self.refused, self.retirement, self.field = code, refused, retirement, field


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
                                + ('merge.' if merge else 'correction.'), field='correction_reason')


def require_citable(operation, citations) -> None:
    """Citations need a replacement body; a caller may check this before opening the store."""
    if operation == 'retire' and citations:
        raise CorrectionRefused('invalid_request',
                                'citations need a replacement; a retire has no replacement body to cite from.',
                                field='citations')


def require_shape(operation, target_count: int, new_content, replacement: NamedReplacement | None = None) -> None:
    """Each operation's own rules, so no caller can turn one into another: the operation, then the number
    of targets, then what takes over."""
    if operation not in ('replace', 'retire', 'merge'):
        raise CorrectionRefused('invalid_request', f'operation must be replace, retire or merge, not {operation!r}.',
                                field='operation')
    require_target_count(operation, target_count)
    require_takeover(operation, new_content, replacement)


def require_target_count(operation, target_count: int) -> None:
    """Exactly one target for ``replace`` and ``retire``, two or more for ``merge``."""
    if (target_count >= 2) if operation == 'merge' else (target_count == 1):
        return
    raise CorrectionRefused('invalid_request', 'merge takes two or more targets; replace or retire one.'
                            if operation == 'merge' else
                            f'{operation} takes exactly one target; merge two or more duplicates.', field='targets')


def require_takeover(operation, new_content, replacement: NamedReplacement | None = None) -> None:
    """What takes over from the targets: new text or a named existing memory for ``replace`` and ``merge``,
    never both, and neither for ``retire``."""
    if operation == 'retire':
        if new_content is not None:
            raise CorrectionRefused('invalid_request',
                                    'retire takes no new_content; replace the memory to give it new text.',
                                    field='new_content')
        if replacement is not None:
            raise CorrectionRefused('invalid_request',
                                    'retire takes no replacement; replace the memory to name the one that takes over.',
                                    field='replacement')
    elif replacement is not None:
        if new_content is not None:
            raise CorrectionRefused('invalid_request', 'Give new_content or replacement, not both: new text, or '
                                    'the existing memory that takes over.', field='replacement')
    elif not (isinstance(new_content, str) and new_content.strip()):
        raise CorrectionRefused('invalid_request', f'{operation} needs new_content, the body that takes over, or '
                                'replacement, an existing memory that does.', field='new_content')


def replacement_content(new_content: str, *, config, held=None) -> str:
    """The body a correction's new text becomes: validated and kept exactly as given, as remember keeps it;
    ``held`` answers whether a stored memory already holds a text, by its memory id."""
    from daecore.memory.records.schema import validate_new_memory_text

    return validate_new_memory_text(new_content, config=config, held=held)


@dataclass(frozen=True)
class CheckedCorrection:
    """A correction that passed every check made before anything is written."""

    target_ids: tuple[str, ...]
    targets: tuple[Any, ...]
    content: str | None
    reason: str
    # The existing memory the caller named to take over, in place of ``content``.
    replacement_id: str | None = None


def check_correction(
    store, operation: Operation, references: Sequence[str], *, new_content: str | None, reason: str,
    citations: tuple = (), replacement: NamedReplacement | None = None,
) -> CheckedCorrection:
    """Every check a correction passes before it reads past its targets; refusals raise
    :class:`CorrectionRefused`.

    The operation's own rules, its reason and citability, each target's
    identity, authority and state, and a replacement, new text or a named
    memory, that is none of the targets. A caller that asks for confirmation runs these before
    asking, and :func:`apply_correction` runs them before anything else.
    """
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.records.contracts import memory_id

    merge = operation == 'merge'
    require_shape(operation, len(references), new_content, replacement)
    require_reason(reason, merge=merge)
    require_citable(operation, citations)

    prepared = prepare_memory_action(
        MemoryActionIntent.MERGE if merge else MemoryActionIntent.SUPERSEDE,
        store=store,
        target_memory_ids=list(references),
        correction_reason=reason,
    )
    if isinstance(prepared, MemoryActionRefusal):
        raise CorrectionRefused(prepared.code, prepared.message, retirement=prepared.retirement, field=prepared.field)
    target_ids = tuple(prepared.target_memory_ids)
    assert prepared.correction_reason is not None

    if replacement is not None:
        return CheckedCorrection(target_ids, prepared.targets, None, prepared.correction_reason,
                                 _named_replacement_id(store, replacement, set(target_ids), merge=merge))
    content = None
    if new_content is not None:
        # Mirror remember's content-addressed id to detect a replacement identical
        # to a target and a fresh mint as opposed to a collapse onto an existing record.
        try:
            content = replacement_content(new_content, config=store.authority_config,
                                          held=lambda key: store.database.get_record(key) is not None)
        except ValueError as exc:
            raise CorrectionRefused('invalid_request', str(exc), field='new_content') from exc
        if memory_id(content) in set(target_ids):
            raise CorrectionRefused('identical_content', (
                'new_content is identical to one of the merge targets. Change it so the consolidated memory is '
                'distinct from every target.' if merge else
                'new_content is identical to the target memory. Change it, or retire the memory instead.'))
    return CheckedCorrection(target_ids, prepared.targets, content, prepared.correction_reason)


def _named_replacement_id(store, replacement: NamedReplacement, target_ids: set[str], *, merge: bool) -> str:
    """The id of the owned memory a caller named to take over, which is none of the targets. Its record is
    read later, once the targets' reviewed state is checked."""
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.reference import resolve_record_reference

    try:
        record_id = resolve_record_reference(store, replacement.id, expected=EvidenceKind.MEMORY,
                                             operation='correction replacement')
    except EvidenceIdentityError as exc:
        raise CorrectionRefused(exc.code, f'replacement.id: {exc}', field='replacement.id') from exc
    if record_id in target_ids:
        raise CorrectionRefused('invalid_request', (
            'replacement names one of the merge targets. The memory that takes over is not a target: leave it out '
            'of targets, and with one target left use replace.' if merge else
            'replacement names the target itself. Name the memory that takes over, or retire the target instead.'),
            field='replacement.id')
    return record_id


def _bind(store, expected: dict[str, str], *, absent=()) -> None:
    """Hand reviewed tokens, and a replacement that must stay absent, to the commit that checks them."""
    from daecore.memory.canonical.retry_outcomes import current_invocation

    invocation = current_invocation(store.database)
    if invocation is None:
        raise RuntimeError('reviewed tool targets require the mutation transaction owner')
    invocation.expect_revisions(expected, absent=absent)


def _reviewed_targets(store, target_ids, values) -> dict[str, str]:
    """The reviewed token of each target by record id, checked now and bound for the commit to check again.

    Short input references resolve once; their tokens are never refreshed.
    The check reads only the targets, before any source lookup or wider read,
    so a stale call is refused as ``memory_changed``, not by whatever a
    slower step meets first.
    """
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.records.revisions import require_exact_revisions
    from daecore.memory.reference import resolve_record_reference

    if not isinstance(values, Mapping):
        return require_exact_revisions(target_ids, values)  # raises the public refusal
    normalized = {}
    for index, (reference, token) in enumerate(values.items()):
        try:
            record_id = resolve_record_reference(store, reference, expected={EvidenceKind.MEMORY, EvidenceKind.IMPORTED},
                                                 operation='reviewed memory change')
        except (EvidenceIdentityError, TypeError) as exc:
            raise MemoryRevisionError('invalid_request', 'A reviewed-state token names an invalid target.',
                                      field=f'targets[{index}].id') from exc
        if record_id in normalized:
            raise MemoryRevisionError('invalid_request', 'Provide each reviewed target exactly once.',
                                      field=f'targets[{index}].id')
        normalized[record_id] = require_revision_token(token, field=f'targets[{index}].memory_revision')
    expected = require_exact_revisions(target_ids, normalized)
    store.require_reviewed(expected)
    _bind(store, expected)
    return expected


def _reviewed_replacement(store, checked: CheckedCorrection, named: NamedReplacement | None):
    """Read the replacement once and bind it as read: new text absent from the store, or the named
    memory reused at its reviewed token. Returns the memory reused, or None, and the token bound for it.

    The read comes before the binding, so a concurrent save cannot become an
    unreviewed reused winner. A memory this correction cannot take over is
    refused before its token is checked, and a reused memory's token is
    checked now, as the targets' are. New text an existing memory already
    holds is refused: reuse is always a named, reviewed choice.
    """
    from daecore.memory.correction import require_reusable_winner
    from daecore.memory.records.contracts import memory_id

    if named is None:
        replacement_id = memory_id(checked.content)
        existing = store.get(replacement_id)
        if existing is None:
            _bind(store, {}, absent=(replacement_id,))
            return None, {}
        require_reusable_winner(existing, target_ids=set(checked.target_ids), activate=True, get_record=store.get)
        raise replacement_exists(replacement_id)
    # A malformed token is refused as such before the replacement is read again.
    token = require_revision_token(named.memory_revision, field='replacement.memory_revision')
    existing = store.get(checked.replacement_id)
    if existing is None:
        raise CorrectionRefused('not_found', f'replacement memory {checked.replacement_id!r} was not found.',
                                field='replacement.id')
    require_reusable_winner(existing, target_ids=set(checked.target_ids), activate=True, get_record=store.get)
    reused = {existing.id: token}
    store.require_reviewed(reused)
    _bind(store, reused)
    return existing, reused


def _check_replacement(store, request: CorrectionRequest, *, source, retired) -> None:
    """Check time and requested citations before a replacement is minted.

    The commit resolves them again under its lock; this cheap pass keeps an
    unusable citation from minting a hidden winner first. ``source`` is the
    prospective body when there is one, and ``retired`` names the records
    this correction is about to retire: they still read current here, so the
    commit's rule is applied to them now rather than after the mint.
    """
    from daecore.memory.citation_resolution import resolve_citation_entries
    from daecore.memory.records.citations import refuse_retired_targets

    with store._locked():
        now = utc_now()
        store.database.require_write_time((*retired, source.id), now)
    if request.citations:
        refuse_retired_targets(resolve_citation_entries(
            request.citations, source_record=source, store=store,
            corpus_resolver=request.corpus_resolver(), now=now,
        ), frozenset(retired))


def _prepare_replacement(store, content, prospective_winner, targets, *, author: MemoryAuthor, now):
    """Retain an existing winner's preimage; stage only a genuinely new body.

    The correction writer owns every change to a retained winner. Calling ordinary
    remember first would change its provenance and history before the snapshot.
    The invocation's absence precondition still refuses a concurrent exact insert.
    """
    from daecore.memory.records.authorship import (
        AUTHORS_CAP,
        AUTHORS_KEY,
        author_chain,
        build_author_entry,
    )
    from daecore.memory.records.remember import RememberDisposition

    if prospective_winner is not None:
        return prospective_winner, False
    remembered = store.remember(
        content, author=author,
        metadata={AUTHORS_KEY: [*author_chain(targets[0]), build_author_entry(
            author, action='authored', now=now,
        )][-AUTHORS_CAP:]},
        _pending_winner_for=targets[0].id,
    )
    return remembered.record, remembered.disposition is RememberDisposition.CREATED


def _resolve_replacement(store, checked: CheckedCorrection, request: CorrectionRequest, reviewed: dict[str, str],
                         named: NamedReplacement | None, *, now):
    """The replacement a checked correction names, and the reviewed revisions that bind it.

    The order is the contract: the targets' reviewed state is checked first,
    then the replacement is read and bound as read, and only then
    are the clock and requested citations judged, the slower lookups.
    """
    from daecore.memory.records.contracts import memory_id

    existing, reused = _reviewed_replacement(store, checked, named)
    content = existing.content if existing is not None else checked.content
    prospective_id = existing.id if existing is not None else memory_id(content)
    source = SimpleNamespace(id=prospective_id, content=content, incarnation_id='0' * 64)
    _check_replacement(store, request, source=source, retired=frozenset(checked.target_ids))
    try:
        # ``created`` binds ownership, so it is true ONLY for a genuinely new
        # record: a revert removing a collapse would remove a bystander.
        winner, created = _prepare_replacement(store, content, existing, checked.targets,
                                              author=request.author, now=now)
    except (MemoryWriteTimeError, CorrectionTargetChangedError):
        raise
    except (MemoryRevisionError, *MEMORY_STORE_ACQUISITION_ERRORS):
        raise
    except (MemoryStoreWriteError, OSError, ValueError) as exc:
        raise CorrectionRefused('correction_failed', str(exc), refused=False) from exc
    return Replacement(winner, created=created, activate=True), {**reviewed, **reused}


def apply_correction(
    store, operation: Operation, references: Sequence[str], request: CorrectionRequest, *,
    new_content: str | None, replacement: NamedReplacement | None = None,
) -> AppliedCorrection:
    """Replace or retire one target, or merge two or more, under one correction.

    ``references`` are the targets as the caller named them, and
    ``request.expected_revisions`` holds the reviewed ``memory_revision`` of
    each, keyed the same way. What takes over is ``new_content``, minted as a
    new memory, or ``replacement``, a memory already saved, which is then
    linked as the targets' replacement like a new one. Refusals raise :class:`CorrectionRefused`;
    citation, clock, changed-target and isolation failures raise their own
    errors for the caller to describe, and revision and store-acquisition
    failures propagate to the invocation that owns the transaction, which rolls
    back any replacement already minted.
    """
    from daecore.memory.correction import merge_records, supersede_record
    from daecore.memory.correction_errors import CorrectionError
    from daecore.memory.records.citations import CitationError

    checked = check_correction(store, operation, references, new_content=new_content, reason=request.reason,
                               citations=request.citations, replacement=replacement)
    merge = operation == 'merge'
    target_ids = list(checked.target_ids)

    # The replace path keys its reviewed revision by the resolved id, a merge by
    # the references as named; both resolve to the same records.
    reviewed = _reviewed_targets(store, target_ids, request.expected_revisions if merge else
                                 {target_ids[0]: request.expected_revisions[references[0]]})
    now = utc_now()
    if operation != 'retire':
        winner, expected = _resolve_replacement(store, checked, request, reviewed, replacement, now=now)
    else:
        winner, expected = None, reviewed

    settled = replace(request, reason=checked.reason, expected_revisions=expected)
    try:
        if merge:
            result = merge_records(store, target_ids, settled, replacement=winner)
        else:
            result = supersede_record(store, target_ids[0], settled, replacement=winner)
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
    'AppliedCorrection', 'CheckedCorrection', 'CorrectionRefused', 'CorrectionRequest', 'NamedReplacement',
    'Operation', 'Replacement', 'apply_correction', 'check_correction', 'replacement_content', 'require_citable',
    'require_reason', 'require_shape', 'require_takeover', 'require_target_count',
]
