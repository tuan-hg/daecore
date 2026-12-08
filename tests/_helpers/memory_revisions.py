"""Real read-before-write observations for mutation behavior fixtures."""
from __future__ import annotations

from daecore.memory.records.revisions import REVISION_DIGITS, REVISION_PREFIX, ObservedMemory


def revision_token(fill: str = '0') -> str:
    """A token in the memory_revision format that no read issued: every digit is ``fill``."""
    return REVISION_PREFIX + fill * REVISION_DIGITS


def numbered_revision(index: int) -> str:
    """A token in the memory_revision format that no read issued, distinct for each ``index``."""
    return REVISION_PREFIX + f'{index:0{REVISION_DIGITS}x}'


# A syntactically valid but deliberately nonexistent observation for tests
# whose target itself is invalid or absent. Valid targets always use the store.
ABSENT_REVISION = revision_token()


def observation_fixture(record) -> ObservedMemory:
    """An isolated presentation/scoring fixture, never a canonical write token."""
    return ObservedMemory(record, ABSENT_REVISION)


def reviewed_revisions(store, record_ids, *, winner=None, winner_created=False) -> dict[str, str]:
    """Read the fixture's intended participants; never mint or refresh a write's token.

    Stale-state tests capture this result before their intervening change.
    Missing participants yield no token so the actual mutation must refuse.
    """
    ids = [record_ids] if isinstance(record_ids, str) else list(record_ids or ())
    if winner is not None and not winner_created:
        ids.append(winner.id)
    return {
        record_id: observation.memory_revision
        for record_id in dict.fromkeys(ids)
        if (observation := store.observe(record_id)) is not None
    }


def reviewed_targets(store, record_ids) -> list[dict[str, str]]:
    """``reviewed_revisions`` as correct_memory's `targets`."""
    return [{'id': record_id, 'memory_revision': revision}
            for record_id, revision in reviewed_revisions(store, record_ids).items()]


def tool_revision_arguments(targets, replacement_content=None) -> dict:
    """Explicitly read a tool fixture's state before invoking the real tool.

    Retry and race tests must retain this dictionary across their calls instead
    of reading it again. Invalid-target tests supply an impossible token so
    they still reach the actual target validation, without inventing a record.
    When a readable memory other than a target already holds ``replacement_content``,
    the result names it as correct_memory's `replacement`, and the caller gives no
    `new_content`; a target or a hidden pending replacement is never named, so the
    tool's own refusal of that wording is what the test sees.
    """
    from daecore.evidence_identity import EvidenceIdentityError, EvidenceKind
    from daecore.memory.records.contracts import memory_id
    from daecore.memory.records.schema import validate_memory_content
    from daecore.memory.reference import resolve_record_reference
    from daecore.server.lifecycle import get_context

    store = get_context().memory_store(prepare=False)

    identities = set()

    def token(reference):
        try:
            identity = resolve_record_reference(store, reference, expected={EvidenceKind.MEMORY, EvidenceKind.IMPORTED},
                                                 operation='test fixture read')
        except EvidenceIdentityError:
            return ABSENT_REVISION
        identities.add(identity)
        observed = store.observe(identity)
        return observed.memory_revision if observed is not None else ABSENT_REVISION

    result = ({'memory_revisions': {reference: token(reference) for reference in targets}}
              if isinstance(targets, list | tuple) else {'memory_revision': token(targets)})
    if replacement_content is not None:
        try:
            replacement_id = memory_id(validate_memory_content(replacement_content))
        except (ValueError, TypeError):
            return result  # The production content validator must reject it.
        observed = store.observe(replacement_id)
        if observed is not None and replacement_id not in identities and observed.record.pending_winner_for is None:
            result['replacement'] = {'id': replacement_id, 'memory_revision': observed.memory_revision}
    return result


def correction_arguments(targets, replacement_content=None) -> dict:
    """``tool_revision_arguments`` as correct_memory's `targets`: one reference
    reads one target, a list reads each distinct reference once, in order."""
    read = tool_revision_arguments(targets, replacement_content)
    revisions = read.pop('memory_revisions') if 'memory_revisions' in read else {targets: read.pop('memory_revision')}
    return {'targets': [{'id': reference, 'memory_revision': revision} for reference, revision in revisions.items()],
            **read}
