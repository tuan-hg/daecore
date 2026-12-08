"""Every code a tool's refusal or error can carry, with the step that follows it and who takes that step.

One cause has one code in every tool, and every failure says what to do next. This table is the only place a
code's default next step and actor live. A reply built for a code missing here is refused when it is built, so
no tool can return a failure that leaves its caller without a way forward. A failure site may name a more
precise step for its own case; the actor comes from here unless the site knows better.
"""
from __future__ import annotations

from typing import Literal, NamedTuple

Actor = Literal['agent', 'operator']


class NextStep(NamedTuple):
    action: str
    by: Actor


_AGENT: Actor = 'agent'
_OPERATOR: Actor = 'operator'
_RESTART = 'Call again without the cursor to start over.'
_RETRY = 'Retry the identical call shortly.'
_RETRY_THEN_HEALTH = 'Retry the call; if it fails again, run health to see what is unavailable.'
_DOCTOR = 'The operator runs `daecore doctor`; then retry the identical call.'
_QUOTE = ('Quote words that occur exactly once where the error says; only a source_quote, or the quote of a '
          'cited memory, may be dropped instead.')
# Model work that could not run: the error text names the cause and its own recovery.
_MODEL_WORK = 'Retry shortly, once model work is free; if it fails again, run health to see what is unavailable.'

# The step for a failure whose cause only the operator can repair, for a site whose code usually means a
# passing fault the agent retries.
DOCTOR = NextStep(_DOCTOR, _OPERATOR)

_STEPS: dict[str, NextStep] = {
    # One code per cause, shared by every tool.
    'invalid_id': NextStep('Use the id exactly as a read tool returned it.', _AGENT),
    'not_found': NextStep('Nothing you can read here has this id. Check it, and the workspaces it came from, against '
                          'the reply that returned it; if that reply is old, read again for a current id.', _AGENT),
    'stale_id': NextStep('Nothing current has this id: what it named changed since it was read. Run recall again for '
                         'a current id.', _AGENT),
    'ambiguous_id': NextStep('Call again with one of the ids the error names.', _AGENT),
    'target_retired': NextStep('Act on the current memory instead; `retirement` names its replacement when one '
                               'exists.', _AGENT),
    'authority_denied': NextStep('This changes only at its source document; change it there.', _AGENT),
    'memory_changed': NextStep('Read the memory again, then decide again with its new memory_revision.', _AGENT),
    'invalid_request': NextStep('Fix the request as the error says and call again.', _AGENT),
    # Paths and sources.
    'ambiguous_name': NextStep('Call again naming one of the paths the error lists, or narrow the workspaces.', _AGENT),
    'not_indexed': NextStep('The file is no indexed document: browse with the named_file condition finds memories '
                            'naming it, and a memory whose text names it has it watched.', _AGENT),
    'source_disconnected': NextStep('Its source is disconnected: use other evidence, or ask the operator to reconnect '
                                    'the source.', _AGENT),
    # Saving and correcting memory.
    'invalid_model': NextStep('Pass the model as your request or instructions name it, or null when nothing names '
                              'it.', _AGENT),
    'invalid_provenance': NextStep('The operator reconnects the agent: its host sent no producer identity.', _OPERATOR),
    'identical_content': NextStep('Change the new text so it differs from the target, or retire the memory '
                                  'instead.', _AGENT),
    'replacement_exists': NextStep('Inspect the memory that already has this exact wording and name it as '
                                   'replacement with its memory_revision, or change the wording.', _AGENT),
    'current_replacement_required': NextStep('Make the current replacement the error names a target of this '
                                             'correction.', _AGENT),
    'pending_correction_collision': NextStep('Another correction holds this wording until it finishes: call again '
                                             'shortly, or use different wording.', _AGENT),
    'correction_target_changed': NextStep('Inspect the replacement and its history; it cannot be reopened as '
                                          'asked.', _AGENT),
    'memory_retired': NextStep('Review `retirement`: pass readopt with its retirement_revision and a new reason, or '
                               'save different wording.', _AGENT),
    'readoption_ineligible': NextStep('Inspect the memory and its history: save different wording, or correct its '
                                      'current replacement.', _AGENT),
    'correction_history_conflict': NextStep('Ask the operator to inspect the correction history with a full health check.', _OPERATOR),
    'correction_inactive': NextStep('Nothing is left to undo; inspect the memory for its current state.', _AGENT),
    'correction_unrecoverable': NextStep('This correction cannot be undone; make a new correction instead.', _AGENT),
    'correction_has_dependents': NextStep('Later work relies on this correction; make a new correction instead of '
                                          'undoing it.', _AGENT),
    'correction_isolation_unavailable': NextStep(_DOCTOR, _OPERATOR),
    'correction_recovery_pending': NextStep('Retry the identical call; if recovery fails again, the operator runs '
                                            '`daecore doctor`.', _AGENT),
    'correction_failed': NextStep('Retry the identical call once; if it fails again, the operator runs '
                                  '`daecore doctor`.', _OPERATOR),
    'write_not_persisted': NextStep('Retry the identical call once; if it fails again, the operator runs '
                                    '`daecore doctor`.', _OPERATOR),
    'write_time_before_state': NextStep('The operator checks the system clock: it reads earlier than state already '
                                        'saved.', _OPERATOR),
    'memory_store_busy': NextStep('Wait a few seconds, then retry the identical call; if the store stays busy for '
                                  'several minutes, the operator runs `daecore doctor`.', _AGENT),
    'memory_store_lock_failed': NextStep('The operator runs `daecore doctor` and repairs the storage or lock fault; '
                                         'then retry the identical call.', _OPERATOR),
    'memory_recovery_required': NextStep('Retry the identical call after recovery; if it fails again, the operator '
                                         'runs `daecore doctor`.', _OPERATOR),
    'mutation_outcome_unconfirmed': NextStep('Retry the identical call within the hour: it replays the result if '
                                             'the change was saved. After the hour, inspect current state first; '
                                             'if the retry fails again, the operator runs `daecore doctor`.',
                                             _AGENT),
    'publication_unavailable': NextStep('Inspect the current memory state before deciding whether to retry.',
                                        _AGENT),
    'mutation_in_progress': NextStep('The identical call is still running; wait, then retry it.', _AGENT),
    'retry_window_closed': NextStep('Nothing was written: retry the identical call, which now runs as a new '
                                    'action.', _AGENT),
    # Notes and acknowledgments.
    'annotation_capacity': NextStep('Edit one of the notes the error lists, or withdraw one before adding.', _AGENT),
    'annotation_unknown': NextStep('Copy the note\'s note_id from inspect\'s notes.', _AGENT),
    'code_references_not_flagged': NextStep('Inspect the memory with include ["code_references"] for the references '
                                            'flagged now.', _AGENT),
    'code_references_unavailable': NextStep('Retry after the next code scan completes.', _AGENT),
    'code_references_changed': NextStep('Inspect the memory with include ["code_references"] again: a reference '
                                        'returned or disappeared again since you read it.', _AGENT),
    # Citations.
    'citation_edge_unknown': NextStep('Inspect the memory and copy an edge_ id from its citations; one it no '
                                      'longer lists was already removed.', _AGENT),
    'citation_limit': NextStep('Split the call, or remove citations first: a memory holds at most 32.', _AGENT),
    'empty_request': NextStep('Name at least one change: add, remove or edit.', _AGENT),
    'quote_not_found': NextStep(_QUOTE, _AGENT),
    'ambiguous_quote': NextStep(_QUOTE, _AGENT),
    'quote_required': NextStep('Add target_quote: the words the claim rests on, copied as the document writes them; '
                               'if the error says the passage has none, cite its file or a heading instead. To '
                               'renew a citation saved without one, edit it, naming its target again with a '
                               'target_quote.', _AGENT),
    'self_citation': NextStep('Cite other evidence: a memory cannot cite itself.', _AGENT),
    'replacement_cites_target': NextStep('Drop the citation of a memory this correction retires: from this call, '
                                         'or from the existing replacement with update_citations; then correct '
                                         'again.', _AGENT),
    'citation_revert_conflict': NextStep('Make a new correction instead: this undo cannot take back its citations '
                                         'safely.', _AGENT),
    'citation_lookup_failed': NextStep(_RETRY_THEN_HEALTH, _AGENT),
    # Reads.
    'invalid_cursor': NextStep(_RESTART, _AGENT),
    'cursor_stale': NextStep(_RESTART, _AGENT),
    'cursor_expired': NextStep(_RESTART, _AGENT),
    'path_changed': NextStep(_RESTART, _AGENT),
    'scope_changed': NextStep(_RESTART, _AGENT),
    'generation_retired': NextStep(_RESTART, _AGENT),
    'invalid_filter': NextStep('Fix the query condition the error names.', _AGENT),
    'invalid_group': NextStep('Fix the grouping the error names.', _AGENT),
    'group_cardinality': NextStep('Group by fewer or narrower dimensions, or add a condition.', _AGENT),
    'query_too_long': NextStep('Shorten the query.', _AGENT),
    'response_limit': NextStep('Narrow the request so its reply fits.', _AGENT),
    'link_too_large': NextStep('Narrow the walk: fewer kinds or a smaller max_depth.', _AGENT),
    'read_incomplete': NextStep(_RETRY, _AGENT),
    'retrieval_changed': NextStep(_RETRY, _AGENT),
    'activity_changed': NextStep(_RETRY, _AGENT),
    'content_publication_changed': NextStep('Repeat the read to obtain current evidence.', _AGENT),
    'file_checks_unavailable': NextStep('Retry after the next file scan completes.', _AGENT),
    'links_unavailable': NextStep(_RETRY_THEN_HEALTH, _AGENT),
    'labels_unavailable': NextStep(_RETRY_THEN_HEALTH, _AGENT),
    'document_too_large': NextStep('This document view cannot fit in a reply: inspect one of its passages '
                                   'instead.', _AGENT),
    'inspection_unavailable': NextStep(_RETRY_THEN_HEALTH, _AGENT),
    'composition_failed': NextStep('Ask a narrower question so the reply fits.', _AGENT),
    'metadata_unavailable': NextStep(_DOCTOR, _OPERATOR),
    'activity_unavailable': NextStep(_DOCTOR, _OPERATOR),
    'workspace_registry_unavailable': NextStep('The operator restores read access to the workspace registry, or '
                                               'runs `daecore doctor`; then retry the identical call.', _OPERATOR),
    'inspection_invalid': NextStep('The operator runs `daecore doctor`.', _OPERATOR),
    'memory_store_integrity': NextStep('The operator runs `daecore doctor`.', _OPERATOR),
    # Model work that could not run.
    **dict.fromkeys(('gpu_allocation_failed', 'gpu_availability_timeout', 'gpu_capacity_unknown', 'gpu_cooling',
                     'gpu_execution_timeout', 'gpu_memory_insufficient', 'gpu_provider_failed', 'gpu_queue_timeout',
                     'gpu_request_deadline', 'gpu_worker_failed', 'gpu_context_failed', 'gpu_worker_suspect'),
                    NextStep(_MODEL_WORK, _AGENT)),
    # The request screen, before a tool runs.
    'invalid_arguments': NextStep('Correct the named arguments.', _AGENT),
}


class InvalidField(ValueError):
    """A request argument that cannot be used as given. ``field`` names it as the refusal does, such as
    ``targets[1].id`` or ``query.order``."""

    code = 'invalid_request'

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def next_step(code: str) -> NextStep:
    """The default next step for ``code``; a code without one is a failure no caller could act on."""
    try:
        return _STEPS[code]
    except KeyError:
        raise ValueError(f'failure code {code!r} has no recorded next step') from None


def failure_codes() -> frozenset[str]:
    """Every code a tool's failure may carry."""
    return frozenset(_STEPS)


__all__ = ['DOCTOR', 'Actor', 'InvalidField', 'NextStep', 'failure_codes', 'next_step']
