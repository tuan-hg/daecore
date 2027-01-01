"""The problems agents' ``health`` names, each with its next step.

An entry gives its own step or names the Doctor findings that explain it, so no reader is sent to Doctor for
something Doctor never reports. A refusal's reason and fix come from the read gate that refuses instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore.server.notices import tool_notice


@dataclass(frozen=True, slots=True)
class HealthProblem:
    """One problem as an agent reads it."""

    # None takes the words every tool uses for this code, unless the read that met the problem words it.
    message: str | None = None
    # What to do next. None sends the reader to Doctor.
    action: str | None = None
    # What Doctor reports for it, each with its own fix.
    doctor: tuple[str, ...] = ()


HEALTH_PROBLEMS: dict[str, HealthProblem] = {
    'native_memory_sync_failed': HealthProblem(
        'The service could not sync all agent memory.', doctor=('native_memory_sync_failed',)),
    'memory_store_unavailable': HealthProblem(
        doctor=('storage_external_block', 'storage_integrity_failed', 'provider_crashed')),
    'projection_failed': HealthProblem(
        'Some saved memory changes exhausted search-publication retries.', doctor=('memory_projection_pending',)),
    'memory_record_unreadable': HealthProblem(doctor=('memory_record_unreadable',)),
    'index_schema_mismatch': HealthProblem(
        'The index needs rebuilding for the current runtime.', 'Run daecore refresh --all.'),
    'index_missing': HealthProblem('No corpus index is available.', 'Run daecore refresh.'),
    'corpus_index_unavailable': HealthProblem(
        doctor=('retrieval_index_unusable', 'retrieval_index_format_unknown', 'retrieval_generation_missing',
                'provider_crashed')),
    'workspace_registry_unavailable': HealthProblem(
        'The workspace list cannot be used, so tools refuse documents and most searches. Saving a memory still works.',
        doctor=('workspace_registry_unavailable',)),
    'capacity_blocked': HealthProblem(action='Reduce the served population or increase the search cache budget.'),
    'search_timeouts_repeating': HealthProblem(doctor=('search_timeouts_repeating',)),
    # Doctor sees the reranker as it is now, so a pass there does not contradict the failures counted here.
    'rerank_degradation_objective_breached': HealthProblem(
        'Reranking failed more than once in its last 1,000 attempts; those results kept their search order.',
        'If it keeps failing, run daecore doctor, which tests the model.', doctor=('model_functional_probe_failed',)),
    # Its data ships inside the program, and updating the version already installed does not check or replace it.
    'calibration_unavailable': HealthProblem(
        'Adaptive selection is unavailable; recall uses its fallback.',
        'No command repairs this. Installing a newer version replaces the data it needs.'),
    'execution_profile_degraded': HealthProblem(
        'A model provider is marked degraded.', 'Run daecore doctor for the affected provider and repair.',
        doctor=('profile_suspect_degraded', 'profile_state_invalid')),
}


def problem_notice(code: str, *, message: str | None = None, reason=None, count: int | None = None) -> dict:
    """One listed problem as a notice; ``message`` is what the read that met it measured."""
    problem = HEALTH_PROBLEMS[code]
    words = message or problem.message
    notice = tool_notice(code, reason=reason, count=count)
    if words is not None:
        notice['message'] = words
    return {**notice, 'action': problem.action or 'Run daecore doctor.'}


def refusal_notice(refusal) -> dict:
    """A reason tools refuse, as a notice: its code, its reason and the fix to run."""
    fix = refusal.fix
    action = f'Run {fix}.' if fix.startswith('daecore ') else f'{fix[:1].upper()}{fix[1:]}.'
    return {'code': refusal.code, 'message': refusal.reason, 'action': action}


__all__ = ['HEALTH_PROBLEMS', 'HealthProblem', 'problem_notice', 'refusal_notice']
