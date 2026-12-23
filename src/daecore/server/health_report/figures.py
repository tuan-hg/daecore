"""The operator's figures, and the problems this process's own figures show whether or not they were asked for."""
from __future__ import annotations

from daecore import exception_text, read_posture
from daecore.server.health_report.report import Report
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice


def _number(value, convert):
    try:
        return None if value is None else convert(value)
    except (ValueError, TypeError):
        return None


def _ms(value) -> int | None:
    return None if value is None else round(value)


def _percentiles(figures: dict) -> dict:
    return {key: ms for key in ('p50_ms', 'p95_ms') if (ms := _ms(figures.get(key)))}


def _besides(counts: dict, usual) -> dict:
    """The counts other than the usual outcome, which the total already covers."""
    return {key: value for key, value in counts.items() if key not in usual}


def read_figures(report: Report, *, telemetry: bool) -> None:
    """The problems the figures show and, with ``telemetry``, the figures themselves."""
    from daecore.observability.rolling import (
        describe_search_timeouts,
        health_windows,
        search_timeouts,
    )

    windows, capacity = health_windows(), _search_capacity(report)
    if capacity is not None and capacity.state == 'capacity_blocked':
        report.problem('capacity_blocked', message=capacity.notice)
    timeouts = search_timeouts()
    if timeouts['repeating']:
        report.problem('search_timeouts_repeating', message=describe_search_timeouts(timeouts) + '.')
    if windows['rerank_attempts']['objective']['breached']:
        reranker = report.packet['models'].get('reranker')
        if reranker and reranker['state'] == 'ready':
            reranker['state'] = 'recent_degradation'
        report.problem('rerank_degradation_objective_breached')
    if telemetry:
        _add_figures(report, windows, capacity)


def _search_capacity(report: Report):
    from daecore.retrieval.capacity import assess_capacity

    if report.profile is None or not report.profile.exists:
        return None
    return assess_capacity(report.profile.chunk_count, observation=get_context().search_capacity())


def _add_figures(report: Report, windows: dict, capacity) -> None:
    from daecore.observability.rolling import FAULTS
    from daecore.time_utils import calendar, shown_epoch

    packet, profile = report.packet, report.profile
    if capacity is not None:
        packet['capacity'] = _capacity(capacity)
        duration = _ms(_number(profile.last_index_duration_ms, float))
        packet['index'] = {'indexed_at': shown_epoch(profile.indexed_at, calendar()),
                           **({'last_index_duration_ms': duration} if duration else {})}
    if performance := _performance(windows):
        packet['performance'] = performance
    faults = FAULTS.snapshot()
    if faults['count']:
        packet['faults'] = {'by_kind': faults['by_kind'], 'last_at': shown_epoch(faults['last_at'], calendar()),
                            **({} if faults['complete'] else {'complete': False})}
    packet['storage'] = _disk(profile)


def _capacity(capacity) -> dict:
    """What the searcher measured against its cache budget: within it, blocked by it, or not measured yet."""
    from daecore.retrieval.capacity import CAPACITY_BLOCKED

    state = ('blocked' if capacity.state == CAPACITY_BLOCKED
             else 'unmeasured' if capacity.working_set_bytes is None else 'within_budget')
    return {'state': state, 'capacity_bytes': capacity.capacity_bytes,
            **{key: value for key in ('working_set_bytes', 'peak_working_set_bytes')
               if (value := getattr(capacity, key)) is not None},
            **({'budget_misses': capacity.budget_misses} if capacity.budget_misses else {})}


def _stages(stages: dict) -> dict:
    return {name: shown for name, figures in stages.items() if (shown := _percentiles(figures))}


def _hold_group(group: dict) -> dict:
    return {'count': group['count'], **_percentiles(group),
            **({'max_ms': most} if (most := _ms(group['max_ms'])) else {}),
            **({'unmeasured': group['unmeasured']} if group['unmeasured'] else {}),
            **({'by_outcome': other} if (other := _besides(group['by_outcome'], ('completed',))) else {})}


def _calls(calls: dict) -> dict:
    by_tool = {tool: stages for tool, timings in calls['stages_by_tool'].items() if (stages := _stages(timings))}
    return {'count': calls['count'], **_percentiles(calls), 'by_tool': calls['by_tool'],
            **({'by_outcome': other} if (other := _besides(calls['by_outcome'], ('completed',))) else {}),
            **({'stages_by_tool': by_tool} if by_tool else {})}


def _recalls(recalls: dict) -> dict:
    return {'count': recalls['count'], **_percentiles(recalls),
            **({'by_state': other} if (other := _besides(recalls['by_state'], ('served',))) else {}),
            **({'by_selection': other} if (other := _besides(recalls['by_selection'], ('confident',))) else {}),
            **({'stages': stages} if (stages := _stages(recalls['stages'])) else {})}


def _reranks(reranks: dict) -> dict:
    return {'degraded': reranks['degraded'], 'by_outcome': _besides(reranks['by_outcome'], ('served', 'cached'))}


def _writes(writes: dict) -> dict:
    return {'count': writes['count'], 'by_client': writes['by_client']}


def _model_holds(holds: dict) -> dict:
    return {provider: {operation: _hold_group(group) for operation, group in groups.items()}
            for provider, groups in holds['by_execution'].items()}


def _lease_holds(leases: dict) -> dict:
    return {'count': leases['count'], **_percentiles(leases), 'by_operation': leases['by_operation'],
            'longest_ms': {operation: ms for operation, longest in leases['longest_ms'].items() if (ms := _ms(longest))}}


# Each window of this process's calls, the count that says it holds something and how it shows.
_WINDOWS = (('mcp_calls', 'count', _calls), ('recalls', 'count', _recalls), ('rerank_attempts', 'degraded', _reranks),
            ('write_attribution', 'count', _writes), ('background_model_holds', 'count', _model_holds),
            ('store_lease_holds', 'count', _lease_holds))


def _performance(windows: dict) -> dict:
    """This process's call windows, each left out while empty: whole milliseconds, without the window size every
    group repeats, outcomes besides the usual one, and a reranker block only after an attempt degraded."""
    return {name: shown(windows[name]) for name, filled, shown in _WINDOWS if windows[name][filled]}


def recall_returns(report: Report) -> dict | None:
    """How many saved memories recall returned lately; one that cannot be read is named, not a service problem."""
    from daecore.memory.support_reads import recall_summary
    from daecore.request_deadline import ReadBudgetExceeded
    from daecore.time_utils import utc_now

    context = get_context()
    try:
        with context.inspection_store() as store:
            return recall_summary(store, config=context.config(), now=read_posture.content_time(utc_now))
    except (ReadBudgetExceeded, Exception) as exc:  # noqa: BLE001 - the service diagnosis stands on its own
        report.notices.append(tool_notice('recall_returns_unavailable', reason=exception_text.reason(exc)))
        return None


def _disk(profile) -> dict:
    """Free and total bytes of the volume holding the index; unknown stays null."""
    import shutil

    if profile is None:
        return {'free_bytes': None, 'total_bytes': None}
    try:
        disk = shutil.disk_usage(profile.resolved_index_path.parent.resolve())
    except OSError:
        return {'free_bytes': None, 'total_bytes': None}
    return {'free_bytes': disk.free, 'total_bytes': disk.total}


__all__ = ['read_figures', 'recall_returns']
