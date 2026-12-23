"""Each model as ``health`` shows it: its name, state and routes, then only what departs from them."""
from __future__ import annotations

from daecore.server.health_report.report import Report
from daecore.server.lifecycle import get_context


def _route(provider: str | None, realization: str | None) -> str | None:
    """A route as one text: its provider, then its realization when one is set."""
    if provider is None:
        return None
    return provider if realization is None else f'{provider} {realization}'


def _departs(configured: tuple, serving: tuple) -> bool:
    """Whether a route's (provider, realization) that served last is not the configured one; an unknown
    realization on the configured provider is no departure."""
    if serving[0] is None:
        return False
    return serving[0] != configured[0] or None not in (serving[1], configured[1]) and serving[1] != configured[1]


def _failure(entry: dict) -> dict:
    """The standing failure, with when it began and when its route last worked."""
    failure = dict(entry['failure'])
    outcome = entry['outcomes'].get(failure['route']) or {}
    latest, success = outcome.get('failure') or {}, outcome.get('success') or {}
    same = (latest.get('provider'), latest.get('code')) == (failure['provider'], failure['code'])
    if same and latest.get('at'):
        failure['at'] = latest['at']
    if success.get('at'):
        failure['last_success_at'] = success['at']
    return failure


def model_view(entry: dict) -> dict:
    """One model: a route that served elsewhere, reduced recall, the standing failure and the recovery follow
    its name, state and routes. `daecore status` keeps every route's latest outcomes and sessions."""
    routes, realizations = entry['configured_routes'], entry['configured_realizations']
    view = {'model': entry['model'], 'state': entry['state'],
            'routes': {role: _route(provider, realizations.get(role)) for role, provider in routes.items()}}
    latest = {role: (provider, entry['serving_realizations'].get(role))
              for role, provider in entry['serving_routes'].items()}
    if serving := {role: _route(*route) for role, route in latest.items()
                   if _departs((routes[role], realizations.get(role)), route)}:
        view['serving'] = serving
    if 'scorer' in entry:
        view['scorer'] = entry['scorer']
    view |= {flag: False for flag in ('semantic_retrieval', 'calibrated_reranking') if entry.get(flag) is False}
    if entry.get('failure'):
        view['failure'] = _failure(entry)
    if recovery := entry.get('recovery'):
        # A retry already due shows as its `next_use` phase, not as a wait of 0 ms.
        view['recovery'] = {key: value for key, value in recovery.items() if key != 'retry_after_ms' or value}
    return view


def read_models(report: Report) -> None:
    """Each model's live state from the shared producer, and the selector when it is not loaded."""
    from daecore.retrieval.prefix_selection import calibration_status
    from daecore.server.model_health import model_states

    models, notices = model_states(get_context().model_serving())
    report.packet['models'].update({group: model_view(entry) for group, entry in models.items()})
    report.notices.extend(notices)
    calibration = calibration_status()
    if calibration['status'] != 'loaded':
        # Shown only while recall uses its fallback; a loaded selector needs no mention.
        report.packet['selector'] = {'state': calibration['status']}
        if calibration.get('reason'):
            report.packet['selector']['reason'] = calibration['reason']
        report.problem('calibration_unavailable')


__all__ = ['model_view', 'read_models']
