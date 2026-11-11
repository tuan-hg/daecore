"""Host activation facts derived from the approved plan and apply results."""
from __future__ import annotations

from typing import Any

from daecore.setup.bootstrap.types import HostActivationReceipt, StepResult
from daecore.setup.hosts import HOST_INTEGRATIONS

_HOST_ACTIVATION_LABELS = {
    integration.key: integration.title for integration in HOST_INTEGRATIONS
}

_HOST_NEW_SESSION_ACTIONS = {
    integration.key: f'start a new {integration.title} session'
    for integration in HOST_INTEGRATIONS
}

def _host_plan_changes_configuration(setup_plan: Any, host_plan: Any) -> bool:
    """Return whether successful apply changes startup-loaded host content."""
    from daecore.setup.merge.types import MergeAction

    changed_actions = {
        MergeAction.CREATE,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.STALE_REFRESH,
    }
    if any(item.merge_plan.action in changed_actions for item in host_plan.items):
        return True
    return bool(
        (setup_plan.options.refresh_templates or setup_plan.options.force)
        and any(
            item.merge_plan.action is MergeAction.CUSTOMIZED
            for item in host_plan.items
        )
    )


def build_receipts(
    setup_plan: Any | None,
    results: list[StepResult],
) -> tuple[HostActivationReceipt, ...]:
    """Build one truthful activation facet per selected setup host.

    The setup plan indicates whether startup-loaded configuration changed; it
    does not indicate whether an external IDE or agent session reloaded it.
    Install has no evidence that an external host session has reloaded it.
    """
    if setup_plan is None:
        return ()
    from daecore.setup.merge.types import MergeAction

    setup_result = next(
        (result for result in results if result.name == 'setup'),
        None,
    )
    receipts: list[HostActivationReceipt] = []
    for host_plan in setup_plan.host_plans:
        if not host_plan.enabled or host_plan.host not in _HOST_ACTIVATION_LABELS:
            continue
        host = host_plan.host
        session_action = _HOST_NEW_SESSION_ACTIONS.get(
            host,
            f'start a new {host} session',
        )
        if setup_result is not None and setup_result.status == 'skipped' and any(
            item.merge_plan.action is MergeAction.AWAITS_HOST_FILE for item in host_plan.items
        ):
            receipts.append(HostActivationReceipt(
                host=host,
                activation='unknown',
                evidence_class='host_files_awaited',
                next_action=(
                    f'start {_HOST_ACTIVATION_LABELS[host]} once, then rerun `daecore setup --host {host}`'
                ),
            ))
            continue
        if setup_result is None or setup_result.status != 'ok':
            customized_preserved = bool(
                setup_result is not None
                and setup_result.status == 'skipped'
                and '--refresh-templates' in setup_result.note
            )
            receipts.append(HostActivationReceipt(
                host=host,
                activation='unknown',
                evidence_class=(
                    'customized_content_preserved'
                    if customized_preserved
                    else 'setup_failed'
                    if setup_result is not None and setup_result.status == 'failed'
                    else 'setup_not_applied'
                ),
                next_action=(
                    f'run `daecore setup --host {host} --refresh-templates`'
                    if customized_preserved
                    else f'rerun `daecore setup --host {host}`'
                ),
            ))
            continue
        if _host_plan_changes_configuration(setup_plan, host_plan):
            receipts.append(HostActivationReceipt(
                host=host,
                activation='restart_required',
                evidence_class='configuration_changed',
                next_action=session_action,
            ))
            continue
        receipts.append(HostActivationReceipt(
            host=host,
            activation='unknown',
            evidence_class='host_session_unobserved',
            next_action=f'{session_action} and verify Daecore tools',
        ))
    return tuple(receipts)
