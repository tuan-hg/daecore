"""Preview admission and ordered recovery of workspace configuration journals."""
from __future__ import annotations

from daecore import file_probe
from daecore.workspace.config_transaction import config_transaction_path


def require_settled_configuration() -> None:
    """A preview cannot repair a transaction before describing its impact."""
    from daecore.workspace.reattach import reattach_journal_path

    if file_probe.path_exists(config_transaction_path()) or file_probe.path_exists(reattach_journal_path()):
        raise ValueError('workspace configuration recovery is pending; retry after recovery completes')


def recover_workspace_configuration():
    """A corrupt configuration transaction blocks every later recovery action."""
    from daecore.workspace.config_transaction import recover_config_transaction
    from daecore.workspace.reattach import recover_reattach

    for recover in (recover_config_transaction, recover_reattach):
        outcome = recover()
        if outcome.status == 'corrupt':
            raise ValueError(f'workspace configuration recovery is required: {outcome.detail}')
    return outcome
