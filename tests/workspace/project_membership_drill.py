"""Run one journalled workspace operation with the test launcher's crash boundary."""
import sys
from dataclasses import replace
from pathlib import Path

from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


def main():
    from daecore.cli.entry import main as cli
    from daecore.daemon import operation_hooks
    from daecore.retrieval.workspace_withdrawal import finish_removal
    from daecore.workspace.availability import request_removal
    from daecore.workspace.config_transaction import replace_workspace_if_current
    from daecore.workspace.registry import load_registry

    operation_hooks.install()
    if sys.argv[1] == 'link':
        from daecore.workspace.config_transaction import refresh_registered
        from daecore.workspace.project_membership import local_descriptor, read_projects

        with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
            registry = load_registry()
            entry = registry.workspaces[0]
            target = local_descriptor(entry)
            refresh_registered(entry, target, read_projects(registry).offers(entry, target.remote))
        return
    if sys.argv[1] != 'expiry':
        cli()
        return
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['workspace-lifecycle'], initiator=Initiator.SCHEDULER):
        registered = load_registry().workspaces[0]
        missing = replace(registered, availability='missing', missing_since=1.0)
        assert replace_workspace_if_current(registered, missing)
        removing = request_removal(missing, automatic=True)
        finish_removal(removing, confirm_absence=lambda entry: not Path(entry.root_path).is_dir())


if __name__ == '__main__':
    main()
