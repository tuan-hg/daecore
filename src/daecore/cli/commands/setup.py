"""The ``daecore setup`` command.

Corpus policy lives in the global configuration authority
(`~/.daecore/daecore.toml`): workspace stanzas declare sources, convention
discovery covers the rest, and repository-local configuration files are
inert. Install never writes a repository file; the user-facing `init` verb
and its autodetect-scaffold helpers were removed accordingly.
"""
from __future__ import annotations

import sys

from daecore import term


def cmd_setup(args):
    """Route focused setup modes or the complete reviewed setup workflow."""
    from daecore.setup.cli import run
    from daecore.workspace.registry import (
        RegistryRenameRequiredError,
        require_current_registry_name,
    )

    try:
        require_current_registry_name()
    except RegistryRenameRequiredError as exc:
        from daecore import exit_codes

        term.step('fail', 'Setup refused', detail=str(exc), stream=sys.stderr)
        return exit_codes.USAGE
    from daecore.daemon.runtime import launcher_conflict_hint

    if conflict := launcher_conflict_hint():
        term.step('warn', 'Another Daecore launcher is on PATH', detail=conflict, stream=sys.stderr)
    if not args.bootstrap:
        if args.accelerator:
            # Repair hints lead here too; refuse a per-user install before any work.
            from daecore import exit_codes
            from daecore.setup.bootstrap.planning import refuse_user_site_install

            if refuse_user_site_install():
                return exit_codes.FAILED
        return run(args)
    from daecore.cli.commands.models import cmd_models_prepare
    from daecore.cli.commands.retrieval.refresh import cmd_refresh
    from daecore.setup.bootstrap import run_from_args
    from daecore.setup.bootstrap.types import InstallCommands

    commands = InstallCommands(
        prepare_models=cmd_models_prepare, refresh=cmd_refresh,
    )
    return run_from_args(args, commands=commands)
