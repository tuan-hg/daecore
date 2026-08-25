"""Argparse wiring for the Daecore CLI.

Package facade: the implementation lives in the domain modules
(``visibility``, ``suggest``, ``groups``, ``verbs``, ``builder``,
``dispatch``, ``entry``) and every consumed module-level name from the
pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams — the names the split modules resolve back through the package at
call time: ``build_parser``, ``_dispatch``, ``_build_command_handlers``,
``_maybe_autonomous_forget_sweep``, ``_maybe_capture_drift``, and
``_write_crash_log``. Any other name binds submodule-locally at import
time, so rebinding it here does not reach internal callers — patch the
owning submodule instead.
"""
from __future__ import annotations

# Kept as a package attribute (`parser.sys`): tests reach the interpreter's
# argv through this module (`cli_parser.sys`).
import sys  # noqa: F401

from daecore.cli.parser.builder import build_parser  # noqa: F401
from daecore.cli.parser.dispatch import (  # noqa: F401
    _build_command_handlers,
    _cmd_maintenance,
    _cmd_reports,
    _cmd_store,
    _cmd_verify,
    _designed_bare_screens,
    _disabled_blocked_leaf,
    _dispatch,
    _machine_output_requested,
    _maybe_autonomous_forget_sweep,
    _maybe_capture_drift,
    _refuse_disabled_command,
    _resolve_dispatch_residency,
)
from daecore.cli.parser.entry import (  # noqa: F401
    _debug_enabled,
    _write_crash_log,
    main,
)
from daecore.cli.parser.suggest import (  # noqa: F401
    _render_unknown_choice,
    _SuggestiveParser,
)
from daecore.cli.parser.surface import (  # noqa: F401
    CommandRoute,
    RouteKind,
    command_routes,
    finalize_surface,
    hidden_invocable_routes,
)
from daecore.cli.parser.visibility import (  # noqa: F401
    _GROUP_VISIBILITY,
    _MAINTENANCE_COMMAND_VISIBILITY,
    _MEMORY_COMMAND_VISIBILITY,
    _RECOVERY_DISCLOSURE,
    _REPORTS_COMMAND_VISIBILITY,
    _RUNTIME_COMMAND_VISIBILITY,
    _STORE_COMMAND_VISIBILITY,
    _TOP_LEVEL_VISIBILITY,
    _TRUTHY_ENV,
    _UNSTABLE_JSON_NOTICE,
    _USER_SCOPE_ONLY_COMMANDS,
    _VERIFY_COMMAND_VISIBILITY,
    _WHILE_DISABLED_FLAG,
    CommandSurfaceError,
    DiscoveryKind,
    RecoveryDisclosure,
    VisibilityClass,
    _is_visible,
    _show_dev_commands,
    _unstable_json_help,
    classification_for,
)
from daecore.sentinel.lifecycle import _DISABLED_ALLOWED_COMMANDS  # noqa: F401
