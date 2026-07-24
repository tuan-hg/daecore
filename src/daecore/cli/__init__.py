"""Daecore CLI package facade.

The public console-script target remains ``daecore.cli:main``. Command
implementations live in domain modules so new CLI features do not keep
expanding one root module.
"""
# ruff: noqa: F401
from __future__ import annotations

import sys

# Windows cp1252 default stdout chokes on <=, arrows, and em dashes.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass

# Enable ANSI/VT processing on legacy Windows consoles so foreground color
# renders instead of leaking raw escape codes. No-op on modern terminals and
# off Windows; best-effort (never raises). One place, every CLI command.
from daecore import term as _term  # noqa: E402

_term.enable_windows_vt()

from daecore.cli import approval as approval
from daecore.cli import daemon_commands as daemon_commands
from daecore.cli.absorb_commands import cmd_absorb
from daecore.cli.align_commands import cmd_hosts
from daecore.cli.archon_commands import (
    BREACH_ACKNOWLEDGE_SENTENCE,
    cmd_archon_log,
    cmd_breach_acknowledge,
    cmd_breach_status,
    cmd_feedback_list,
    cmd_feedback_submit,
)
from daecore.cli.backup_commands import cmd_backup, cmd_restore
from daecore.cli.common import _load_config
from daecore.cli.context_binding_commands import cmd_context_bind
from daecore.cli.daemon_commands import (
    _check_singleton,
    _daecore_version,
    _default_last_seen_path,
    _default_pidfile_path,
    _preflight_embed_warmup,
    _render_lifecycle_results,
    _resolve_idle_timeout,
    _start_heartbeat,
    _start_idle_watcher,
    cmd_disable,
    cmd_doctor,
    cmd_enable,
    cmd_serve,
    cmd_status,
    cmd_version,
)
from daecore.cli.discover_commands import cmd_discover
from daecore.cli.event_commands import cmd_verify_events
from daecore.cli.forget_commands import cmd_forget, cmd_recover
from daecore.cli.info_commands import cmd_info
from daecore.cli.inspect_commands import cmd_inspect
from daecore.cli.maintenance_commands import (
    cmd_maintenance,
    cmd_maintenance_recover,
    cmd_maintenance_status,
)
from daecore.cli.memory_commands import (
    _memory_store,
    _record_json,
    cmd_brief,
    cmd_correction_revert,
    cmd_maintain,
    cmd_memory,
    cmd_memory_activate,
    cmd_memory_baseline,
    cmd_memory_bootstrap_golden,
    cmd_memory_budget,
    cmd_memory_capture_context,
    cmd_memory_compact,
    cmd_memory_decay,
    cmd_memory_eval,
    cmd_memory_eval_context,
    cmd_memory_export_training,
    cmd_memory_graph,
    cmd_memory_search,
    cmd_memory_sync_native,
    cmd_memory_synthesize,
    cmd_reclassify,
    cmd_remember,
)
from daecore.cli.native_import_commands import (
    cmd_store_import_detach,
    cmd_store_import_list,
)
from daecore.cli.parser import main
from daecore.cli.portable_commands import cmd_export, cmd_import
from daecore.cli.prune_commands import cmd_prune
from daecore.cli.reconcile_commands import cmd_reconcile
from daecore.cli.relocate_commands import cmd_relocate_home
from daecore.cli.restart_commands import (
    cmd_restart,
)
from daecore.cli.retrieval_commands import (
    _format_search_hit,
    _query_variant_pairs,
    _truncate_at_sentence_boundary,
    cmd_explain,
    cmd_observability_reset,
    cmd_oci_report,
    cmd_refresh,
    cmd_routing_report,
    cmd_search,
    cmd_stats,
    cmd_warm,
)
from daecore.cli.setup_commands import (
    _MCP_JSON_SNIPPET,
    _delegated_argv,
    _delegated_subcommand_from_argv,
    cmd_install,
    cmd_setup,
    cmd_uninstall,
)
from daecore.cli.ui_commands import (
    _kill_process_tree,
    _spawn_vite_dev_server,
    _wait_for_port,
    cmd_ui,
)
from daecore.cli.update_commands import (
    cmd_update,
)
from daecore.cli.use_commands import cmd_use
from daecore.cli.verify_commands import (
    cmd_anchor_export,
    cmd_verify_chain,
    cmd_verify_checkpoint,
    cmd_verify_inclusion,
)

__all__ = [
    name
    for name in globals()
    if name == 'main'
    or name.startswith('cmd_')
    or (name.startswith('_') and not name.startswith('__'))
]
