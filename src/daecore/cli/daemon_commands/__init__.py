"""Daemon, lifecycle, status, update, and doctor CLI commands.

Package facade: the implementation lives in the domain modules
(``lifecycle``, ``status``, ``key_cache``, ``serve``, ``services``,
``doctor``) and every consumed module-level name from the pre-split module
is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams — the names the domain modules resolve back through the package at
call time: ``bootstrap_master_key``, ``read_virtualization_ack``,
``_load_config``, ``_load_daemon_config``, ``_daecore_version``,
``_stop_daemon_for_lifecycle``, ``_start_daemon_for_lifecycle``,
``_cmd_serve_with_lifecycle_lease``, ``_check_singleton``,
``_ensure_daemon_store_filesystems``, ``_preflight_warmup``,
``_preflight_embed_warmup``, ``_resolve_idle_timeout``,
``_default_pidfile_path``, ``_start_idle_watcher``, ``_start_lifecycle_watcher``,
``_start_heartbeat``,
``_start_scheduler``, ``_start_reconciler_loop``,
``_start_convergence_executor``, ``_attach_chain_storage``, and
``_doctor_global_config``. Any other name binds submodule-locally at
import time, so rebinding it here does not reach internal callers — patch
the owning submodule instead.
"""
from __future__ import annotations

# Tests target ``daecore.cli.daemon_commands.sys`` (a benign self-rebind)
# and ``daemon_commands.sys.stdout``; the binding must exist here.
import sys  # noqa: F401

# Collaborator bindings owned by this namespace: tests patch them here and
# the domain modules call them back through the package at call time.
# ``derive_project_key`` is re-exported for test imports, never patched.
from daecore.cli.common import (  # noqa: F401
    _load_config,
    _load_daemon_boot_state,
    _load_daemon_config,
)
from daecore.cli.daemon_commands.doctor import (  # noqa: F401
    _DOCTOR_JSON_SCHEMA,
    _doctor_global_config,
    _doctor_tally_text,
    _doctor_workspace_targets,
    _finding_row_label,
    _resolve_doctor_home,
    cmd_doctor,
)
from daecore.cli.daemon_commands.key_cache import (  # noqa: F401
    _PROJECT_KEY_CACHE,
    _ProjectKeyCache,
)
from daecore.cli.daemon_commands.lifecycle import (  # noqa: F401
    _DEGRADED_PROCESS_EXIT_TIMEOUT_SEC,
    _DEGRADED_TCP_DOWN_TIMEOUT_SEC,
    _LIFECYCLE_STATUS,
    DaemonControlResult,
    _drop_stale_pidfile,
    _finish_lifecycle_transition,
    _reconcile_daemon_for_noop,
    _render_lifecycle_results,
    _run_lifecycle_transition,
    _sentinel_held_note,
    _sentinel_transition_expected,
    _start_daemon_for_lifecycle,
    _stop_daemon_for_lifecycle,
    cmd_disable,
    cmd_enable,
)
from daecore.cli.daemon_commands.serve import (  # noqa: F401
    _check_singleton,
    _cmd_serve_with_lifecycle_lease,
    _default_last_seen_path,
    _default_pidfile_path,
    _effective_config_identity,
    _ensure_daemon_store_filesystems,
    _preflight_embed_warmup,
    _preflight_warmup,
    _resolve_idle_timeout,
    _shutdown_daemon_if_lifecycle_fenced,
    _start_heartbeat,
    _start_idle_watcher,
    _start_lifecycle_watcher,
    cmd_serve,
)
from daecore.cli.daemon_commands.services import (  # noqa: F401
    RECONCILER_LOOP_DEFAULT_CADENCE_SEC,
    RECONCILER_STATE_SNAPSHOT_FILENAME,
    _attach_chain_storage,
    _drain_archon_bus_if_pending,
    _replay_scheduler_if_due,
    _resolve_reconciler_cadence,
    _start_convergence_executor,
    _start_reconciler_loop,
    _start_scheduler,
    _write_reconciler_snapshot,
)
from daecore.cli.daemon_commands.status import (  # noqa: F401
    _STATUS_JSON_SCHEMA,
    _daecore_version,
    _fmt_generation,
    _read_served_generation,
    cmd_status,
    cmd_version,
)
from daecore.security.keys import (  # noqa: F401
    bootstrap_master_key,
    derive_project_key,
)
from daecore.setup.fs_probe import read_virtualization_ack  # noqa: F401
