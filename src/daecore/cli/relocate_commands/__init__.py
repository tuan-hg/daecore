"""Relocation CLI commands.

Package facade: the implementation lives in ``move`` (the live relocation
sequence) and ``recovery`` (the crash-recovery adapter), and every consumed
module-level name from the pre-split module is re-exported here.

Patching through this namespace is honored for the routed collaborator
seams -- the names the domain modules resolve back through the package at
call time: ``probe_path_safety``, ``copy_relocation_payload``,
``remove_relocation_residual``, ``plan_relocate_home``, ``relocate_home``,
``_relocate_home_fenced``, ``_same_filesystem``, ``restart_daemon``, and
``_restore_backup_if_absent``. Any other name binds submodule-locally at
import time, so rebinding it here does not reach internal callers -- patch
the owning submodule instead.
"""
from __future__ import annotations

# Tests patch subprocess.Popen through this namespace; the binding must
# stay importable here.
import subprocess  # noqa: F401

from daecore.cli.relocate_commands.activation import (  # noqa: F401
    ActivationError,
    ActivationPlan,
    apply_activation,
    plan_activation,
    read_activation,
    restore_activation,
)
from daecore.cli.relocate_commands.move import (  # noqa: F401
    _DAEMON_POLL_INTERVAL,
    _DAEMON_STOP_TIMEOUT,
    RELOCATE_SCHEMA_VERSION,
    RelocatePlan,
    RelocateResult,
    _atomic_write_text,
    _backup_path,
    _maintenance_recovery_pending,
    _process_alive,
    _read_daemon_pid,
    _relocate_home_fenced,
    _relocation_identity_config,
    _same_filesystem,
    _send_force_kill,
    _send_terminate,
    _write_retired_marker,
    cmd_relocate_home,
    plan_relocate_home,
    relocate_home,
    restart_daemon,
    stop_daemon,
)
from daecore.cli.relocate_commands.recovery import (  # noqa: F401
    HOME_RELOCATION_RECOVERY_ADAPTER,
    _backup_relocation_target,
    _HomeRelocationRecoveryAdapter,
    _journal_bound_backups,
    _legacy_receipt_matches,
    _reactivate_restored_source,
    _recovery_target_state,
    _relocation_preserved_path,
    _relocation_recovery_artifact,
    _RelocationRecoveryTarget,
    _restore_backup_if_absent,
    _target_payload_is_subset_of_backup,
)

# Collaborator bindings owned by this namespace: tests patch the first two
# here and the domain modules call them back through the package at call
# time; ``relocation_staging_path`` is a read-only re-export tests use to
# compute expected staging paths.
from daecore.cli.relocation_state import (  # noqa: F401
    copy_relocation_payload,
    relocation_staging_path,
    remove_relocation_residual,
)
from daecore.storage.fs_safety import probe_path_safety  # noqa: F401

__all__ = [
    "HOME_RELOCATION_RECOVERY_ADAPTER",
    "RELOCATE_SCHEMA_VERSION",
    "ActivationError",
    "ActivationPlan",
    "RelocatePlan",
    "RelocateResult",
    "cmd_relocate_home",
    "plan_relocate_home",
    "relocate_home",
    "restart_daemon",
    "stop_daemon",
]
