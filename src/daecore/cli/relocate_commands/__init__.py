"""Relocation CLI commands.

Package facade: the implementation lives in ``move`` (the live relocation
sequence), whose consumed module-level names are re-exported here. The
sealed relocation state and the crash-recovery adapter are the daemon's
(``daecore.daemon.relocation_state`` and ``daecore.daemon.relocation_recovery``).

Patching through this namespace is honored for the routed collaborator
seams -- the names the domain modules resolve back through the package at
call time: ``probe_path_safety``, ``copy_relocation_payload``,
``remove_relocation_residual``, ``plan_relocate_home``, ``relocate_home``,
``_relocate_home_fenced``, ``_same_filesystem`` and ``restart_daemon``. Any
other name binds submodule-locally at import time, so rebinding it here does
not reach internal callers -- patch the owning module instead.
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

# Collaborator bindings owned by this namespace: tests patch the first two
# here and the domain modules call them back through the package at call
# time; ``relocation_staging_path`` is a read-only re-export tests use to
# compute expected staging paths.
from daecore.daemon.relocation_state import (  # noqa: F401
    copy_relocation_payload,
    relocation_staging_path,
    remove_relocation_residual,
)
from daecore.storage.database import probe_path_safety  # noqa: F401

__all__ = [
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
