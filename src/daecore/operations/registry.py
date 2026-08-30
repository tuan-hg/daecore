"""Closed operation registry and entrypoint mappings."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from daecore.operations.contract import (
    Authority,
    AuthorityClaim,
    Effect,
    Idempotency,
    Initiator,
    OperationDescriptor,
    OperationPolicyBinding,
    Posture,
    RecoveryKind,
    ResourceClaim,
)

REGISTRY_SCHEMA_VERSION = 1


def _op(prefix: str, name: str) -> str:
    return f"daecore.{prefix}.{name.replace(' ', '.').replace('-', '_')}"


# The live refresh operation and its automatic offline-escalation sibling. A
# resource-heavy refresh that a residency decision rules `offline-required` is
# admitted under this offline type instead of the live one, so it binds the
# exclusive maintenance fence. The live type stays canonical for the CLI entry
# point (`operation_type_for_cli` returns it); the offline type is reachable
# only through the residency rewrite at the dispatch seam.
REFRESH_OPERATION_TYPE = _op("cli", "refresh")
REFRESH_OFFLINE_OPERATION_TYPE = f"{REFRESH_OPERATION_TYPE}.offline"


_CLI_PATHS = (
    "store prune", "store export", "store import archive",
    "store backup", "store restore",
    "store relocate",
    "reports stats", "reports audit", "reports monitoring",
    "reports ingestion", "reports telemetry",
    "reports inspect", "reports explain",
    "models prepare",
    "verify events", "verify chain", "verify inclusion", "verify checkpoint",
    "verify anchor",
    "sync", "refresh", "absorb", "forget",
    "setup", "install", "uninstall", "disable", "version", "update",
    "restart", "enable", "status", "doctor", "serve", "_drift-plan",
    "maintenance status", "maintenance recover",
    "search", "remember", "memory search",
    "memory tier",
    "memory map",
    "memory reclassify", "memory revert-correction",
)

_DYNAMIC_SUFFIXES: Mapping[str, tuple[str, ...]] = {
    "store relocate": ("preview", "apply"),
    "memory reclassify": ("preview", "apply"),
    "doctor": ("standard", "deep", "fix"),
    "maintenance recover": ("preview", "apply"),
    "uninstall": ("preview", "host", "system"),
    # Telemetry views read the query log; `--reset` truncates it.
    "reports telemetry": ("view", "reset"),
    "sync": (
        "manual", "auto", "off", "status",
        "connect.preview", "connect.apply",
        "disconnect.preview", "disconnect.apply",
    ),
    # One leaf, three authorities: scheduling seals a pending erasure,
    # status is a pure journal read, and undo cancels a pending request.
    # Due execution never runs under these types; it is the registered
    # `due-forget-sweep` background operation.
    "forget": ("schedule", "status", "undo"),
}


def _cli_types(path: str) -> tuple[str, ...]:
    base = _op("cli", path)
    suffixes = _DYNAMIC_SUFFIXES.get(path)
    if suffixes is not None:
        return tuple(f"{base}.{suffix}" for suffix in suffixes)
    # `refresh` carries an extra offline sibling for automatic resource
    # escalation. The live type stays first so `operation_type_for_cli`
    # (which returns `known[0]`) and every existing caller keep resolving it.
    if path == "refresh":
        return (base, REFRESH_OFFLINE_OPERATION_TYPE)
    return (base,)


CLI_ENTRYPOINT_OPERATION_TYPES: Mapping[str, tuple[str, ...]] = {
    path: _cli_types(path) for path in _CLI_PATHS
}

MCP_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    name: _op("mcp", name)
    for name in (
        "annotate_memory", "health", "inspect_memory", "merge_memories",
        "recall", "recall_history", "recall_timeline",
        "refresh_archive", "remember", "revert_correction",
        "supersede_memory",
    )
}

BACKGROUND_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    name: _op("background", name)
    for name in (
        "daemon-scheduler", "package-convergence", "assurance-monitor",
        "automatic-index-build", "due-forget-sweep",
        "mcp-tool-execution", "live-reindex-watcher", "native-memory-sync",
        "projection-outbox", "cli-activation-drift-capture",
        "release-notice", "artifact-prune", "memory-store-initialize",
        # Delivery settlement arrives over the daemon's own transport, not
        # as a tool: the relay acknowledges a receipt the host never saw.
        # It writes the canonical store, so it is an admitted operation in
        # its own right rather than borrowing a tool's scope.
        "delivery-receipt-ack", "delivery-receipt-drain",
    )
}

HTTP_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    "/admin/replace": _op("http", "admin replace"),
    "/admin/maintenance/quiesce": _op("http", "maintenance quiesce"),
    "/admin/maintenance/reopen": _op("http", "maintenance reopen"),
    "/health": _op("http", "health"),
    # Authenticated attachment boundary: lease control mutates the in-memory
    # registry that owns the daemon's demand lifetime; the readiness wait is
    # a pure observation of the shared readiness state.
    "/attach": _op("http", "attach acquire"),
    "/attach/renew": _op("http", "attach renew"),
    "/attach/release": _op("http", "attach release"),
    "/attach/ready": _op("http", "attach ready"),
}

INTERNAL_OPERATION_TYPES: Mapping[str, str] = {
    "assurance-repair-admission": _op("internal", "assurance repair admission"),
    "canonical-store-mutation": _op("internal", "canonical store mutation"),
    "configuration-mutation": _op("internal", "configuration mutation"),
    "host-configuration-mutation": _op("internal", "host configuration mutation"),
    "execution-profile-transition": _op(
        "internal", "execution profile transition",
    ),
    "key-material-provision": _op("internal", "key material provision"),
    "key-material-management": _op("internal", "key material management"),
    "recovery-checkpoint-create": _op("internal", "recovery checkpoint create"),
    "recovery-checkpoint-verify": _op("internal", "recovery checkpoint verify"),
}

_REPAIR_RECIPE_IDS = (
    "runtime.current-pointer.repair",
    "daemon.pidfile.recover",
    "daemon.stale-runtime.replace",
    "host.sentinel-orphans.repair",
    "host.templates.refresh",
    "models.prepare",
    "models.accelerator.promote",
    "storage.plaintext-residue.purge",
    "monitoring.breach.acknowledge",
)

REPAIR_OPERATION_TYPES: Mapping[str, str] = {
    recipe_id: _op("repair", recipe_id) for recipe_id in _REPAIR_RECIPE_IDS
}


def _claims(*pairs: tuple[Authority, Effect]) -> tuple[AuthorityClaim, ...]:
    return tuple(AuthorityClaim(authority, effect) for authority, effect in pairs)


_READ_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
)
_STORE_WRITE_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.MUTATE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
)
_INDEX_WRITE_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
)

_REPAIR_AUTHORITY: Mapping[str, tuple[AuthorityClaim, ...]] = {
    "runtime.current-pointer.repair": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.RUNTIME, Effect.REPLACE),
    ),
    "daemon.pidfile.recover": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONTROL_PLANE, Effect.MUTATE),
    ),
    # Stops the proven stale listener; demand-start owns the relaunch from
    # `runtime/current`. Process replacement remains a RUNTIME effect even
    # though this recipe does not move the runtime pointer. The
    # CANONICAL_STORE mutation is the repair engine's ledger commit.
    "daemon.stale-runtime.replace": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONTROL_PLANE, Effect.MUTATE),
        (Authority.RUNTIME, Effect.REPLACE),
    ),
    "host.sentinel-orphans.repair": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.HOST_INTEGRATION, Effect.DESTROY),
    ),
    "host.templates.refresh": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
    ),
    "models.prepare": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.RUNTIME, Effect.MUTATE),
    ),
    "models.accelerator.promote": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONTROL_PLANE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.INDEX_GENERATION, Effect.REPLACE),
        (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        (Authority.RUNTIME, Effect.REPLACE),
        (Authority.KEY_MATERIAL, Effect.OBSERVE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
    ),
    "storage.plaintext-residue.purge": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
    ),
    "monitoring.breach.acknowledge": _claims(
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.CONTROL_PLANE, Effect.MUTATE),
    ),
}

_REPAIR_RESOURCE_CLASS: Mapping[str, str] = {
    "runtime.current-pointer.repair": "light",
    "daemon.pidfile.recover": "light",
    "daemon.stale-runtime.replace": "light",
    "host.sentinel-orphans.repair": "heavy-io",
    "host.templates.refresh": "heavy-io",
    "models.prepare": "model-heavy",
    "models.accelerator.promote": "model-heavy",
    "storage.plaintext-residue.purge": "heavy-io",
    "monitoring.breach.acknowledge": "light",
}
_OFFLINE_REPLACE_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.REPLACE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
    (Authority.KEY_MATERIAL, Effect.MUTATE),
    (Authority.CONTROL_PLANE, Effect.MUTATE),
)

_CliSpec = Mapping[str, Any]

_READ: _CliSpec = {"claims": _READ_CLAIMS, "idempotency": Idempotency.READ_ONLY}
_STORE_WRITE: _CliSpec = {"claims": _STORE_WRITE_CLAIMS}
_SAFE_OBSERVE: _CliSpec = {
    "claims": _claims((Authority.CONTROL_PLANE, Effect.OBSERVE)),
    "safe": True,
    "idempotency": Idempotency.READ_ONLY,
}
_SAFE_CONTROL_MUTATE: _CliSpec = {
    "claims": _claims((Authority.CONTROL_PLANE, Effect.MUTATE)),
    "safe": True,
}
_CONTROL_WRITE: _CliSpec = {
    "claims": _claims((Authority.CONTROL_PLANE, Effect.MUTATE)),
}
_HOST_WRITE: _CliSpec = {
    "claims": _claims(
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
    ),
}
_RUNTIME_REPLACE: _CliSpec = {
    "claims": _claims(
        (Authority.CONTROL_PLANE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.RUNTIME, Effect.REPLACE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
    ),
    "recovery": RecoveryKind.RETRY_FROM_START,
    "resource": "heavy-io",
}
_UPDATE_REPLACE: _CliSpec = {
    "claims": _claims(
        (Authority.CONTROL_PLANE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.MUTATE),
        (Authority.RUNTIME, Effect.REPLACE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.INDEX_GENERATION, Effect.REPLACE),
        (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        (Authority.KEY_MATERIAL, Effect.OBSERVE),
    ),
    "recovery": RecoveryKind.JOURNAL_LED,
    "recovery_owner": "daemon.activation",
    "resource": "heavy-io",
}
def _offline_spec(
    owner: str,
    claims: tuple[AuthorityClaim, ...] = _OFFLINE_REPLACE_CLAIMS,
    resource: str = "heavy-io",
) -> _CliSpec:
    return {
        "claims": claims,
        "posture": Posture.OFFLINE,
        "recovery": RecoveryKind.JOURNAL_LED,
        "recovery_owner": owner,
        "resource": resource,
    }


# Offline refresh mirrors the live refresh authority (observe config + store,
# replace the index generation, destroy superseded recovery artifacts) and adds
# control-plane mutation for the fenced reopen. It does NOT replace the store or
# touch key material, so it stays narrower than the default offline claim set.
_REFRESH_OFFLINE_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.MUTATE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
    (Authority.CONTROL_PLANE, Effect.MUTATE),
    (Authority.RUNTIME, Effect.REPLACE),
)


def _checked_cli_authority(
    table: dict[str, Mapping[str, Any]],
) -> Mapping[str, Mapping[str, Any]]:
    # Authority is granted per verb, never inherited from a name pattern:
    # every registered CLI path needs its own table entry, and a path with
    # dynamic variants must name each variant explicitly so a new suffix
    # cannot silently adopt an existing grant.
    if set(table) != set(_CLI_PATHS):
        missing = set(_CLI_PATHS) - set(table)
        extra = set(table) - set(_CLI_PATHS)
        raise RuntimeError(
            "CLI authority table must cover exactly the registered CLI paths"
            f" (missing: {sorted(missing)}, unregistered: {sorted(extra)})"
        )
    for path, entry in table.items():
        suffixes = _DYNAMIC_SUFFIXES.get(path)
        if suffixes is None:
            if "claims" not in entry:
                raise RuntimeError(f"CLI path needs one authority spec: {path}")
        elif "claims" in entry or set(entry) != set(suffixes):
            raise RuntimeError(
                f"CLI path must declare authority for each variant: {path}"
            )
    return table


_CLI_AUTHORITY: Mapping[str, Mapping[str, Any]] = _checked_cli_authority({
    # Safe control-plane surfaces: admissible while maintenance is fenced.
    "version": _SAFE_OBSERVE,
    "status": _SAFE_OBSERVE,
    "maintenance status": _SAFE_OBSERVE,
    "disable": _SAFE_CONTROL_MUTATE,
    "serve": _SAFE_CONTROL_MUTATE,
    "sync": {
        "manual": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
            "resource": "model-heavy",
        },
        "auto": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.RUNTIME, Effect.REPLACE),
            ),
            "resource": "model-heavy",
        },
        "off": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.RUNTIME, Effect.REPLACE),
            ),
            "safe": True,
        },
        "status": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CONTROL_PLANE, Effect.OBSERVE),
            ),
            "safe": True,
            "idempotency": Idempotency.READ_ONLY,
        },
        "connect.preview": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
            ),
            "idempotency": Idempotency.READ_ONLY,
        },
        "connect.apply": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
            ),
        },
        "disconnect.preview": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
            ),
            "idempotency": Idempotency.READ_ONLY,
        },
        "disconnect.apply": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
            ),
        },
    },
    "maintenance recover": {
        "preview": _SAFE_CONTROL_MUTATE,
        "apply": _SAFE_CONTROL_MUTATE,
    },
    # Control-plane writers.
    "enable": _CONTROL_WRITE,
    # Read-only surfaces.
    "store export": _READ,
    "reports stats": _READ,
    "reports audit": _READ,
    "reports monitoring": _READ,
    "reports ingestion": _READ,
    "reports inspect": _READ,
    "reports explain": _READ,
    # Not read-only despite their reporting/runtime framing: backup seals a
    # recovery artifact and appends its assurance receipt, telemetry reset
    # truncates the durable local query log, and model preparation
    # materializes bundle bytes.
    "store backup": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            (Authority.KEY_MATERIAL, Effect.OBSERVE),
        ),
    },
    "reports telemetry": {
        "view": _READ,
        "reset": {"claims": _claims((Authority.CONTROL_PLANE, Effect.MUTATE))},
    },
    "models prepare": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.RUNTIME, Effect.MUTATE),
        ),
    },
    "verify events": _READ,
    "verify chain": _READ,
    "verify inclusion": _READ,
    "verify checkpoint": _READ,
    "verify anchor": _READ,
    "search": _READ,
    "memory search": _READ,
    "memory map": _READ,
    # Live canonical-store writers.
    "remember": _STORE_WRITE,
    # The hidden tier recovery action appends a typed event when mode changes
    # and rematerializes one record; it writes the canonical store only.
    "memory tier": _STORE_WRITE,
    "memory revert-correction": _STORE_WRITE,
    # Store maintenance verbs that touch recovery artifacts. Pruning deletes
    # superseded generations and crash orphans: recovery-artifact destruction
    # is the command's entire purpose, alongside the store-side expiry sweep.
    "store prune": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
    },
    # Final erasure. Scheduling resolves the approved impact (a store read) and
    # writes encrypted request state; undo mutates only that authority.
    # Neither deletes anything — canonical deletion belongs exclusively to
    # the admitted `due-forget-sweep` background operation after the fixed
    # delay. Status is encrypted request observation and stays available
    # while maintenance is fenced.
    "forget": {
        "schedule": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
            ),
        },
        "status": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
            ),
            "safe": True,
            "idempotency": Idempotency.READ_ONLY,
        },
        "undo": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
            ),
        },
    },
    # Index writers. The post-refresh hygiene sweep reclaims superseded
    # index generations and crash-orphaned staging artifacts, so refresh
    # must carry the recovery-artifact destroy claim the janitor enforces.
    "refresh": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
        "resource": "model-heavy",
        "additional_initiators": (Initiator.INTERNAL,),
    },
    "absorb": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
        ),
        "resource": "model-heavy",
    },
    "_drift-plan": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
        ),
    },
    # Host and configuration writers. `install --confirm-detected` imports
    # detected native memories into the canonical store as part of first-run
    # provisioning, so its descriptor carries the store-mutation claim
    # beyond the host wiring.
    "setup": _HOST_WRITE,
    "install": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
        ),
    },
    # Runtime replacement.
    "update": _UPDATE_REPLACE,
    "restart": _RUNTIME_REPLACE,
    # Uninstall splits by blast radius: a dry run is read-only, a scoped run
    # unwires host integration on the live lane, and full-system removal is
    # an OFFLINE destructive operation that binds the exclusive admission
    # lease before its committed destructive window.
    "uninstall": {
        "preview": _READ,
        "host": {
            "claims": _claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
            ),
            "recovery": RecoveryKind.RETRY_FROM_START,
        },
        "system": _offline_spec(
            "uninstall",
            claims=_claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.DESTROY),
                (Authority.CANONICAL_STORE, Effect.DESTROY),
                (Authority.INDEX_GENERATION, Effect.DESTROY),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.RUNTIME, Effect.DESTROY),
                (Authority.KEY_MATERIAL, Effect.DESTROY),
                (Authority.HOST_INTEGRATION, Effect.DESTROY),
            ),
        ),
    },
    "doctor": {
        "standard": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.OBSERVE),
                (Authority.RUNTIME, Effect.OBSERVE),
                (Authority.HOST_INTEGRATION, Effect.OBSERVE),
            ),
        },
        "deep": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.OBSERVE),
                (Authority.RUNTIME, Effect.OBSERVE),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
                (Authority.HOST_INTEGRATION, Effect.OBSERVE),
            ),
            "posture": Posture.RESTRICTED_READ,
            "resource": "heavy-io",
        },
        "fix": {
            "claims": _claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.REPLACE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RUNTIME, Effect.REPLACE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
            ),
        },
    },
    # Offline fenced operations.
    "store import archive": _offline_spec("store import archive"),
    "store restore": _offline_spec("store restore", resource="model-heavy"),
    "store relocate": {
        "preview": _READ,
        "apply": _offline_spec(
            "store relocate",
            claims=_claims(
                (Authority.CONFIGURATION, Effect.REPLACE),
                (Authority.CANONICAL_STORE, Effect.REPLACE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RUNTIME, Effect.MUTATE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
                (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
        ),
    },
    "memory reclassify": {
        "preview": _READ,
        "apply": _offline_spec("memory reclassify", resource="model-heavy"),
    },
})


def _descriptor(
    operation_type: str,
    *,
    initiator: Initiator,
    claims: tuple[AuthorityClaim, ...],
    posture: Posture = Posture.LIVE,
    safe: bool = False,
    recovery: RecoveryKind = RecoveryKind.NONE,
    recovery_owner: str | None = None,
    resource: str = "light",
    idempotency: Idempotency = Idempotency.IDEMPOTENT,
    additional_initiators: tuple[Initiator, ...] = (),
) -> OperationDescriptor:
    initiators = {initiator, *additional_initiators}
    if posture is Posture.OFFLINE:
        initiators.update({Initiator.INTERNAL, Initiator.RECOVERY})
    lock_plan = (
        ("maintenance-fence", "generation-lease", "store-access", "transaction")
        if posture is Posture.OFFLINE
        else ("operation-admission-exclusive",)
        if posture is Posture.RESTRICTED_READ
        else ("operation-admission-shared",)
        if not safe
        else ()
    )
    return OperationDescriptor(
        operation_type=operation_type,
        initiators=frozenset(initiators),
        authorities=claims,
        minimum_posture=posture,
        resource_claim=ResourceClaim(
            profile=resource,
            io_class="heavy" if resource in {"heavy-io", "model-heavy"} else "light",
        ),
        lock_plan=lock_plan,
        deadline_sec=None,
        cancellation=(
            "journal commit point"
            if posture is Posture.OFFLINE
            else "request boundary"
        ),
        idempotency=idempotency,
        recovery_contract=recovery,
        recovery_owner=recovery_owner,
        safe_during_maintenance=safe,
    )


def _cli_descriptor(path: str, operation_type: str) -> OperationDescriptor:
    if operation_type == REFRESH_OFFLINE_OPERATION_TYPE:
        # Built outside `_CLI_AUTHORITY` so the live refresh keeps its single
        # flat spec while the offline sibling gets the fenced, journal-led
        # descriptor (model-heavy, exclusive maintenance posture).
        return _descriptor(
            operation_type,
            initiator=Initiator.CLI,
            **_offline_spec(
                "refresh",
                claims=_REFRESH_OFFLINE_CLAIMS,
                resource="model-heavy",
            ),
        )
    spec = _CLI_AUTHORITY[path]
    if "claims" not in spec:
        base = _op("cli", path)
        prefix = f"{base}."
        if not operation_type.startswith(prefix):
            raise RuntimeError(
                f"operation {operation_type!r} is not a variant of {base!r}"
            )
        spec = spec[operation_type.removeprefix(prefix)]
    return _descriptor(operation_type, initiator=Initiator.CLI, **spec)


def _build_registry() -> dict[str, OperationDescriptor]:
    descriptors: dict[str, OperationDescriptor] = {}
    for path, operation_types in CLI_ENTRYPOINT_OPERATION_TYPES.items():
        for operation_type in operation_types:
            descriptors[operation_type] = _cli_descriptor(path, operation_type)

    for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items():
        safe = name == "health"
        if safe:
            claims = _claims((Authority.CONTROL_PLANE, Effect.OBSERVE))
        elif name in {
            "inspect_memory",
            # The relevance and continuity reads observe the store and index;
            # they mutate nothing. Delivery evidence is committed only at the
            # separate private acknowledgement boundary, never by the read.
            "recall",
            "recall_history",
            "recall_timeline",
        }:
            claims = _READ_CLAIMS
        elif name == "refresh_archive":
            claims = _INDEX_WRITE_CLAIMS
        else:
            claims = _STORE_WRITE_CLAIMS
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.MCP,
            claims=claims,
            safe=safe,
            idempotency=(
                Idempotency.READ_ONLY
                if name in {"health", "inspect_memory"}
                # Public MCP calls do not accept a caller-stable invocation
                # key or persist an atomic result ledger. The relay therefore
                # never replays an ambiguous tools/call, even when the
                # underlying mutation has content-derived identity. The
                # relevance reads stay here despite observing nothing: each
                # issues a bounded delivery-receipt capability, so a blind
                # replay would allocate a second one.
                else Idempotency.NON_REPLAYABLE
            ),
        )

    background_index = {"automatic-index-build", "live-reindex-watcher", "projection-outbox"}
    background_store = {
        "due-forget-sweep",
        "native-memory-sync",
        "package-convergence",
        "memory-store-initialize",
        "delivery-receipt-ack",
        "delivery-receipt-drain",
    }
    for name, operation_type in BACKGROUND_ENTRYPOINT_OPERATION_TYPES.items():
        initiator = (
            Initiator.WATCHER if "watcher" in name or name == "native-memory-sync"
            else Initiator.CONVERGENCE if "convergence" in name
            else Initiator.SCHEDULER
        )
        claims = (
            _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
            )
            if name == "assurance-monitor"
            else _claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.OBSERVE),
            )
            if name == "cli-activation-drift-capture"
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
                (Authority.INDEX_GENERATION, Effect.OBSERVE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            )
            if name == "package-convergence"
            else
            _claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.OBSERVE),
            )
            if name == "daemon-scheduler"
            else _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
            )
            if name == "release-notice"
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            )
            if name == "artifact-prune"
            # The erasure executor: reads the encrypted request authority, commits the
            # permanent erasure markers, and deletes canonical rows plus their
            # projection obligations. It writes no recovery artifact — a
            # completed erasure deliberately has none.
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            )
            if name == "due-forget-sweep"
            else
            _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
            )
            if name == "projection-outbox"
            else _INDEX_WRITE_CLAIMS if name in background_index
            else _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
            ) if name == "native-memory-sync"
            else _STORE_WRITE_CLAIMS if name in background_store
            else _READ_CLAIMS
        )
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=initiator,
            claims=claims,
            # The receipt drain is a step *of* maintenance, not work maintenance
            # displaces: the quiesce handler calls it after admission closes so
            # that no token minted under the pre-maintenance store can be
            # credited against the post-maintenance one. Refusing it on the
            # fence would leave the epoch un-advanced, which is the state it
            # exists to prevent. `/admin/maintenance/quiesce` is safe for the
            # same reason.
            safe=name == "delivery-receipt-drain",
        )

    for path, operation_type in HTTP_ENTRYPOINT_OPERATION_TYPES.items():
        if path in {"/health", "/attach/ready"}:
            # Pure observations: the health snapshot and the readiness wait.
            claims = _claims((Authority.CONTROL_PLANE, Effect.OBSERVE))
            safe = path == "/health"
        elif path in {"/attach", "/attach/renew", "/attach/release", "/admin/replace"}:
            # Lease control and lifecycle transitions mutate control-plane
            # state only; the maintenance fence refuses /attach* through the
            # ordinary admission middleware.
            claims = _claims((Authority.CONTROL_PLANE, Effect.MUTATE))
            safe = False
        elif path in {"/admin/maintenance/quiesce", "/admin/maintenance/reopen"}:
            claims = _claims((Authority.CONTROL_PLANE, Effect.MUTATE))
            safe = True
        else:
            raise RuntimeError(f"unclassified HTTP operation path: {path}")
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.HTTP,
            claims=claims,
            safe=safe,
            idempotency=Idempotency.IDEMPOTENT,
        )
    descriptors[INTERNAL_OPERATION_TYPES["canonical-store-mutation"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
        claims=_STORE_WRITE_CLAIMS,
    )
    descriptors[INTERNAL_OPERATION_TYPES["assurance-repair-admission"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["assurance-repair-admission"],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.CONTROL_PLANE, Effect.MUTATE),
        ),
        idempotency=Idempotency.KEYED,
    )
    descriptors[INTERNAL_OPERATION_TYPES["key-material-provision"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["key-material-provision"],
        initiator=Initiator.INTERNAL,
        claims=_claims((Authority.KEY_MATERIAL, Effect.MUTATE)),
    )
    descriptors[INTERNAL_OPERATION_TYPES["key-material-management"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["key-material-management"],
        initiator=Initiator.INTERNAL,
        claims=_claims((Authority.KEY_MATERIAL, Effect.DESTROY)),
    )
    descriptors[INTERNAL_OPERATION_TYPES["recovery-checkpoint-create"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["recovery-checkpoint-create"],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            (Authority.KEY_MATERIAL, Effect.OBSERVE),
        ),
        recovery=RecoveryKind.CHECKPOINT_RESUME,
        recovery_owner="backup.checkpoint.engine",
        resource="heavy-io",
        idempotency=Idempotency.KEYED,
    )
    descriptors[INTERNAL_OPERATION_TYPES["recovery-checkpoint-verify"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["recovery-checkpoint-verify"],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.OBSERVE),
            (Authority.KEY_MATERIAL, Effect.OBSERVE),
        ),
        recovery=RecoveryKind.RETRY_FROM_START,
        recovery_owner="backup.checkpoint.verify",
        resource="heavy-io",
        idempotency=Idempotency.KEYED,
    )
    descriptors[INTERNAL_OPERATION_TYPES["configuration-mutation"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["configuration-mutation"],
        initiator=Initiator.INTERNAL,
        claims=_claims((Authority.CONFIGURATION, Effect.MUTATE)),
    )
    descriptors[
        INTERNAL_OPERATION_TYPES["host-configuration-mutation"]
    ] = _descriptor(
        INTERNAL_OPERATION_TYPES["host-configuration-mutation"],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
        ),
    )
    descriptors[
        INTERNAL_OPERATION_TYPES["execution-profile-transition"]
    ] = _descriptor(
        INTERNAL_OPERATION_TYPES["execution-profile-transition"],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.CONTROL_PLANE, Effect.MUTATE),
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
            (Authority.RUNTIME, Effect.REPLACE),
        ),
        recovery=RecoveryKind.JOURNAL_LED,
        recovery_owner="daemon.activation",
        resource="heavy-io",
        idempotency=Idempotency.KEYED,
    )
    for recipe_id, operation_type in REPAIR_OPERATION_TYPES.items():
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.INTERNAL,
            claims=_REPAIR_AUTHORITY[recipe_id],
            recovery=RecoveryKind.CHECKPOINT_RESUME,
            recovery_owner="assurance.repair-engine",
            resource=_REPAIR_RESOURCE_CLASS[recipe_id],
            idempotency=Idempotency.KEYED,
        )
    return descriptors


OPERATION_REGISTRY: Mapping[str, OperationDescriptor] = _build_registry()


@dataclass(frozen=True, slots=True)
class WhileDisabledRule:
    """What one operation may still do while a lifecycle sentinel fences Daecore.

    ``permitted_claims`` is a ceiling on effect, not a restatement of it:
    registry construction refuses a rule whose live descriptor claims more, so
    widening an operation's authority closes its exemption instead of silently
    widening the kill switch. ``dry_run_only`` admits the planning half of an
    operation whose execution half stays fenced. ``active_update_only`` is
    evaluated by dispatch from both a candidate-child marker and a live owner
    of ``update.lock``.
    """

    permitted_claims: frozenset[AuthorityClaim]
    condition: Literal[
        "always", "dry_run_only", "active_update_only",
    ] = "always"


def _permits(*pairs: tuple[Authority, Effect]) -> frozenset[AuthorityClaim]:
    return frozenset(_claims(*pairs))


_OBSERVE_PERMITTED = _permits((Authority.CONTROL_PLANE, Effect.OBSERVE))
_READ_PERMITTED = _permits(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
)
_KILL_SWITCH_PERMITTED = _permits((Authority.CONTROL_PLANE, Effect.MUTATE))
# Doctor appends its assurance evidence as it checks, so the read paths carry
# a governed canonical-store mutation. That append is the record of the
# inspection an operator runs a fenced installation to get; refusing it would
# leave the diagnosis unprovable.
_DOCTOR_STANDARD_PERMITTED = _permits(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.MUTATE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
    (Authority.RUNTIME, Effect.OBSERVE),
    (Authority.HOST_INTEGRATION, Effect.OBSERVE),
)
_DOCTOR_DEEP_PERMITTED = _DOCTOR_STANDARD_PERMITTED | _permits(
    (Authority.RECOVERY_ARTIFACT, Effect.OBSERVE),
    (Authority.KEY_MATERIAL, Effect.OBSERVE),
)
_DOCTOR_FIX_PERMITTED = _permits(
    (Authority.CONTROL_PLANE, Effect.MUTATE),
    (Authority.CONFIGURATION, Effect.REPLACE),
    (Authority.CANONICAL_STORE, Effect.MUTATE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.RUNTIME, Effect.REPLACE),
    (Authority.HOST_INTEGRATION, Effect.MUTATE),
)
_UPDATE_WHILE_DISABLED_PERMITTED = _permits(
    (Authority.CONTROL_PLANE, Effect.MUTATE),
    (Authority.CONFIGURATION, Effect.MUTATE),
    (Authority.RUNTIME, Effect.REPLACE),
    (Authority.HOST_INTEGRATION, Effect.MUTATE),
    (Authority.CANONICAL_STORE, Effect.MUTATE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
    (Authority.KEY_MATERIAL, Effect.OBSERVE),
)
_MODEL_PREPARE_WHILE_DISABLED_PERMITTED = _permits(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.RUNTIME, Effect.MUTATE),
)


def _checked_while_disabled_policy(
    table: Mapping[str, WhileDisabledRule],
    registry: Mapping[str, OperationDescriptor] | None = None,
) -> Mapping[str, WhileDisabledRule]:
    """Refuse a policy row that outruns the operation it exempts.

    Two failures are fatal at import rather than at the gate: a row naming an
    operation the parser no longer registers (a stale exemption nothing
    reaches), and a row whose live descriptor claims authority the rule never
    permitted (an effect widened under an exemption written for the narrower
    one).
    """
    live = OPERATION_REGISTRY if registry is None else registry
    for operation_type, rule in table.items():
        descriptor = live.get(operation_type)
        if descriptor is None:
            raise RuntimeError(
                "while-disabled policy names an unregistered operation: "
                f"{operation_type}"
            )
        excess = sorted(
            f"{claim.authority.value}:{claim.effect.value}"
            for claim in descriptor.authorities
            if claim not in rule.permitted_claims
        )
        if excess:
            raise RuntimeError(
                f"while-disabled policy for {operation_type} permits less than "
                f"the operation now claims: {excess}"
            )
    return table


# Default-deny gate for the durable disable sentinel. Membership is derived
# from what an operation DOES: only the effects an operator needs in order to
# see the fenced state, or to lift it, stay reachable. Everything absent here
# refuses at CLI dispatch, because a kill switch is only as strong as its
# least-covered entry point.
WHILE_DISABLED_POLICY: Mapping[str, WhileDisabledRule] = (
    _checked_while_disabled_policy({
        # The fence owners themselves: without these the switch has no undo.
        "daecore.cli.enable": WhileDisabledRule(_KILL_SWITCH_PERMITTED),
        "daecore.cli.disable": WhileDisabledRule(_KILL_SWITCH_PERMITTED),
        # Reporting the state the fence put the installation in.
        "daecore.cli.status": WhileDisabledRule(_OBSERVE_PERMITTED),
        "daecore.cli.version": WhileDisabledRule(_OBSERVE_PERMITTED),
        "daecore.cli.forget.status": WhileDisabledRule(_permits(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
        )),
        "daecore.cli.forget.undo": WhileDisabledRule(_permits(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
        )),
        "daecore.cli.sync.status": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CONTROL_PLANE, Effect.OBSERVE),
            ),
        ),
        # `sync --off` is the automatic-synchronization kill switch. It writes
        # a policy and stops the daemon that would act on the old one, so it
        # belongs with the fence owners rather than with the catch-up modes.
        "daecore.cli.sync.off": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.RUNTIME, Effect.REPLACE),
            ),
        ),
        "daecore.cli.doctor.standard": WhileDisabledRule(
            _DOCTOR_STANDARD_PERMITTED,
        ),
        "daecore.cli.doctor.deep": WhileDisabledRule(_DOCTOR_DEEP_PERMITTED),
        # Planning a repair is side-effect-free; executing one is not.
        "daecore.cli.doctor.fix": WhileDisabledRule(
            _DOCTOR_FIX_PERMITTED, condition="dry_run_only",
        ),
        # Runtime replacement is the safe way out when the installed code can
        # no longer open already-upgraded data. Model preparation is part of
        # that replacement and cannot start the daemon or read user content.
        # The update adapter suppresses its normal restart while this fence is
        # present, so both operations preserve the disabled posture.
        "daecore.cli.update": WhileDisabledRule(
            _UPDATE_WHILE_DISABLED_PERMITTED,
        ),
        "daecore.cli.models.prepare": WhileDisabledRule(
            _MODEL_PREPARE_WHILE_DISABLED_PERMITTED,
        ),
        # These are not general disabled-mode escapes. Dispatch admits them
        # only for a marked candidate child while this installation's live
        # updater still owns update.lock. Together they let an explicit update
        # converge host wiring and package-owned data without starting the
        # daemon or weakening ordinary command refusal.
        "daecore.cli.setup": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
            ),
            condition="active_update_only",
        ),
        "daecore.cli._drift_plan": WhileDisabledRule(
            _READ_PERMITTED,
            condition="active_update_only",
        ),
        "daecore.cli.refresh": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            ),
            condition="active_update_only",
        ),
        "daecore.cli.memory.reclassify.apply": WhileDisabledRule(
            frozenset(_OFFLINE_REPLACE_CLAIMS),
            condition="active_update_only",
        ),
        # A kill switch must not trap the operator inside the installation.
        # Uninstall keeps its existing blast-radius-specific authority; each
        # row is an exact ceiling so a future expansion closes the exemption
        # at construction instead of silently widening it.
        "daecore.cli.uninstall.preview": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.uninstall.host": WhileDisabledRule(_permits(
            (Authority.CONTROL_PLANE, Effect.MUTATE),
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
        )),
        "daecore.cli.uninstall.system": WhileDisabledRule(_permits(
            (Authority.CONTROL_PLANE, Effect.MUTATE),
            (Authority.CONFIGURATION, Effect.DESTROY),
            (Authority.CANONICAL_STORE, Effect.DESTROY),
            (Authority.INDEX_GENERATION, Effect.DESTROY),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            (Authority.RUNTIME, Effect.DESTROY),
            (Authority.KEY_MATERIAL, Effect.DESTROY),
            (Authority.HOST_INTEGRATION, Effect.DESTROY),
        )),
        "daecore.cli.reports.stats": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.reports.audit": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.reports.monitoring": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.reports.ingestion": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.reports.inspect": WhileDisabledRule(_READ_PERMITTED),
        "daecore.cli.reports.explain": WhileDisabledRule(_READ_PERMITTED),
        # The view reads the query log; `--reset` truncates it, and truncating
        # it is exactly the evidence an operator may be preserving.
        "daecore.cli.reports.telemetry.view": WhileDisabledRule(_READ_PERMITTED),
    })
)


def while_disabled_permission(
    operation_type: str,
    *,
    dry_run: bool,
    active_update: bool = False,
) -> bool:
    """Whether ``operation_type`` may run while a lifecycle sentinel is set."""
    rule = WHILE_DISABLED_POLICY.get(operation_type)
    if rule is None:
        return False
    if rule.condition == "dry_run_only":
        return dry_run
    if rule.condition == "active_update_only":
        return active_update
    return True


_REGISTRY_GENERATION: str | None = None


def registry_generation() -> str:
    # The registry is immutable after import, so the generation digest is a
    # process constant; computing it lazily once keeps per-call authority
    # checks off the hashing path.
    global _REGISTRY_GENERATION
    if _REGISTRY_GENERATION is None:
        fields = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "descriptors": {
                name: descriptor.descriptor_hash
                for name, descriptor in sorted(OPERATION_REGISTRY.items())
            },
        }
        _REGISTRY_GENERATION = hashlib.sha256(json.dumps(
            fields,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
    return _REGISTRY_GENERATION


def descriptor_for(operation_type: str) -> OperationDescriptor | None:
    return OPERATION_REGISTRY.get(operation_type)


def policy_binding_for(operation_type: str) -> OperationPolicyBinding:
    descriptor = descriptor_for(operation_type)
    if descriptor is None:
        raise KeyError(f"operation is not registered: {operation_type}")
    return OperationPolicyBinding(
        operation_type=descriptor.operation_type,
        descriptor_schema_version=descriptor.schema_version,
        descriptor_hash=descriptor.descriptor_hash,
        registry_generation=registry_generation(),
        effective_posture=descriptor.minimum_posture,
        resource_profile=descriptor.resource_claim.profile,
    )


def cli_entrypoint_path(args: Any) -> str:
    cmd = str(getattr(args, "cmd", "") or "")
    if cmd in {
        "store",
        "reports",
        "models",
        "maintenance",
        "verify",
        "memory",
    }:
        child = getattr(args, f"{cmd}_cmd", None)
        if cmd == "store" and child == "import":
            child = f"import {getattr(args, 'import_cmd', '')}".strip()
        return f"{cmd} {child}".strip()
    return cmd


def operation_type_for_cli(args: Any) -> str:
    path = cli_entrypoint_path(args)
    known = CLI_ENTRYPOINT_OPERATION_TYPES.get(path)
    if known is None:
        return _op("cli", f"unknown {path or 'missing'}")
    base = _op("cli", path)
    if path == "store relocate":
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else f"{base}.apply"
    if path == "sync":
        action = getattr(args, "sync_action", None)
        if action == "status":
            return f"{base}.{action}"
        if action in {"connect", "disconnect"}:
            suffix = "preview" if bool(getattr(args, "dry_run", False)) else "apply"
            return f"{base}.{action}.{suffix}"
        mode = str(getattr(args, "sync_mode", "manual") or "manual")
        return f"{base}.{mode}"
    if path == "forget":
        target = getattr(args, "target", None)
        if target == "status":
            return f"{base}.status"
        if target == "undo":
            return f"{base}.undo"
        return f"{base}.schedule"
    if path == "reports telemetry":
        return f"{base}.reset" if bool(getattr(args, "reset", False)) else f"{base}.view"
    if path == "memory reclassify":
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else f"{base}.apply"
    if path == "doctor":
        if bool(getattr(args, "fix", False)):
            return f"{base}.fix"
        if bool(getattr(args, "deep", False)):
            return f"{base}.deep"
        return f"{base}.standard"
    if path == "maintenance recover":
        return f"{base}.apply" if bool(getattr(args, "apply", False)) else f"{base}.preview"
    if path == "uninstall":
        if bool(getattr(args, "dry_run", False)):
            return f"{base}.preview"
        scope = str(getattr(args, "scope", "all") or "all")
        return f"{base}.system" if scope == "all" else f"{base}.host"
    return known[0]


__all__ = [
    "BACKGROUND_ENTRYPOINT_OPERATION_TYPES",
    "CLI_ENTRYPOINT_OPERATION_TYPES",
    "HTTP_ENTRYPOINT_OPERATION_TYPES",
    "INTERNAL_OPERATION_TYPES",
    "MCP_ENTRYPOINT_OPERATION_TYPES",
    "OPERATION_REGISTRY",
    "REPAIR_OPERATION_TYPES",
    "REFRESH_OFFLINE_OPERATION_TYPE",
    "REFRESH_OPERATION_TYPE",
    "REGISTRY_SCHEMA_VERSION",
    "WHILE_DISABLED_POLICY",
    "WhileDisabledRule",
    "cli_entrypoint_path",
    "descriptor_for",
    "operation_type_for_cli",
    "policy_binding_for",
    "registry_generation",
    "while_disabled_permission",
]
