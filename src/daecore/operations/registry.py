"""Closed operation registry and entrypoint mappings."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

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
    "store prune", "store export", "store import", "store backup", "store restore",
    "store forget", "store recover", "store encrypt", "store encrypt-index",
    "store relocate", "store rekey", "report stats", "report oci", "report routing",
    "report observability reset", "report inspect", "report info", "report explain",
    "runtime rollback", "runtime versions", "runtime warm", "runtime hosts",
    "verify events", "verify chain", "verify inclusion", "verify checkpoint",
    "verify anchor", "archon log", "archon breach", "archon acknowledge",
    "archon feedback submit", "archon feedback list", "refresh", "absorb", "discover",
    "use", "setup", "install", "uninstall", "disable", "version", "update",
    "reconcile", "migrate-schema", "restart", "enable", "status", "doctor", "serve",
    "maintenance status", "maintenance recover", "_context-bind",
    "console", "search", "remember", "brief", "memory search", "memory activate",
    "memory decay", "memory resolve-conflicts", "memory conflicts",
    "memory apply-resolution", "memory synthesize", "memory budget", "memory graph",
    "memory map", "memory clear-flag", "memory compact", "memory sync-native",
    "memory bootstrap-golden", "memory eval", "memory eval-context",
    "memory capture-context", "memory baseline", "memory export-training",
    "memory reclassify", "memory revert-correction", "memory maintain",
)

_DYNAMIC_SUFFIXES: Mapping[str, tuple[str, ...]] = {
    "store encrypt": ("preview", "apply", "cleanup"),
    "store encrypt-index": ("preview", "apply"),
    "store relocate": ("preview", "apply"),
    "store rekey": ("preview", "apply"),
    "memory reclassify": ("preview", "apply"),
    "memory decay": ("preview", "apply"),
    "memory synthesize": ("preview", "apply"),
    "memory compact": ("preview", "apply"),
    "memory maintain": ("preview", "apply"),
    "doctor": ("inspect", "fix"),
    "maintenance recover": ("preview", "apply"),
    "uninstall": ("preview", "host", "system"),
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
        "annotate_memory", "brief", "daecore_session_token_budget", "health",
        "merge_memories", "recall_constraints", "recall_decisions", "recall_history",
        "recall_mechanism", "recall_memory", "recall_procedure", "recall_risks",
        "recall_timeline", "refresh_archive", "remember", "revert_correction",
        "set_active_workspace", "supersede_memory",
    )
}

BACKGROUND_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    name: _op("background", name)
    for name in (
        "daemon-scheduler", "package-convergence", "archon-reconcilers",
        "archon-bus-drain", "automatic-index-build", "due-forget-sweep",
        "mcp-tool-execution", "live-reindex-watcher", "native-memory-sync",
        "projection-outbox", "cli-activation-drift-capture",
        "auto-update", "memory-decay", "artifact-prune",
        "coactivation-synthesis", "memory-store-initialize",
    )
}

HTTP_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    "/admin/replace": _op("http", "admin replace"),
    "/admin/maintenance/quiesce": _op("http", "maintenance quiesce"),
    "/admin/maintenance/reopen": _op("http", "maintenance reopen"),
    "/health": _op("http", "health"),
    "/salience/evaluate": _op("http", "salience evaluate"),
    "/salience/reset": _op("http", "salience reset"),
}

INTERNAL_OPERATION_TYPES: Mapping[str, str] = {
    "canonical-store-mutation": _op("internal", "canonical store mutation"),
    "configuration-mutation": _op("internal", "configuration mutation"),
    "host-configuration-mutation": _op("internal", "host configuration mutation"),
    "key-material-provision": _op("internal", "key material provision"),
    "key-material-management": _op("internal", "key material management"),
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
_INDEX_WRITE_HEAVY: _CliSpec = {
    "claims": _INDEX_WRITE_CLAIMS,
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
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
    (Authority.CONTROL_PLANE, Effect.MUTATE),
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
    "_context-bind": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
            (Authority.CONTROL_PLANE, Effect.MUTATE),
        ),
        "safe": True,
        "idempotency": Idempotency.KEYED,
    },
    "maintenance recover": {
        "preview": _SAFE_CONTROL_MUTATE,
        "apply": _SAFE_CONTROL_MUTATE,
    },
    # Control-plane writers.
    "enable": _CONTROL_WRITE,
    # Read-only surfaces.
    "store export": _READ,
    "report stats": _READ,
    "report oci": _READ,
    "report routing": _READ,
    "report inspect": _READ,
    "report info": _READ,
    "report explain": _READ,
    "runtime versions": _READ,
    # Not read-only despite their reporting/runtime framing: backup writes
    # recovery artifacts, the observability reset truncates the durable
    # local query log, and warming materializes model caches.
    "store backup": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
        ),
    },
    "report observability reset": {
        "claims": _claims((Authority.CONTROL_PLANE, Effect.MUTATE)),
    },
    "runtime warm": {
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
    "archon log": _READ,
    "archon breach": _READ,
    "archon feedback list": _READ,
    "discover": _READ,
    "console": _READ,
    "search": _READ,
    "memory search": _READ,
    "memory conflicts": _READ,
    "memory budget": _READ,
    "memory graph": _READ,
    "memory map": _READ,
    "memory eval": _READ,
    "memory eval-context": _READ,
    "memory capture-context": _READ,
    "memory baseline": _READ,
    "memory export-training": _READ,
    # Live canonical-store writers.
    "remember": _STORE_WRITE,
    "brief": _STORE_WRITE,
    "memory activate": _STORE_WRITE,
    "memory resolve-conflicts": _STORE_WRITE,
    "memory apply-resolution": _STORE_WRITE,
    "memory clear-flag": _STORE_WRITE,
    "memory sync-native": _STORE_WRITE,
    "memory bootstrap-golden": _STORE_WRITE,
    "memory revert-correction": _STORE_WRITE,
    "archon feedback submit": _STORE_WRITE,
    "archon acknowledge": _STORE_WRITE,
    "memory decay": {"preview": _STORE_WRITE, "apply": _STORE_WRITE},
    "memory synthesize": {"preview": _STORE_WRITE, "apply": _STORE_WRITE},
    "memory compact": {"preview": _STORE_WRITE, "apply": _STORE_WRITE},
    "memory maintain": {"preview": _STORE_WRITE, "apply": _STORE_WRITE},
    # Store maintenance verbs that touch recovery artifacts. Pruning deletes
    # superseded generations, quarantine bodies, and crash orphans:
    # recovery-artifact destruction is the command's entire purpose,
    # alongside the store-side expiry sweep. Executing a due forget writes
    # the pre-forget recovery snapshot before touching the canonical store.
    "store prune": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
    },
    "store forget": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
        ),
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
    "reconcile": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
            (Authority.CONTROL_PLANE, Effect.MUTATE),
        ),
        "resource": "heavy-io",
    },
    "migrate-schema": _INDEX_WRITE_HEAVY,
    # Host and configuration writers. `install --confirm-detected` imports
    # detected native memories into the canonical store as part of first-run
    # provisioning, so its descriptor carries the store-mutation claim
    # beyond the host wiring.
    "setup": _HOST_WRITE,
    "use": _HOST_WRITE,
    "runtime hosts": _HOST_WRITE,
    "install": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
        ),
    },
    # Runtime replacement.
    "update": _RUNTIME_REPLACE,
    "restart": _RUNTIME_REPLACE,
    "runtime rollback": _RUNTIME_REPLACE,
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
        "inspect": _READ,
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
    "store import": _offline_spec("store import"),
    "store restore": _offline_spec("store restore"),
    "store recover": _offline_spec("store recover"),
    "store encrypt": {
        "preview": _READ,
        "apply": _offline_spec(
            "store encrypt",
            claims=_claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.REPLACE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                (Authority.KEY_MATERIAL, Effect.MUTATE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
        ),
        "cleanup": _offline_spec(
            "store encrypt",
            claims=_claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
                (Authority.INDEX_GENERATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
        ),
    },
    "store encrypt-index": {
        "preview": _READ,
        "apply": _offline_spec("store encrypt-index"),
    },
    "store rekey": {
        "preview": _READ,
        "apply": _offline_spec("store rekey"),
    },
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
        spec = spec[operation_type.rsplit(".", 1)[-1]]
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
        elif name == "daecore_session_token_budget":
            claims = _READ_CLAIMS
        elif name == "refresh_archive":
            claims = _INDEX_WRITE_CLAIMS
        elif name == "set_active_workspace":
            claims = _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
            )
        else:
            claims = _STORE_WRITE_CLAIMS
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.MCP,
            claims=claims,
            safe=safe,
            idempotency=(
                Idempotency.READ_ONLY
                if name in {"health", "daecore_session_token_budget"}
                else Idempotency.KEYED
            ),
        )

    background_index = {"automatic-index-build", "live-reindex-watcher", "projection-outbox"}
    background_store = {
        "due-forget-sweep",
        "native-memory-sync",
        "package-convergence",
        "memory-decay",
        "coactivation-synthesis",
        "archon-bus-drain",
        "memory-store-initialize",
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
            )
            if name == "archon-reconcilers"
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
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.RUNTIME, Effect.REPLACE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
            )
            if name == "auto-update"
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            )
            if name == "artifact-prune"
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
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
            else _STORE_WRITE_CLAIMS if name in background_store
            else _READ_CLAIMS
        )
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=initiator,
            claims=claims,
        )

    for path, operation_type in HTTP_ENTRYPOINT_OPERATION_TYPES.items():
        safe = path in {"/health", "/admin/maintenance/quiesce", "/admin/maintenance/reopen"}
        # `/salience/reset` clears daemon-held salience state — a control
        # mutation, not a read, despite living beside the evaluate endpoint.
        claims = (
            _claims((Authority.CONTROL_PLANE, Effect.MUTATE if path != "/health" else Effect.OBSERVE))
            if safe or path in {"/admin/replace", "/salience/reset"}
            else _READ_CLAIMS
        )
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
    return descriptors


OPERATION_REGISTRY: Mapping[str, OperationDescriptor] = _build_registry()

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
        "report",
        "runtime",
        "maintenance",
        "verify",
        "archon",
        "memory",
    }:
        child = getattr(args, f"{cmd}_cmd", None)
        if cmd == "report" and child == "observability":
            child = f"observability {getattr(args, 'observability_cmd', '')}".strip()
        if cmd == "archon" and child == "feedback":
            child = f"feedback {getattr(args, 'feedback_cmd', '')}".strip()
        return f"{cmd} {child}".strip()
    return cmd


def operation_type_for_cli(args: Any) -> str:
    path = cli_entrypoint_path(args)
    known = CLI_ENTRYPOINT_OPERATION_TYPES.get(path)
    if known is None:
        return _op("cli", f"unknown {path or 'missing'}")
    base = _op("cli", path)
    if path == "store encrypt":
        if bool(getattr(args, "confirm_cleanup", False)):
            return f"{base}.cleanup"
        return f"{base}.apply" if bool(getattr(args, "no_dry_run", False)) else f"{base}.preview"
    if path == "store encrypt-index":
        return f"{base}.apply" if bool(getattr(args, "no_dry_run", False)) else f"{base}.preview"
    if path == "store relocate":
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else f"{base}.apply"
    if path in {"store rekey", "memory decay", "memory synthesize", "memory compact"}:
        return f"{base}.apply" if bool(getattr(args, "apply", False)) else f"{base}.preview"
    if path == "memory reclassify":
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else f"{base}.apply"
    if path == "memory maintain":
        return f"{base}.apply" if bool(getattr(args, "apply_safe", False)) else f"{base}.preview"
    if path == "doctor":
        return f"{base}.fix" if bool(getattr(args, "fix", False)) else f"{base}.inspect"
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
    "REFRESH_OFFLINE_OPERATION_TYPE",
    "REFRESH_OPERATION_TYPE",
    "REGISTRY_SCHEMA_VERSION",
    "cli_entrypoint_path",
    "descriptor_for",
    "operation_type_for_cli",
    "policy_binding_for",
    "registry_generation",
]
