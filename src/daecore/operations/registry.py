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
from daecore.relay_support.protocol import (
    ATTACH_ROUTE_ACQUIRE,
    ATTACH_ROUTE_CHALLENGE,
    ATTACH_ROUTE_READY,
    ATTACH_ROUTE_RELEASE,
    ATTACH_ROUTE_RENEW,
    HEALTH_ROUTE,
    UPDATE_WINDOW_ROUTE,
)


def _op(prefix: str, name: str) -> str:
    return f"daecore.{prefix}.{name.replace(' ', '.').replace('-', '_')}"


# The live refresh operation and its automatic offline-escalation sibling. A
# resource-heavy refresh that a residency decision rules `offline-required` is
# admitted under this offline type instead of the live one, so it binds the
# exclusive maintenance fence. The live type stays canonical for the CLI entry
# point (`operation_type_for_cli` returns it); the offline type is reachable
# only through the residency rewrite at the dispatch seam.
REFRESH_OPERATION_TYPE = "daecore.cli.refresh"
REFRESH_OFFLINE_OPERATION_TYPE = f"{REFRESH_OPERATION_TYPE}.offline"
# `update` alone waits for a recovery another process runs for an interrupted update.
UPDATE_OPERATION_TYPE = "daecore.cli.update"
# Spellings may change; these identities are retained by journals and recovery.
_CLI_OPERATION_BASES: Mapping[str, str] = {
    "memory export": "daecore.cli.memory.export",
    "memory import": "daecore.cli.memory.import",
    "memory backup": "daecore.cli.store.backup",
    "memory restore": "daecore.cli.store.restore",
    "relocate": "daecore.cli.store.relocate",
    "sources": "daecore.cli.reports.sources",
    "sync": "daecore.cli.sync",
    "refresh": REFRESH_OPERATION_TYPE,
    "add": "daecore.cli.absorb",
    "remove": "daecore.cli.unregister",
    "forget": "daecore.cli.forget",
    "setup": "daecore.cli.setup",
    "uninstall": "daecore.cli.uninstall",
    "disable": "daecore.cli.disable",
    "update": UPDATE_OPERATION_TYPE,
    "restart": "daecore.cli.restart",
    "enable": "daecore.cli.enable",
    "status": "daecore.cli.status",
    "doctor": "daecore.cli.doctor",
    "serve": "daecore.cli.serve",
    "_drift-plan": "daecore.cli._drift_plan",
    "search": "daecore.cli.search",
    "remember": "daecore.cli.remember",
    "memory health": "daecore.cli.memory.health",
    "memory reclassify": "daecore.cli.memory.reclassify",
    "memory rebuild-word-index": "daecore.cli.memory.rebuild_word_index",
    "memory correct": "daecore.cli.memory.correct_memory",
    "memory revert": "daecore.cli.memory.revert_correction",
}

_DYNAMIC_SUFFIXES: Mapping[str, tuple[str, ...]] = {
    "setup": ("", "bootstrap", "accelerator", "guide", "check"),
    "add": ("", "preview"),
    "remove": ("", "preview"),
    "memory restore": ("", "preview"),
    "relocate": ("preview", "apply"),
    "memory reclassify": ("preview", "apply"),
    "uninstall": ("preview", "system"),
    "sync": (
        "manual", "auto", "off",
        "connect.preview", "connect.apply",
        "disconnect.preview", "disconnect.apply",
    ),
    # One leaf, three authorities: scheduling seals a pending erasure,
    # status is a pure journal read, and undo cancels a pending request.
    # Due execution never runs under these types; it is the registered
    # `due-forget-sweep` background operation.
    "forget": ("schedule", "status", "undo", "preview"),
}


def _cli_types(path: str) -> tuple[str, ...]:
    base = _CLI_OPERATION_BASES[path]
    suffixes = _DYNAMIC_SUFFIXES.get(path)
    if suffixes is not None:
        return tuple(_cli_variant_type(path, suffix) for suffix in suffixes)
    # `refresh` carries an extra offline sibling for automatic resource
    # escalation. The live type stays first so `operation_type_for_cli`
    # (which returns `known[0]`) and every existing caller keep resolving it.
    if base == REFRESH_OPERATION_TYPE:
        return (base, REFRESH_OFFLINE_OPERATION_TYPE)
    return (base,)


def _cli_variant_type(path: str, suffix: str) -> str:
    # Full setup retains the identity already carried by installation journals.
    if path == 'setup' and suffix == 'bootstrap':
        return 'daecore.cli.install'
    base = _CLI_OPERATION_BASES[path]
    return f'{base}.{suffix}' if suffix else base


CLI_ENTRYPOINT_OPERATION_TYPES: Mapping[str, tuple[str, ...]] = {
    path: _cli_types(path) for path in _CLI_OPERATION_BASES
}

MCP_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    name: _op("mcp", name)
    for name in (
        "annotate_memory", "browse", "correct_memory", "explore_link", "fetch_stats", "health",
        "inspect", "recall", "recent_context", "remember", "revert_correction", "update_citations",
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
        "workspace-availability", "workspace-lifecycle", "facet-labeler",
        "classifier-installation", "name-observation",
        # Completed response writes record canonical history under their own
        # admitted operation, after the read-only tool scope has ended.
        "recall-return",
    )
}

def background_initiator(name: str) -> Initiator:
    """The service actor is distinct from any additional admitted callers."""
    if name not in BACKGROUND_ENTRYPOINT_OPERATION_TYPES:
        raise RuntimeError(f'unregistered background operation: {name}')
    return (Initiator.WATCHER if 'watcher' in name or name == 'native-memory-sync' else
            Initiator.CONVERGENCE if 'convergence' in name else Initiator.SCHEDULER)


HTTP_ENTRYPOINT_OPERATION_TYPES: Mapping[str, str] = {
    "/admin/replace": _op("http", "admin replace"),
    "/admin/exit": _op("http", "admin exit"),
    "/admin/maintenance/quiesce": _op("http", "maintenance quiesce"),
    "/admin/maintenance/reopen": _op("http", "maintenance reopen"),
    UPDATE_WINDOW_ROUTE: _op("http", "maintenance read window"),
    HEALTH_ROUTE: _op("http", "health"),
    # Authenticated attachment boundary: lease control mutates the in-memory
    # registry that owns the daemon's demand lifetime; the readiness wait is
    # a pure observation of the shared readiness state.
    ATTACH_ROUTE_ACQUIRE: _op("http", "attach acquire"),
    ATTACH_ROUTE_RENEW: _op("http", "attach renew"),
    ATTACH_ROUTE_RELEASE: _op("http", "attach release"),
    ATTACH_ROUTE_READY: _op("http", "attach ready"),
    # The credential challenge: a public observation that mints nothing but
    # a nonce pair and a proof, never a lease or content.
    ATTACH_ROUTE_CHALLENGE: _op("http", "attach challenge"),
    "/retrieval": _op("http", "retrieval"),
}

INTERNAL_OPERATION_TYPES: Mapping[str, str] = {
    "assurance-repair-admission": _op("internal", "assurance repair admission"),
    "canonical-store-mutation": _op("internal", "canonical store mutation"),
    "configuration-mutation": _op("internal", "configuration mutation"),
    "host-configuration-mutation": _op("internal", "host configuration mutation"),
    "runtime-update": _op('internal', 'runtime update'),
    "runtime-update-cleanup": _op('internal', 'runtime update cleanup'),
    "key-material-provision": _op("internal", "key material provision"),
    "key-material-management": _op("internal", "key material management"),
    "recovery-checkpoint-create": _op("internal", "recovery checkpoint create"),
    "recovery-checkpoint-verify": _op("internal", "recovery checkpoint verify"),
    # Import stages and validates the file. Publication takes the offline fence
    # under its own operation so recovery can identify its journal.
    "import-project-links": _op("internal", "import project links"),
    "memory-import-publication": _op(
        "internal", "memory import publication",
    ),
}

_REPAIR_RECIPE_IDS = (
    "runtime.current-pointer.repair",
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
}

_REPAIR_RESOURCE_CLASS: Mapping[str, str] = {
    "runtime.current-pointer.repair": "light",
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
_SAFE_READ: _CliSpec = {
    **_READ, "safe": True,
    "claims": _READ_CLAIMS + _claims((Authority.CONTROL_PLANE, Effect.OBSERVE)),
}
_SAFE_CONTROL_MUTATE: _CliSpec = {
    "claims": _claims((Authority.CONTROL_PLANE, Effect.MUTATE)),
    "safe": True,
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
# control-plane mutation for the fenced reopen. It does NOT replace the store,
# the runtime or host integration, or touch key material, so it stays narrower
# than the default offline claim set.
_REFRESH_OFFLINE_CLAIMS = _claims(
    (Authority.CONFIGURATION, Effect.MUTATE),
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
    if set(table) != set(_CLI_OPERATION_BASES):
        missing = set(_CLI_OPERATION_BASES) - set(table)
        extra = set(table) - set(_CLI_OPERATION_BASES)
        raise RuntimeError(
            "CLI authority table must cover exactly the registered CLI paths"
            f" (missing: {sorted(missing)}, unregistered: {sorted(extra)})"
        )
    if len(set(_CLI_OPERATION_BASES.values())) != len(_CLI_OPERATION_BASES):
        raise RuntimeError("CLI paths must have distinct operation identities")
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
    "status": _SAFE_READ,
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
    # Bare enable lifts the fence, then replaces and verifies the daemon.
    "enable": {
        "claims": _claims(
            (Authority.CONTROL_PLANE, Effect.MUTATE),
            (Authority.RUNTIME, Effect.REPLACE),
        ),
        "resource": "heavy-io",
        "recovery": RecoveryKind.RETRY_FROM_START,
    },
    # File intake yields live admission to the journaled publication operation.
    "memory export": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.KEY_MATERIAL, Effect.OBSERVE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
        "resource": "heavy-io",
    },
    "memory import": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.KEY_MATERIAL, Effect.MUTATE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
        "resource": "heavy-io",
    },
    # Read-only surfaces.
    "sources": _SAFE_READ,
    # Not read-only despite its reporting framing: backup seals a recovery
    # artifact and appends its assurance receipt.
    "memory backup": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            (Authority.KEY_MATERIAL, Effect.OBSERVE),
        ),
    },
    "search": _READ,
    "memory health": _READ,
    # Live canonical-store writers.
    "remember": _STORE_WRITE,
    "memory correct": _STORE_WRITE,
    # The comparison needs the store's write transaction even when it rebuilds nothing.
    "memory rebuild-word-index": _STORE_WRITE,
    "memory revert": {**_STORE_WRITE, "recovery": RecoveryKind.CHECKPOINT_RESUME, "recovery_owner": "memory.forget"},
    # Final erasure. Scheduling resolves the approved impact (a store read) and
    # writes encrypted request state; undo mutates only that authority.
    # Neither deletes anything — canonical deletion belongs exclusively to
    # the admitted `due-forget-sweep` background operation after the fixed
    # delay. Status is encrypted request observation and stays available
    # while maintenance is fenced.
    "forget": {
        "preview": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
            ),
            "safe": True,
            "idempotency": Idempotency.READ_ONLY,
        },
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
    "add": {
        "": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
            ),
            "resource": "model-heavy",
        },
        "preview": _SAFE_READ,
    },
    "remove": {
        "": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            ),
        },
        "preview": _SAFE_READ,
    },
    "_drift-plan": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
            (Authority.INDEX_GENERATION, Effect.OBSERVE),
        ),
    },
    # Host and configuration writers. Install composes first workspace intake
    # and refresh in the same admitted operation: it can import native memory,
    # publish the served index generation, and run refresh's best-effort
    # superseded-artifact sweep after publication. Its model step, short of
    # disk space, runs the daily cleanup, which destroys superseded index
    # generations.
    "setup": {"": _HOST_WRITE, "accelerator": _UPDATE_REPLACE, "guide": _SAFE_READ,
              "check": {"claims": _claims((Authority.CONFIGURATION, Effect.OBSERVE),
                                          (Authority.HOST_INTEGRATION, Effect.OBSERVE)),
                        "idempotency": Idempotency.READ_ONLY},
              "bootstrap": {
        "claims": _claims(
            (Authority.CONFIGURATION, Effect.MUTATE),
            (Authority.HOST_INTEGRATION, Effect.MUTATE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
            (Authority.INDEX_GENERATION, Effect.DESTROY),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
        "resource": "model-heavy",
    }},
    # Runtime replacement.
    "update": _UPDATE_REPLACE,
    "restart": _RUNTIME_REPLACE,
    # Uninstall splits by blast radius: a dry run is read-only, and removal
    # is an OFFLINE destructive operation that binds the exclusive admission
    # lease before its committed destructive window.
    "uninstall": {
        "preview": _READ,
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
    # Offline fenced operations.
    "memory restore": {
        "": _offline_spec("memory restore", resource="model-heavy"),
        "preview": {
            "claims": _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.OBSERVE),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
            ),
            "safe": True, "idempotency": Idempotency.READ_ONLY,
        },
    },
    "relocate": {
        "preview": _READ,
        # The recovery owner keeps the name it had as `store relocate`, like
        # the operation identity; only the spelling moved.
        "apply": _offline_spec(
            "store relocate",
            claims=_claims(
                (Authority.CONFIGURATION, Effect.REPLACE),
                (Authority.CANONICAL_STORE, Effect.REPLACE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RUNTIME, Effect.MUTATE),
                (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
        ),
    },
    # Labeling runs beside the daemon: each batch is one ordinary store write.
    "memory reclassify": {
        "preview": _READ,
        "apply": {**_STORE_WRITE, "resource": "model-heavy"},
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
    daemon_memory_only: bool = False,
) -> OperationDescriptor:
    initiators = {initiator, *additional_initiators}
    if posture is Posture.OFFLINE:
        initiators.update({Initiator.INTERNAL, Initiator.RECOVERY})
    lock_plan = (
        ("maintenance-fence", "generation-lease", "store-access", "transaction")
        if posture is Posture.OFFLINE
        else ("operation-admission-shared", "operation-writes-exclusive")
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
        daemon_memory_only=daemon_memory_only,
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
        base = _CLI_OPERATION_BASES[path]
        suffix = next((suffix for suffix in _DYNAMIC_SUFFIXES[path]
                       if _cli_variant_type(path, suffix) == operation_type), None)
        if suffix is None:
            raise RuntimeError(
                f"operation {operation_type!r} is not a variant of {base!r}"
            )
        spec = spec[suffix]
    return _descriptor(operation_type, initiator=Initiator.CLI, **spec)


def _build_registry() -> dict[str, OperationDescriptor]:
    # Check final identities before dictionary insertion can replace another
    # entrypoint's authority, including generated variants and other surfaces.
    operation_types = [
        operation_type
        for variants in CLI_ENTRYPOINT_OPERATION_TYPES.values()
        for operation_type in variants
    ] + [
        *MCP_ENTRYPOINT_OPERATION_TYPES.values(),
        *BACKGROUND_ENTRYPOINT_OPERATION_TYPES.values(),
        *HTTP_ENTRYPOINT_OPERATION_TYPES.values(),
        *INTERNAL_OPERATION_TYPES.values(),
        *REPAIR_OPERATION_TYPES.values(),
    ]
    if len(set(operation_types)) != len(operation_types):
        raise RuntimeError("Entrypoints must have distinct operation identities")
    descriptors: dict[str, OperationDescriptor] = {}
    for path, operation_types in CLI_ENTRYPOINT_OPERATION_TYPES.items():
        for operation_type in operation_types:
            descriptors[operation_type] = _cli_descriptor(path, operation_type)

    for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items():
        safe = name == "health"
        if safe:
            claims = _claims((Authority.CONTROL_PLANE, Effect.OBSERVE))
        elif name in {
            "inspect",
            # Exact metadata reads and link walks observe the store and index
            # and mutate nothing; they count as no recall return either.
            "browse",
            "explore_link",
            "fetch_stats",
            # The relevance and continuity reads observe the store and index;
            # they mutate nothing. Delivery evidence is committed only at the
            # completed response-write boundary, never by the read.
            "recall",
            "recent_context",
        }:
            claims = _READ_CLAIMS
        else:
            claims = _STORE_WRITE_CLAIMS
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.MCP,
            claims=claims,
            safe=safe,
            recovery=RecoveryKind.CHECKPOINT_RESUME if name == 'revert_correction' else RecoveryKind.NONE,
            recovery_owner='memory.forget' if name == 'revert_correction' else None,
            idempotency=(
                Idempotency.READ_ONLY
                if name in {"health", "inspect", "browse", "explore_link", "fetch_stats"}
                # Memory mutations recognize an identical retry themselves; the
                # relay never replays an ambiguous tools/call delivery. Recall
                # also records completed response occurrences.
                else Idempotency.NON_REPLAYABLE
            ),
        )

    background_index = {"automatic-index-build", "live-reindex-watcher", "projection-outbox"}
    background_store = {
        "due-forget-sweep",
        "facet-labeler",
        "native-memory-sync",
        "package-convergence",
        "memory-store-initialize",
        "recall-return",
    }
    for name, operation_type in BACKGROUND_ENTRYPOINT_OPERATION_TYPES.items():
        initiator = background_initiator(name)
        claims = (
            _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
            )
            if name == 'classifier-installation'
            else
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
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
            )
            if name == "name-observation"
            else _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
            )
            if name in {"release-notice", "workspace-availability"}
            else _claims(
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.MUTATE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            )
            if name == "workspace-lifecycle"
            else _claims(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.INDEX_GENERATION, Effect.DESTROY),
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
            additional_initiators=(Initiator.INTERNAL,) if name == 'artifact-prune' else (),
        )

    for path, operation_type in HTTP_ENTRYPOINT_OPERATION_TYPES.items():
        if path in {HEALTH_ROUTE, ATTACH_ROUTE_READY, ATTACH_ROUTE_CHALLENGE}:
            # Pure observations: the health snapshot, the readiness wait, and
            # the credential challenge (which must answer during maintenance
            # and drain so an authenticated frame can reach their refusals).
            claims = _claims((Authority.CONTROL_PLANE, Effect.OBSERVE))
            safe = path in {HEALTH_ROUTE, ATTACH_ROUTE_CHALLENGE}
        elif path in {
            ATTACH_ROUTE_ACQUIRE,
            ATTACH_ROUTE_RENEW,
            ATTACH_ROUTE_RELEASE,
            "/admin/replace",
        }:
            # Lease control and lifecycle transitions mutate control-plane
            # state only; the maintenance fence refuses /attach* through the
            # ordinary admission middleware. Attach, renew and release change
            # only the serving daemon's session list, so Doctor's pause of
            # installation writes does not refuse an agent's session.
            claims = _claims((Authority.CONTROL_PLANE, Effect.MUTATE))
            safe = False
        elif path in {"/admin/maintenance/quiesce", "/admin/maintenance/reopen", UPDATE_WINDOW_ROUTE,
                      "/admin/exit"}:
            # A stop request also ends an update's quiesced daemon, so it is
            # admitted while that update holds the maintenance fence.
            claims = _claims((Authority.CONTROL_PLANE, Effect.MUTATE))
            safe = True
        elif path == "/retrieval":
            claims = _READ_CLAIMS
            safe = False
        else:
            raise RuntimeError(f"unclassified HTTP operation path: {path}")
        descriptors[operation_type] = _descriptor(
            operation_type,
            initiator=Initiator.HTTP,
            claims=claims,
            safe=safe,
            idempotency=Idempotency.IDEMPOTENT,
            daemon_memory_only=path in {ATTACH_ROUTE_ACQUIRE, ATTACH_ROUTE_RENEW, ATTACH_ROUTE_RELEASE},
        )
    descriptors[INTERNAL_OPERATION_TYPES["canonical-store-mutation"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
        claims=_STORE_WRITE_CLAIMS,
    )
    descriptors[INTERNAL_OPERATION_TYPES['runtime-update']] = _descriptor(
        INTERNAL_OPERATION_TYPES['runtime-update'],
        initiator=Initiator.INTERNAL,
        **_offline_spec(
            'daemon.activation',
            claims=_claims(
                (Authority.CONTROL_PLANE, Effect.MUTATE),
                (Authority.CONFIGURATION, Effect.MUTATE),
                (Authority.RUNTIME, Effect.REPLACE),
                (Authority.HOST_INTEGRATION, Effect.MUTATE),
                (Authority.CANONICAL_STORE, Effect.REPLACE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.KEY_MATERIAL, Effect.MUTATE),
            ),
        ),
    )
    descriptors[INTERNAL_OPERATION_TYPES['runtime-update-cleanup']] = _descriptor(
        INTERNAL_OPERATION_TYPES['runtime-update-cleanup'],
        initiator=Initiator.INTERNAL,
        claims=_claims(
            (Authority.RUNTIME, Effect.REPLACE),
            (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
        ),
        recovery=RecoveryKind.RETRY_FROM_START,
        idempotency=Idempotency.IDEMPOTENT,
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
        claims=_claims((Authority.CONFIGURATION, Effect.MUTATE), (Authority.CANONICAL_STORE, Effect.MUTATE)),
    )
    descriptors[INTERNAL_OPERATION_TYPES["import-project-links"]] = _descriptor(
        INTERNAL_OPERATION_TYPES["import-project-links"], initiator=Initiator.INTERNAL,
        claims=_claims((Authority.CONFIGURATION, Effect.OBSERVE), (Authority.CANONICAL_STORE, Effect.MUTATE)),
    )
    descriptors[
        INTERNAL_OPERATION_TYPES["memory-import-publication"]
    ] = _descriptor(
        INTERNAL_OPERATION_TYPES["memory-import-publication"],
        initiator=Initiator.INTERNAL,
        **_offline_spec(
            "memory.import.publication",
            claims=_claims(
                (Authority.CANONICAL_STORE, Effect.REPLACE),
                (Authority.INDEX_GENERATION, Effect.REPLACE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
                (Authority.CONTROL_PLANE, Effect.MUTATE),
            ),
            resource="model-heavy",
        ),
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
    of ``update.lock``. A rule with ``requires_readable_sentinel`` applies only
    when the state of every applicable scope is known.
    """

    permitted_claims: frozenset[AuthorityClaim]
    condition: Literal[
        "always", "dry_run_only", "active_update_only",
    ] = "always"
    requires_readable_sentinel: bool = False


def _permits(*pairs: tuple[Authority, Effect]) -> frozenset[AuthorityClaim]:
    return frozenset(_claims(*pairs))


_OBSERVE_PERMITTED = _permits((Authority.CONTROL_PLANE, Effect.OBSERVE))
_READ_PERMITTED = _permits(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
)
_KILL_SWITCH_PERMITTED = _permits((Authority.CONTROL_PLANE, Effect.MUTATE))
_DOCTOR_PERMITTED = _permits(
    (Authority.CONFIGURATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.OBSERVE),
    (Authority.INDEX_GENERATION, Effect.OBSERVE),
    (Authority.RUNTIME, Effect.OBSERVE),
    (Authority.HOST_INTEGRATION, Effect.OBSERVE),
    (Authority.CANONICAL_STORE, Effect.MUTATE),
    (Authority.RECOVERY_ARTIFACT, Effect.OBSERVE),
    (Authority.KEY_MATERIAL, Effect.OBSERVE),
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
# from the effects an operator needs while the fence holds. Everything absent here
# refuses at CLI dispatch, because a kill switch is only as strong as its
# least-covered entry point.
WHILE_DISABLED_POLICY: Mapping[str, WhileDisabledRule] = (
    _checked_while_disabled_policy({
        # The fence owners themselves: without these the switch has no undo.
        "daecore.cli.enable": WhileDisabledRule(_permits(
            (Authority.CONTROL_PLANE, Effect.MUTATE),
            (Authority.RUNTIME, Effect.REPLACE),
        )),
        "daecore.cli.disable": WhileDisabledRule(_KILL_SWITCH_PERMITTED),
        # A known disable must still let the operator take their saved memories out.
        # Export reads the store and key, writes the file and can reclaim disposable artifacts.
        "daecore.cli.memory.export": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.CANONICAL_STORE, Effect.OBSERVE),
                (Authority.KEY_MATERIAL, Effect.OBSERVE),
                (Authority.RECOVERY_ARTIFACT, Effect.DESTROY),
            ),
            requires_readable_sentinel=True,
        ),
        # Reporting the state the fence put the installation in.
        "daecore.cli.status": WhileDisabledRule(_READ_PERMITTED | _OBSERVE_PERMITTED),
        "daecore.cli.forget.status": WhileDisabledRule(_permits(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.OBSERVE),
        )),
        "daecore.cli.forget.undo": WhileDisabledRule(_permits(
            (Authority.CONFIGURATION, Effect.OBSERVE),
            (Authority.CANONICAL_STORE, Effect.MUTATE),
        )),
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
        "daecore.cli.doctor": WhileDisabledRule(_DOCTOR_PERMITTED),
        # Runtime replacement is the safe way out when the installed code can
        # no longer open already-upgraded data. Model preparation is part of
        # that replacement and cannot start the daemon or read user content.
        # The update adapter suppresses its normal restart while this fence is
        # present, so both operations preserve the disabled posture.
        "daecore.cli.update": WhileDisabledRule(
            _UPDATE_WHILE_DISABLED_PERMITTED,
        ),
        "daecore.cli.setup.accelerator": WhileDisabledRule(
            _UPDATE_WHILE_DISABLED_PERMITTED,
        ),
        "daecore.cli.setup.guide": WhileDisabledRule(_READ_PERMITTED | _OBSERVE_PERMITTED),
        # These are not general disabled-mode escapes. Dispatch admits them
        # only for a marked candidate child while this installation's live
        # updater still owns update.lock. Together they let an explicit update
        # converge host wiring and package-owned data without starting the
        # daemon or weakening ordinary command refusal.
        "daecore.cli.setup.check": WhileDisabledRule(
            _permits(
                (Authority.CONFIGURATION, Effect.OBSERVE),
                (Authority.HOST_INTEGRATION, Effect.OBSERVE),
            ),
            condition="active_update_only",
        ),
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
        # A kill switch must not trap the operator inside the installation.
        # Uninstall keeps its existing blast-radius-specific authority; each
        # row is an exact ceiling so a future expansion closes the exemption
        # at construction instead of silently widening it.
        "daecore.cli.uninstall.preview": WhileDisabledRule(_READ_PERMITTED),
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
        "daecore.cli.reports.sources": WhileDisabledRule(_READ_PERMITTED | _OBSERVE_PERMITTED),
    })
)


def while_disabled_permission(
    operation_type: str,
    *,
    dry_run: bool,
    active_update: bool = False,
    sentinel_readable: bool = True,
) -> bool:
    """Whether ``operation_type`` may run while a lifecycle sentinel is set."""
    rule = WHILE_DISABLED_POLICY.get(operation_type)
    if rule is None or (rule.requires_readable_sentinel and not sentinel_readable):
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
    if cmd == "memory":
        child = getattr(args, f"{cmd}_cmd", None)
        return f"{cmd} {child}".strip()
    return cmd


def operation_type_for_cli(args: Any) -> str:
    path = cli_entrypoint_path(args)
    known = CLI_ENTRYPOINT_OPERATION_TYPES.get(path)
    if known is None:
        return _op("cli", f"unknown {path or 'missing'}")
    base = _CLI_OPERATION_BASES[path]
    if base == 'daecore.cli.setup':
        if getattr(args, 'guide', False):
            return f'{base}.guide'
        if getattr(args, 'accelerator', None):
            return f'{base}.accelerator'
        if getattr(args, 'check', False):
            return f'{base}.check'
        if getattr(args, 'refresh_templates', False):
            return base
        return _cli_variant_type('setup', 'bootstrap')
    if _DYNAMIC_SUFFIXES.get(path) == ("", "preview"):
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else base
    if base in {"daecore.cli.store.relocate", "daecore.cli.memory.reclassify"}:
        return f"{base}.preview" if bool(getattr(args, "dry_run", False)) else f"{base}.apply"
    if base == "daecore.cli.sync":
        action = getattr(args, "sync_action", None)
        if action is not None and action not in {'connect', 'disconnect'}:
            return _op('cli', f'unknown sync {action}')
        if action in {"connect", "disconnect"}:
            suffix = "preview" if bool(getattr(args, "dry_run", False)) else "apply"
            return f"{base}.{action}.{suffix}"
        mode = str(getattr(args, "sync_mode", "manual") or "manual")
        return f"{base}.{mode}"
    if base == "daecore.cli.forget":
        target = getattr(args, "target", None)
        if target == "status":
            return f"{base}.status"
        if target == "undo":
            return f"{base}.undo"
        if bool(getattr(args, "dry_run", False)):
            return f"{base}.preview"
        return f"{base}.schedule"
    if base == "daecore.cli.uninstall":
        if bool(getattr(args, "dry_run", False)):
            return f"{base}.preview"
        return f"{base}.system"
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
    "WHILE_DISABLED_POLICY",
    "WhileDisabledRule",
    "background_initiator",
    "cli_entrypoint_path",
    "descriptor_for",
    "operation_type_for_cli",
    "policy_binding_for",
    "registry_generation",
    "while_disabled_permission",
]
