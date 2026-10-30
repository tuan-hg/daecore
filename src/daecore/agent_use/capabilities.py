"""Compiled, feature-owned capability guidance for operating agents.

Feature packages author only the semantic facts an agent cannot infer from
code: what a capability is for, when it helps, and when it does not.  The
compiler joins those declarations to the assurance catalog and operation
registry, so tool names, effects, and activation posture never become a second
hand-maintained product surface. CLI spellings stay on the CLI/help boundary;
the agent view records only whether an operator-mediated path exists.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from daecore.agent_use.features import INSTALLED_FEATURES, AgentFeatures

# The compact summary shares the MCP instruction block with the constitution
# identity and procedure and the common routes. The summary carries only what
# changes behaviour: each callable family's trigger and its tool names.
# Avoid-when guidance, the non-callable families, and the full constitution
# live on the resource. This budget, the block's fixed prefix and the routes
# must fit the block's own bound (`daecore.server.MCP_INSTRUCTIONS_MAX_BYTES`);
# a test pins the sum.
MAX_COMPACT_SUMMARY_BYTES = 975
MAX_CAPABILITY_RESOURCE_BYTES = 32_768
CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION = 2
CAPABILITY_RESOURCE_SCHEMA_VERSION = 2
TOOL_CONTRACT_VERSION = 10
RESULT_CONTRACTS_URI = 'daecore://contracts'


class _CapabilityDeclaration(Protocol):
    family_id: str
    capability_id: str
    title: str
    purpose: str
    use_when: str
    avoid_when: str


class AdoptionCatalogError(RuntimeError):
    """Feature guidance and the shipped product surface do not reconcile."""


class AdoptionPosture(str, Enum):
    CALLABLE = "callable"
    SUGGEST_ONLY = "suggest-only"
    REPORT_ONLY = "report-only"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class AgentOperation:
    operation_type: str
    authority_effects: tuple[str, ...]
    minimum_posture: str
    idempotency: str
    privacy_class: str

    def as_dict(self) -> dict[str, object]:
        return {
            "operation_type": self.operation_type,
            "authority_effects": list(self.authority_effects),
            "minimum_posture": self.minimum_posture,
            "idempotency": self.idempotency,
            "privacy_class": self.privacy_class,
        }


@dataclass(frozen=True, slots=True)
class AgentSurface:
    ref: str
    kind: str
    name: str
    delivery: AdoptionPosture
    operations: tuple[AgentOperation, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "name": self.name,
            "delivery": self.delivery.value,
            "operations": [item.as_dict() for item in self.operations],
        }

    def as_catalog_dict(self) -> dict[str, object]:
        """Exact static input for the digest, not the model-facing resource."""
        return {
            "ref": self.ref,
            **self.as_dict(),
        }


@dataclass(frozen=True, slots=True)
class AgentCapability:
    family_id: str
    capability_id: str
    title: str
    purpose: str
    use_when: str
    avoid_when: str
    applicability: str
    allowed_disabled_reasons: tuple[str, ...]
    posture: AdoptionPosture
    posture_reason: str
    operator_assisted: bool
    operator_authority_effects: tuple[str, ...]
    operator_minimum_postures: tuple[str, ...]
    operator_idempotency: tuple[str, ...]
    operator_privacy_classes: tuple[str, ...]
    surfaces: tuple[AgentSurface, ...]

    @property
    def mcp_tools(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.surfaces if item.kind == "mcp")

    def as_dict(self) -> dict[str, object]:
        return {
            "family_id": self.family_id,
            "capability_id": self.capability_id,
            "title": self.title,
            "purpose": self.purpose,
            "use_when": self.use_when,
            "avoid_when": self.avoid_when,
            "applicability": self.applicability,
            "allowed_disabled_reasons": list(self.allowed_disabled_reasons),
            "posture": self.posture.value,
            "posture_reason": self.posture_reason,
            "operator_assisted": self.operator_assisted,
            "operator_authority_effects": list(self.operator_authority_effects),
            "operator_minimum_postures": list(self.operator_minimum_postures),
            "operator_idempotency": list(self.operator_idempotency),
            "operator_privacy_classes": list(self.operator_privacy_classes),
            "surfaces": [item.as_dict() for item in self.surfaces],
        }


@dataclass(frozen=True, slots=True)
class AdoptionSnapshot:
    """Immutable package catalog plus an optional install-level posture view."""

    schema_version: int
    tool_contract_version: int
    catalog_digest: str
    assurance_catalog_digest: str
    operation_registry_generation: str
    intent_resolved: bool
    intent_status: str
    intent_revision: int | None
    capabilities: tuple[AgentCapability, ...]

    def capability(self, family_id: str) -> AgentCapability:
        for capability in self.capabilities:
            if capability.family_id == family_id:
                return capability
        raise KeyError(family_id)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "tool_contract_version": self.tool_contract_version,
            "result_contracts": {"uri": RESULT_CONTRACTS_URI},
            "catalog_digest": self.catalog_digest,
            "assurance_catalog_digest": self.assurance_catalog_digest,
            "operation_registry_generation": self.operation_registry_generation,
            "intent_resolved": self.intent_resolved,
            "intent_status": self.intent_status,
            "intent_revision": self.intent_revision,
            "health_scope": (
                "Capability health is not evaluated by this content-free catalog. "
                "Use the health tool or operator diagnostics; operation refusals remain "
                "authoritative."
            ),
            "posture_semantics": {
                AdoptionPosture.CALLABLE.value: (
                    "registered on the current Daecore MCP surface; ordinary runtime "
                    "guards and each tool contract still apply"
                ),
                AdoptionPosture.SUGGEST_ONLY.value: (
                    "an operator-mediated Daecore path exists, but this catalog does "
                    "not publish CLI spellings; use exact CLI help or a diagnostic"
                ),
                AdoptionPosture.REPORT_ONLY.value: (
                    "observable capability with no direct agent or operator action"
                ),
                AdoptionPosture.UNAVAILABLE.value: (
                    "disabled, not applicable, or not proven available in this installation"
                ),
            },
            "capabilities": [item.as_dict() for item in self.capabilities],
        }


def _operation(operation_type: str, registry: dict[str, Any]) -> AgentOperation:
    try:
        descriptor = registry[operation_type]
    except KeyError as exc:
        raise AdoptionCatalogError(
            f"agent surface links unknown operation {operation_type}"
        ) from exc
    return AgentOperation(
        operation_type=descriptor.operation_type,
        authority_effects=tuple(
            f"{claim.authority.value}:{claim.effect.value}"
            for claim in sorted(
                descriptor.authorities,
                key=lambda item: (item.authority.value, item.effect.value),
            )
        ),
        minimum_posture=descriptor.minimum_posture.value,
        idempotency=descriptor.idempotency.value,
        privacy_class=descriptor.privacy_class,
    )


def _surface(
    ref: str,
    *,
    mcp_operations: dict[str, str],
    operation_registry: dict[str, Any],
) -> AgentSurface | None:
    if not ref.startswith("mcp:"):
        return None
    name = ref.removeprefix("mcp:")
    operation_types = (mcp_operations[name],)
    return AgentSurface(
        ref=ref,
        kind="mcp",
        name=name,
        delivery=AdoptionPosture.CALLABLE,
        operations=tuple(
            _operation(operation_type, operation_registry)
            for operation_type in operation_types
        ),
    )


def _structural_posture(
    surfaces: tuple[AgentSurface, ...],
    *,
    operator_assisted: bool,
) -> AdoptionPosture:
    if surfaces:
        return AdoptionPosture.CALLABLE
    if operator_assisted:
        return AdoptionPosture.SUGGEST_ONLY
    return AdoptionPosture.REPORT_ONLY


def _operation_values(
    operations: tuple[AgentOperation, ...],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(sorted({
            effect
            for operation in operations
            for effect in operation.authority_effects
        })),
        tuple(sorted({operation.minimum_posture for operation in operations})),
        tuple(sorted({operation.idempotency for operation in operations})),
        tuple(sorted({operation.privacy_class for operation in operations})),
    )


def _catalog_payload(
    *,
    declarations: tuple[_CapabilityDeclaration, ...],
    capability_surfaces: dict[str, tuple[AgentSurface, ...]],
    capability_operator_operations: dict[str, tuple[AgentOperation, ...]],
    assurance_capabilities: dict[str, Any],
) -> dict[str, object]:
    return {
        "schema_version": CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION,
        "tool_contract_version": TOOL_CONTRACT_VERSION,
        "capabilities": [
            {
                "family_id": item.family_id,
                "capability_id": item.capability_id,
                "title": item.title,
                "purpose": item.purpose,
                "use_when": item.use_when,
                "avoid_when": item.avoid_when,
                "applicability": assurance_capabilities[
                    item.capability_id
                ].applicability.value,
                "allowed_disabled_reasons": sorted(
                    assurance_capabilities[
                        item.capability_id
                    ].allowed_disabled_reasons
                ),
                "surfaces": [
                    surface.as_catalog_dict()
                    for surface in capability_surfaces[item.capability_id]
                ],
                "operator_operations": [
                    operation.as_dict()
                    for operation in capability_operator_operations[item.capability_id]
                ],
            }
            for item in declarations
        ],
    }


def _require_exact_coverage(
    *,
    declarations: tuple[_CapabilityDeclaration, ...],
    assurance_capabilities: dict[str, Any],
    expected_mcp_tools: frozenset[str],
    expected_cli_commands: frozenset[str],
    registered_mcp_tools: Iterable[str] | None,
) -> None:
    errors: list[str] = []
    family_ids = [item.family_id for item in declarations]
    capability_ids = [item.capability_id for item in declarations]
    if len(family_ids) != len(set(family_ids)):
        errors.append("duplicate agent capability family")
    if len(capability_ids) != len(set(capability_ids)):
        errors.append("assurance capability has more than one agent declaration")
    declared_mcp = {
        ref.removeprefix("mcp:")
        for capability_id in capability_ids
        for ref in assurance_capabilities[capability_id].entrypoint_refs
        if ref.startswith("mcp:")
    }
    declared_cli = {
        ref.removeprefix("cli:")
        for capability_id in capability_ids
        for ref in assurance_capabilities[capability_id].entrypoint_refs
        if ref.startswith("cli:")
    }
    if declared_mcp != set(expected_mcp_tools):
        errors.append(
            "public MCP coverage mismatch "
            f"(missing={sorted(expected_mcp_tools - declared_mcp)}, "
            f"dangling={sorted(declared_mcp - expected_mcp_tools)})"
        )
    if declared_cli != set(expected_cli_commands):
        errors.append(
            "CLI coverage mismatch "
            f"(missing={sorted(expected_cli_commands - declared_cli)}, "
            f"dangling={sorted(declared_cli - expected_cli_commands)})"
        )
    if registered_mcp_tools is not None:
        registered_items = tuple(registered_mcp_tools)
        registered = set(registered_items)
        if len(registered_items) != len(registered):
            errors.append("registered MCP surface contains duplicate names")
        if registered != set(expected_mcp_tools):
            errors.append(
                "registered MCP surface mismatch "
                f"(missing={sorted(expected_mcp_tools - registered)}, "
                f"dangling={sorted(registered - expected_mcp_tools)})"
            )
    if errors:
        raise AdoptionCatalogError("; ".join(errors))


def _require_feature_owned_guidance(feature_declarations: tuple[Any, ...]) -> None:
    """Keep each guidance record beside the capability that owns it."""
    errors: list[str] = []
    for feature in feature_declarations:
        capability_ids = {item.capability_id for item in feature.capabilities}
        guidance_ids = [
            item.capability_id for item in feature.agent_capabilities
        ]
        missing = sorted(capability_ids - set(guidance_ids))
        foreign = sorted(set(guidance_ids) - capability_ids)
        if missing:
            errors.append(
                "feature bundle capabilities without agent guidance: "
                + ", ".join(missing)
            )
        if foreign:
            errors.append(
                "feature bundle contains guidance owned by another feature: "
                + ", ".join(foreign)
            )
    if errors:
        raise AdoptionCatalogError("; ".join(errors))


def build_adoption_snapshot(
    *,
    features: AgentFeatures = INSTALLED_FEATURES,
    resolve_install_intent: bool = False,
    home_dir: Path | str | None = None,
    registered_mcp_tools: Iterable[str] | None = None,
) -> AdoptionSnapshot:
    """Compile the complete agent capability view from shipped authorities.

    Static instruction construction leaves ``resolve_install_intent`` false
    and does no installation I/O. The on-demand MCP resource resolves explicit
    capability intent so optional features are never described as available
    merely because their code ships in the wheel.
    """
    from daecore.assurance_runtime.builtin import (
        build_catalog_from_declarations,
        builtin_feature_declarations,
    )
    from daecore.operations.registry import (
        CLI_ENTRYPOINT_OPERATION_TYPES,
        MCP_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
        registry_generation,
    )

    feature_declarations = builtin_feature_declarations()
    _require_feature_owned_guidance(feature_declarations)
    declarations = tuple(
        sorted(
            (
                item
                for feature in feature_declarations
                for item in feature.agent_capabilities
            ),
            key=lambda item: item.family_id,
        )
    )
    from daecore.assurance.catalog import CatalogValidationError

    try:
        assurance_catalog = build_catalog_from_declarations(feature_declarations)
    except CatalogValidationError as exc:
        raise AdoptionCatalogError(
            "feature capability declarations do not form a valid catalog"
        ) from exc
    assurance_capabilities = dict(assurance_catalog.capabilities)
    mcp_operations = dict(MCP_ENTRYPOINT_OPERATION_TYPES)
    cli_operations = dict(CLI_ENTRYPOINT_OPERATION_TYPES)
    operation_registry = dict(OPERATION_REGISTRY)

    _require_exact_coverage(
        declarations=declarations,
        assurance_capabilities=assurance_capabilities,
        expected_mcp_tools=frozenset(mcp_operations),
        expected_cli_commands=frozenset(cli_operations),
        registered_mcp_tools=registered_mcp_tools,
    )

    capability_surfaces: dict[str, tuple[AgentSurface, ...]] = {}
    capability_operator_operations: dict[str, tuple[AgentOperation, ...]] = {}
    for declaration in declarations:
        capability = assurance_capabilities[declaration.capability_id]
        surfaces: list[AgentSurface] = []
        for ref in capability.entrypoint_refs:
            try:
                surface = _surface(
                    ref,
                    mcp_operations=mcp_operations,
                    operation_registry=operation_registry,
                )
            except KeyError as exc:
                raise AdoptionCatalogError(
                    f"agent capability {declaration.family_id} links an unknown surface: {ref}"
                ) from exc
            if surface is not None:
                surfaces.append(surface)
        capability_surfaces[declaration.capability_id] = tuple(
            sorted(surfaces, key=lambda item: (item.kind, item.name))
        )
        operator_types = {
            operation_type
            for ref in capability.entrypoint_refs
            if ref.startswith("cli:")
            if features.classifier_installed or ref != "cli:memory reclassify"
            for operation_type in cli_operations[ref.removeprefix("cli:")]
        }
        capability_operator_operations[declaration.capability_id] = tuple(
            _operation(operation_type, operation_registry)
            for operation_type in sorted(operator_types)
        )

    generation = registry_generation()
    static_payload = _catalog_payload(
        declarations=declarations,
        capability_surfaces=capability_surfaces,
        capability_operator_operations=capability_operator_operations,
        assurance_capabilities=assurance_capabilities,
    )
    catalog_digest = hashlib.sha256(
        json.dumps(
            static_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    resolutions: dict[str, tuple[bool, bool, str]] = {}
    intent_status = "not-resolved"
    intent_revision: int | None = None
    if resolve_install_intent:
        from daecore.assurance.intent import (
            inspect_validated_intent_registry,
            resolve_capability_intent,
        )
        from daecore.paths import home

        resolved_home = Path(home_dir) if home_dir is not None else home()
        intent_load = inspect_validated_intent_registry(
            resolved_home,
            assurance_capabilities.values(),
        )
        intent = intent_load.registry
        intent_status = intent_load.status.value
        intent_revision = intent.revision
        for capability in assurance_capabilities.values():
            resolution = resolve_capability_intent(capability, intent)
            reason = resolution.reason_code
            if intent_status == "invalid":
                reason = (
                    "required_despite_invalid_intent_registry"
                    if capability.applicability.value == "required"
                    else "invalid_intent_registry"
                )
            resolutions[capability.capability_id] = (
                resolution.valid,
                resolution.applicable,
                reason,
            )

    capabilities: list[AgentCapability] = []
    for declaration in declarations:
        surfaces = capability_surfaces[declaration.capability_id]
        operator_operations = capability_operator_operations[
            declaration.capability_id
        ]
        operator_assisted = bool(operator_operations)
        (
            operator_effects,
            operator_postures,
            operator_idempotency,
            operator_privacy,
        ) = _operation_values(operator_operations)
        posture = _structural_posture(
            surfaces,
            operator_assisted=operator_assisted,
        )
        reason = "package-surface"
        if resolve_install_intent:
            valid, applicable, reason = resolutions[declaration.capability_id]
            if not valid or not applicable:
                posture = AdoptionPosture.UNAVAILABLE
        capabilities.append(
            AgentCapability(
                family_id=declaration.family_id,
                capability_id=declaration.capability_id,
                title=declaration.title,
                purpose=declaration.purpose,
                use_when=declaration.use_when,
                avoid_when=declaration.avoid_when,
                applicability=assurance_capabilities[
                    declaration.capability_id
                ].applicability.value,
                allowed_disabled_reasons=tuple(sorted(
                    assurance_capabilities[
                        declaration.capability_id
                    ].allowed_disabled_reasons
                )),
                posture=posture,
                posture_reason=reason,
                operator_assisted=operator_assisted,
                operator_authority_effects=operator_effects,
                operator_minimum_postures=operator_postures,
                operator_idempotency=operator_idempotency,
                operator_privacy_classes=operator_privacy,
                surfaces=surfaces,
            )
        )

    return AdoptionSnapshot(
        schema_version=CAPABILITY_RESOURCE_SCHEMA_VERSION,
        tool_contract_version=TOOL_CONTRACT_VERSION,
        catalog_digest=catalog_digest,
        assurance_catalog_digest=assurance_catalog.digest,
        operation_registry_generation=generation,
        intent_resolved=resolve_install_intent,
        intent_status=intent_status,
        intent_revision=intent_revision,
        capabilities=tuple(capabilities),
    )


def render_compact_capability_summary(snapshot: AdoptionSnapshot) -> str:
    """Render bounded discovery guidance; exact contracts stay on each tool."""
    callable_families = [
        item
        for item in snapshot.capabilities
        if item.mcp_tools and item.posture is AdoptionPosture.CALLABLE
    ]
    lines = [
        f"DAECORE CAPABILITY MAP · digest {snapshot.catalog_digest[:16]}",
        "Use a family when it materially helps:",
    ]
    for item in callable_families:
        read_tools = []
        change_tools = []
        for surface in item.surfaces:
            target = (
                change_tools
                if any(
                    effect.rsplit(":", 1)[-1] != "observe"
                    for operation in surface.operations
                    for effect in operation.authority_effects
                )
                else read_tools
            )
            target.append(f"`{surface.name}`")
        line = f"- {item.title}: {_sentence(item.use_when)}"
        if read_tools:
            line += " Read tools: " + ", ".join(read_tools) + "."
        if change_tools:
            line += (
                " Change tools (each tool's contract governs): "
                + ", ".join(change_tools)
                + "."
            )
        lines.append(line)
    lines.append(
        "Read `daecore://capabilities` for the full constitution and "
        "capability map."
    )
    rendered = "\n".join(lines) + "\n"
    size = len(rendered.encode("utf-8"))
    if size > MAX_COMPACT_SUMMARY_BYTES:
        raise AdoptionCatalogError(
            f"compiled capability summary exceeds its budget: {size} bytes "
            f"against {MAX_COMPACT_SUMMARY_BYTES}; shorten a family's use_when "
            "so the MCP instruction block stays within what Claude Code shows"
        )
    return rendered


# Call sequences for frequent memory jobs, rendered after the capability map.
# They only speed an agent up: hosts may cut or skip the instruction block, so
# every step here is also taught by the description of the tool it names.
COMMON_ROUTES = (
    "Prior decisions, reasons or lessons: `recall` one question; `inspect` any `shortened` item before "
    "relying on or editing it; if recall misses exact terms or returns a full 20, `browse` the key words.",
    'Every record holding given words or an identifier: `browse` with filters {"contains": "..."} and '
    'include ["totals"]; past about 60, narrow by date or workspace; follow `cursor` until none returns.',
    'What another host or model recorded: `browse` with filters {"created_by": {"client": "..."}} or '
    '{"created_by": {"model": "..."}}, newest first; `inspect` what matters.',
    'How a decision changed: `browse` order "oldest_first" with filters {"contains": "...", "state": '
    '"all"}, or `inspect` a corrected memory with include ["lineage"], then ["bodies"].',
    "Exact counts: `fetch_stats` with the same filters, grouped by up to two dimensions.",
    "What changed since the last session: `recent_context`, then `inspect` what matters.",
    'Where a memory came from: `inspect` it with include ["provenance", "events"]; a passage\'s source: '
    'include ["occurrence"]; what relies on a file: `explore_link` from its path with direction "incoming".',
    "A settled fact to keep: `remember` one fact with citations, searching first only for a material gap, "
    "then compare its `related_memories`.",
    "A wrong, stale or duplicated memory: `correct_memory` (`replace`, `retire` or `merge`) with each "
    "target's `memory_revision` from a whole read; right but incomplete: `annotate_memory`; changed "
    "evidence: `update_citations`; an accidental correction: `revert_correction` with its `corr_` id.",
    "A `support` flag: read the claim and check the source, then apply its repair block, or correct the "
    "claim if it is wrong.",
    "Empty, slow or refused retrieval: `health`; a lost write's result: repeat the identical call within "
    "the hour.",
)
# Routes that need the optional classifier's labels.
CLASSIFIER_ROUTES = (
    'Known traps or constraints before risky work: `browse` with filters {"label": "trap"} or '
    '{"label": "constraint"}.',
)


def render_common_routes(features: AgentFeatures) -> str:
    """The instruction block's routes; each tool's own description stays its full contract."""
    routes = (*COMMON_ROUTES, *(CLASSIFIER_ROUTES if features.classifier_installed else ()))
    lines = ["COMMON ROUTES (each tool's own description is its full contract):"]
    lines.extend(f"- {route}" for route in routes)
    return "\n".join(lines) + "\n"


def _sentence(value: str) -> str:
    return value if value.endswith((".", "?", "!")) else value + "."


__all__ = [
    "AdoptionCatalogError",
    "AdoptionPosture",
    "AdoptionSnapshot",
    "AgentCapability",
    "AgentOperation",
    "AgentSurface",
    "CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION",
    "CAPABILITY_RESOURCE_SCHEMA_VERSION",
    "CLASSIFIER_ROUTES",
    "COMMON_ROUTES",
    "MAX_CAPABILITY_RESOURCE_BYTES",
    "MAX_COMPACT_SUMMARY_BYTES",
    "build_adoption_snapshot",
    "render_common_routes",
    "render_compact_capability_summary",
]
