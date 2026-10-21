"""Feature-owned agent capability compilation and posture resolution."""
from __future__ import annotations

import dataclasses
import inspect
import re

import pytest

from daecore.agent_use import capabilities as capabilities_module
from daecore.agent_use.capabilities import (
    MAX_COMPACT_SUMMARY_BYTES,
    AdoptionCatalogError,
    AdoptionPosture,
    build_adoption_snapshot,
    render_compact_capability_summary,
)
from daecore.assurance.contracts import AgentCapabilityDeclaration
from daecore.assurance.intent import (
    ActivationIntent,
    intent_registry_path,
    write_capability_intent,
)
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.operations.registry import (
    CLI_ENTRYPOINT_OPERATION_TYPES,
    MCP_ENTRYPOINT_OPERATION_TYPES,
    OPERATION_REGISTRY,
)
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES


def _surface_names(snapshot, kind: str) -> list[str]:
    return [
        surface.name
        for capability in snapshot.capabilities
        for surface in capability.surfaces
        if surface.kind == kind
    ]


def test_every_shipped_capability_has_one_semantic_declaration() -> None:
    snapshot = build_adoption_snapshot()
    catalog = build_builtin_catalog()
    assert {item.capability_id for item in snapshot.capabilities} == set(
        catalog.capabilities
    )
    assert len(snapshot.capabilities) == len(
        {item.family_id for item in snapshot.capabilities}
    )
    for capability in snapshot.capabilities:
        assert capability.purpose
        assert capability.use_when
        assert capability.avoid_when
        assert capability.applicability in {"required", "optional_explicit"}


def test_semantic_declaration_requires_positive_and_negative_boundaries() -> None:
    values = {
        "family_id": "example.family",
        "capability_id": "example.capability",
        "title": "Example",
        "purpose": "Explain one example capability.",
        "use_when": "the example can materially help.",
        "avoid_when": "the example does not apply.",
    }
    for field in ("purpose", "use_when", "avoid_when"):
        with pytest.raises(ValueError, match=field):
            AgentCapabilityDeclaration(**(values | {field: ""}))


def test_missing_feature_guidance_fails_closed(monkeypatch) -> None:
    from daecore.assurance_runtime import builtin

    declarations = builtin.builtin_feature_declarations()
    first = dataclasses.replace(declarations[0], agent_capabilities=())
    monkeypatch.setattr(
        builtin,
        "builtin_feature_declarations",
        lambda: (first, *declarations[1:]),
    )
    with pytest.raises(
        AdoptionCatalogError,
        match="feature bundle capabilities without agent guidance",
    ):
        build_adoption_snapshot()


def test_guidance_cannot_move_outside_its_owning_feature(monkeypatch) -> None:
    from daecore.assurance_runtime import builtin

    declarations = builtin.builtin_feature_declarations()
    owner, recipient, *remaining = declarations
    moved = owner.agent_capabilities[0]
    owner = dataclasses.replace(owner, agent_capabilities=owner.agent_capabilities[1:])
    recipient = dataclasses.replace(
        recipient,
        agent_capabilities=(*recipient.agent_capabilities, moved),
    )
    monkeypatch.setattr(
        builtin,
        "builtin_feature_declarations",
        lambda: (owner, recipient, *remaining),
    )
    with pytest.raises(
        AdoptionCatalogError,
        match="guidance owned by another feature",
    ):
        build_adoption_snapshot()


def test_a_family_whose_tools_only_read_promises_no_change() -> None:
    """An agent reaching a family only through read tools is not offered control."""
    for item in build_adoption_snapshot().capabilities:
        effects = {
            effect.rsplit(":", 1)[-1]
            for surface in item.surfaces if surface.kind == "mcp"
            for operation in surface.operations
            for effect in operation.authority_effects
        }
        if item.mcp_tools and effects <= {"observe"}:
            words = f"{item.title} {item.use_when}".lower()
            assert "change" not in words and "control" not in words, item.family_id


def test_tool_surfaces_and_operator_path_presence_are_derived_exactly() -> None:
    snapshot = build_adoption_snapshot()
    mcp_names = _surface_names(snapshot, "mcp")
    assert len(mcp_names) == len(set(mcp_names))
    assert set(mcp_names) == set(PUBLIC_MCP_TOOL_NAMES)
    assert set(mcp_names) == set(MCP_ENTRYPOINT_OPERATION_TYPES)
    catalog = build_builtin_catalog()
    declared_cli = {
        ref.removeprefix("cli:")
        for capability in catalog.capabilities.values()
        for ref in capability.entrypoint_refs
        if ref.startswith("cli:")
    }
    assert declared_cli == set(CLI_ENTRYPOINT_OPERATION_TYPES)
    by_capability = {
        item.capability_id: item for item in snapshot.capabilities
    }
    for capability_id, contract in catalog.capabilities.items():
        assert by_capability[capability_id].operator_assisted is any(
            ref.startswith("cli:") for ref in contract.entrypoint_refs
        )
    assert all(
        surface.kind == "mcp"
        for capability in snapshot.capabilities
        for surface in capability.surfaces
    )


def test_surface_effects_come_from_the_operation_registry() -> None:
    snapshot = build_adoption_snapshot()
    for capability in snapshot.capabilities:
        for surface in capability.surfaces:
            assert surface.kind == "mcp"
            assert surface.delivery is AdoptionPosture.CALLABLE
            expected_types = (MCP_ENTRYPOINT_OPERATION_TYPES[surface.name],)
            assert tuple(item.operation_type for item in surface.operations) == expected_types
            assert surface.as_dict()["operations"] == [
                operation.as_dict() for operation in surface.operations
            ]
            for operation in surface.operations:
                descriptor = OPERATION_REGISTRY[operation.operation_type]
                assert operation.minimum_posture == descriptor.minimum_posture.value
                assert operation.idempotency == descriptor.idempotency.value
                assert operation.privacy_class == descriptor.privacy_class
                assert operation.authority_effects == tuple(
                    f"{claim.authority.value}:{claim.effect.value}"
                    for claim in sorted(
                        descriptor.authorities,
                        key=lambda item: (item.authority.value, item.effect.value),
                    )
                )


def test_registered_tool_drift_refuses_the_catalog() -> None:
    missing = set(PUBLIC_MCP_TOOL_NAMES) - {"remember"}
    with pytest.raises(AdoptionCatalogError, match="registered MCP surface mismatch"):
        build_adoption_snapshot(registered_mcp_tools=missing)


def test_duplicate_registered_tools_refuse_the_catalog() -> None:
    duplicated = [*PUBLIC_MCP_TOOL_NAMES, "health"]
    with pytest.raises(AdoptionCatalogError, match="duplicate names"):
        build_adoption_snapshot(registered_mcp_tools=duplicated)


def test_catalog_digest_and_compact_summary_are_stable_and_bounded() -> None:
    first = build_adoption_snapshot()
    second = build_adoption_snapshot()
    assert first.catalog_digest == second.catalog_digest
    assert re.fullmatch(r"[0-9a-f]{64}", first.catalog_digest)

    summary = render_compact_capability_summary(first)
    assert len(summary.encode("utf-8")) <= MAX_COMPACT_SUMMARY_BYTES
    assert first.catalog_digest[:16] in summary
    assert "daecore://capabilities" in summary
    for name in PUBLIC_MCP_TOOL_NAMES:
        assert summary.count(f"`{name}`") == 1
    recall_line = next(
        line for line in summary.splitlines() if line.startswith("- Continuity recall:")
    )
    assert "Read tools: `browse`, `recall`, `recent_context`." in recall_line
    assert "Change tools" not in recall_line
    # Avoid-when guidance and the non-callable families live on the resource;
    # the summary shares a size-cut instruction window with the procedure.
    assert "Avoid when" not in summary
    assert "Additional shipped families" not in summary


def test_resource_and_digest_schema_versions_are_independent(monkeypatch) -> None:
    baseline = build_adoption_snapshot()

    monkeypatch.setattr(
        capabilities_module,
        'CAPABILITY_RESOURCE_SCHEMA_VERSION',
        baseline.schema_version + 1,
    )
    resource_change = build_adoption_snapshot()
    assert resource_change.schema_version == baseline.schema_version + 1
    assert resource_change.catalog_digest == baseline.catalog_digest

    monkeypatch.setattr(
        capabilities_module,
        'CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION',
        capabilities_module.CAPABILITY_CATALOG_DIGEST_SCHEMA_VERSION + 1,
    )
    digest_change = build_adoption_snapshot()
    assert digest_change.schema_version == resource_change.schema_version
    assert digest_change.catalog_digest != resource_change.catalog_digest


def test_memory_guidance_matches_the_typed_annotation_contract() -> None:
    memory = build_adoption_snapshot().capability("memory.stewardship")
    assert "owned or imported memory" in memory.purpose
    assert "owned or imported memory needs additional context" in memory.use_when
    assert "corpus evidence" in memory.avoid_when
    assert "mirrored evidence" not in memory.avoid_when

    from daecore.server.tools.correction import annotate_memory

    tool_contract = inspect.getdoc(annotate_memory) or ""
    for reference_kind in ("`mem_`", "`imp_`", "`corp_`"):
        assert reference_kind in tool_contract
    assert "wrong or stale" in tool_contract
    assert "supersede_memory" in tool_contract
    assert "canonical" not in tool_contract
    assert "expertise_canonical" not in tool_contract


def test_summary_uses_resolved_posture_not_required_applicability() -> None:
    baseline = build_adoption_snapshot()
    recall = baseline.capability("continuity.recall")
    unavailable = dataclasses.replace(recall, posture=AdoptionPosture.UNAVAILABLE)
    unavailable_snapshot = dataclasses.replace(
        baseline,
        capabilities=tuple(
            unavailable if item.family_id == recall.family_id else item
            for item in baseline.capabilities
        ),
    )
    assert "`recall`" not in render_compact_capability_summary(
        unavailable_snapshot
    )

    optional = dataclasses.replace(
        recall,
        applicability="optional_explicit",
        posture=AdoptionPosture.CALLABLE,
    )
    optional_snapshot = dataclasses.replace(
        baseline,
        capabilities=tuple(
            optional if item.family_id == recall.family_id else item
            for item in baseline.capabilities
        ),
    )
    assert "`recall`" in render_compact_capability_summary(optional_snapshot)


def test_summary_omits_the_additional_line_when_every_family_is_callable() -> None:
    baseline = build_adoption_snapshot()
    all_callable = dataclasses.replace(
        baseline,
        capabilities=tuple(
            item
            for item in baseline.capabilities
            if item.posture is AdoptionPosture.CALLABLE
        ),
    )
    summary = render_compact_capability_summary(all_callable)
    assert "Additional shipped families" not in summary
    assert ": ." not in summary


def test_summary_budget_is_enforced_by_the_renderer() -> None:
    baseline = build_adoption_snapshot()
    recall = baseline.capability("continuity.recall")
    oversized = dataclasses.replace(
        baseline,
        capabilities=tuple(
            dataclasses.replace(
                recall,
                family_id=f"continuity.recall-{index}",
                title=f"Continuity recall {index}",
            )
            for index in range(100)
        ),
    )
    with pytest.raises(AdoptionCatalogError, match="summary exceeds its budget"):
        render_compact_capability_summary(oversized)


def test_summary_owns_fragment_punctuation_instead_of_trusting_declarations() -> None:
    baseline = build_adoption_snapshot()
    recall = dataclasses.replace(
        baseline.capability("continuity.recall"),
        use_when="Evidence can materially help",
        avoid_when="No continuity evidence is needed",
    )
    snapshot = dataclasses.replace(baseline, capabilities=(recall,))
    summary = render_compact_capability_summary(snapshot)
    assert "- Continuity recall: Evidence can materially help. Read tools:" in summary
    assert "No continuity evidence is needed" not in summary


def test_catalog_digest_changes_only_for_agent_relevant_contracts(monkeypatch) -> None:
    from daecore.assurance_runtime import builtin

    baseline = build_adoption_snapshot()
    declarations = builtin.builtin_feature_declarations()
    first = declarations[0]
    health = first.health_contracts[0]
    changed_freshness = dataclasses.replace(
        health.freshness,
        max_age_seconds=health.freshness.max_age_seconds + 1,
    )
    changed_health = dataclasses.replace(health, freshness=changed_freshness)
    health_only = dataclasses.replace(
        first,
        health_contracts=(changed_health, *first.health_contracts[1:]),
    )
    monkeypatch.setattr(
        builtin,
        "builtin_feature_declarations",
        lambda: (health_only, *declarations[1:]),
    )
    health_candidate = build_adoption_snapshot()
    assert health_candidate.assurance_catalog_digest != baseline.assurance_catalog_digest
    assert health_candidate.catalog_digest == baseline.catalog_digest

    guidance = first.agent_capabilities[0]
    changed_guidance = dataclasses.replace(
        guidance,
        use_when=guidance.use_when + " Evidence must affect the task.",
    )
    guidance_first = dataclasses.replace(
        first,
        agent_capabilities=(changed_guidance, *first.agent_capabilities[1:]),
    )
    monkeypatch.setattr(
        builtin,
        "builtin_feature_declarations",
        lambda: (guidance_first, *declarations[1:]),
    )
    assert build_adoption_snapshot().catalog_digest != baseline.catalog_digest


def test_unshipped_mechanisms_never_enter_agent_discovery() -> None:
    snapshot = build_adoption_snapshot()
    serialized = str(snapshot.as_dict()).lower()
    for name in ("near-duplicate shadow", "session token budget"):
        assert name not in serialized


def test_runtime_posture_fails_closed_for_unproven_optional_features(tmp_path) -> None:
    snapshot = build_adoption_snapshot(
        resolve_install_intent=True,
        home_dir=tmp_path,
    )
    assert snapshot.intent_resolved
    assert snapshot.intent_status == "absent"
    assert snapshot.intent_revision == 0
    assert snapshot.capability("host.integration").posture is AdoptionPosture.UNAVAILABLE
    assert snapshot.capability("host.integration").posture_reason == "missing_intent"
    assert snapshot.capability("models.acceleration").posture is AdoptionPosture.UNAVAILABLE
    assert snapshot.capability("continuity.recall").posture is AdoptionPosture.CALLABLE
    event_integrity = snapshot.capability("event.integrity")
    assert event_integrity.posture is AdoptionPosture.REPORT_ONLY
    assert event_integrity.operator_assisted is False


def test_invalid_intent_is_not_misreported_as_merely_missing(tmp_path) -> None:
    intent_registry_path(tmp_path).write_text("not json", encoding="utf-8")
    snapshot = build_adoption_snapshot(
        resolve_install_intent=True,
        home_dir=tmp_path,
    )
    assert snapshot.intent_status == "invalid"
    host = snapshot.capability("host.integration")
    assert host.posture is AdoptionPosture.UNAVAILABLE
    assert host.posture_reason == "invalid_intent_registry"
    required = snapshot.capability("continuity.recall")
    assert required.posture is AdoptionPosture.CALLABLE
    assert required.posture_reason == "required_despite_invalid_intent_registry"


def test_explicit_intent_restores_the_structural_delivery_posture(tmp_path) -> None:
    catalog = build_builtin_catalog()
    path = intent_registry_path(tmp_path)
    registry = write_capability_intent(
        path,
        capability=catalog.capabilities["host.integrations"],
        intent=ActivationIntent.ENABLED,
        reason_code="operator_enabled",
        source="operator",
        source_version="test",
        expected_revision=0,
    )
    write_capability_intent(
        path,
        capability=catalog.capabilities["models.acceleration"],
        intent=ActivationIntent.ENABLED,
        reason_code="operator_enabled",
        source="operator",
        source_version="test",
        expected_revision=registry.revision,
    )

    snapshot = build_adoption_snapshot(
        resolve_install_intent=True,
        home_dir=tmp_path,
    )
    assert snapshot.capability("host.integration").posture is AdoptionPosture.SUGGEST_ONLY
    assert snapshot.capability("models.acceleration").posture is AdoptionPosture.REPORT_ONLY
    assert snapshot.capability("models.acceleration").posture_reason == "operator_enabled"
    assert snapshot.intent_revision == 2


def test_full_payload_explains_posture_without_claiming_execution() -> None:
    payload = build_adoption_snapshot().as_dict()
    assert "health is not evaluated" in payload["health_scope"]
    semantics = payload["posture_semantics"]
    assert "registered on the current Daecore MCP surface" in semantics["callable"]
    assert "does not publish CLI spellings" in semantics["suggest-only"]
    assert "no direct agent or operator action" in semantics["report-only"]
    assert "not proven available" in semantics["unavailable"]
