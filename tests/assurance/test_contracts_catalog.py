from __future__ import annotations

import importlib.util

import pytest

pytestmark = pytest.mark.ci


def _catalog_refs(catalog):
    refs = {item.ref for item in catalog.surface_ownership}
    refs.update(item.ref for item in catalog.exclusions)
    for capability in catalog.capabilities.values():
        refs.update(capability.entrypoint_refs)
        refs.update(capability.persisted_authority_refs)
    refs.update(f"provider:{item}" for item in catalog.provider_ids)
    refs.update(f"recipe:{item}" for item in catalog.recipe_ids)
    return refs


def _contracts():
    assert importlib.util.find_spec("daecore.assurance") is not None
    from daecore.assurance.contracts import (
        ApplicabilityPolicy,
        AssuranceArea,
        CapabilityContract,
        DoctorRequirement,
        EvidencePrivacyClass,
        FindingPolicy,
        FreshnessPolicy,
        HealthContract,
        MonitorPolicy,
        StandardEvidencePolicy,
    )

    return {
        "ApplicabilityPolicy": ApplicabilityPolicy,
        "AssuranceArea": AssuranceArea,
        "CapabilityContract": CapabilityContract,
        "DoctorRequirement": DoctorRequirement,
        "EvidencePrivacyClass": EvidencePrivacyClass,
        "FindingPolicy": FindingPolicy,
        "FreshnessPolicy": FreshnessPolicy,
        "HealthContract": HealthContract,
        "MonitorPolicy": MonitorPolicy,
        "StandardEvidencePolicy": StandardEvidencePolicy,
    }


def _fixture_contracts():
    c = _contracts()
    capability = c["CapabilityContract"](
        capability_id="example.runtime",
        owner="example",
        declaration_version=1,
        applicability=c["ApplicabilityPolicy"].REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id="example.runtime.activation",
        entrypoint_refs=("cli:example",),
        persisted_authority_refs=("authority:example_state",),
    )
    health = c["HealthContract"](
        health_id="example.runtime.health",
        capability_id=capability.capability_id,
        owner="example",
        public_name="Example runtime",
        area=c["AssuranceArea"].RUNTIME_CONFIGURATION,
        provider_id="example.runtime.provider",
        standard_evidence=c["StandardEvidencePolicy"].LIVE_BOUNDED,
        doctor_requirement=c["DoctorRequirement"].REQUIRED,
        monitor_policy=c["MonitorPolicy"](
            cadence_seconds=60,
            event_names=("example.changed",),
            durable_catch_up=True,
        ),
        freshness=c["FreshnessPolicy"](
            max_age_seconds=120,
            grace_seconds=60,
            heartbeat_seconds=30,
        ),
        finding_policy=c["FindingPolicy"](
            issue_namespace="example.runtime",
            missing_is_failure=True,
        ),
        repair_recipe_ids=("example.runtime.repair",),
        privacy_class=c["EvidencePrivacyClass"].CONTENT_FREE,
    )
    return capability, health


def test_catalog_digest_is_independent_of_declaration_order() -> None:
    from daecore.assurance.catalog import AssuranceCatalog

    first_capability, first_health = _fixture_contracts()
    second_capability = first_capability.__class__(
        capability_id="example.storage",
        owner="example",
        declaration_version=1,
        applicability=first_capability.applicability,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id="example.storage.activation",
        entrypoint_refs=("cli:storage-example",),
        persisted_authority_refs=("authority:storage_example",),
    )
    second_health = first_health.__class__(
        health_id="example.storage.health",
        capability_id=second_capability.capability_id,
        owner="example",
        public_name="Example storage",
        area=first_health.area,
        provider_id="example.storage.provider",
        standard_evidence=first_health.standard_evidence,
        doctor_requirement=first_health.doctor_requirement,
        monitor_policy=first_health.monitor_policy,
        freshness=first_health.freshness,
        finding_policy=first_health.finding_policy.__class__(
            issue_namespace="example.storage",
            missing_is_failure=True,
        ),
        repair_recipe_ids=("example.storage.repair",),
        privacy_class=first_health.privacy_class,
    )

    expected = AssuranceCatalog.build(
        capabilities=(first_capability, second_capability),
        health_contracts=(first_health, second_health),
        provider_ids=(
            first_health.provider_id,
            second_health.provider_id,
            first_capability.activation_probe_id,
            second_capability.activation_probe_id,
        ),
        recipe_ids=("example.runtime.repair", "example.storage.repair"),
    )
    reversed_catalog = AssuranceCatalog.build(
        capabilities=(second_capability, first_capability),
        health_contracts=(second_health, first_health),
        provider_ids=(
            second_health.provider_id,
            first_health.provider_id,
            second_capability.activation_probe_id,
            first_capability.activation_probe_id,
        ),
        recipe_ids=("example.storage.repair", "example.runtime.repair"),
    )

    assert reversed_catalog.digest == expected.digest
    assert tuple(reversed_catalog.capabilities) == (
        "example.runtime",
        "example.storage",
    )


def test_catalog_rejects_dangling_provider_and_recipe_links() -> None:
    from daecore.assurance.catalog import AssuranceCatalog, CatalogValidationError

    capability, health = _fixture_contracts()

    with pytest.raises(CatalogValidationError) as exc_info:
        AssuranceCatalog.build(
            capabilities=(capability,),
            health_contracts=(health,),
            provider_ids=(),
            recipe_ids=(),
        )

    assert "unknown provider" in str(exc_info.value)
    assert "unknown repair recipe" in str(exc_info.value)


def test_optional_capability_requires_a_closed_disabled_reason_set() -> None:
    c = _contracts()

    with pytest.raises(ValueError, match="disabled reason"):
        c["CapabilityContract"](
            capability_id="example.optional",
            owner="example",
            declaration_version=1,
            applicability=c["ApplicabilityPolicy"].OPTIONAL_EXPLICIT,
            allowed_disabled_reasons=frozenset(),
            activation_probe_id="example.optional.activation",
            entrypoint_refs=(),
            persisted_authority_refs=(),
        )


def test_assurance_areas_are_closed_and_stably_ordered() -> None:
    c = _contracts()

    assert tuple(area.value for area in c["AssuranceArea"]) == (
        "Runtime & configuration",
        "Models & acceleration",
        "Storage & encryption",
        "Memory lifecycle",
        "Index & retrieval",
        "Background services",
        "Monitoring & repair",
        "Host integrations",
        "Recovery",
    )


def test_builtin_catalog_covers_the_live_runtime_census() -> None:
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.census import collect_runtime_census

    catalog = build_builtin_catalog()
    actual = {item.ref for item in collect_runtime_census().items}
    declared = _catalog_refs(catalog)

    assert actual - declared == set()
    assert declared - actual == set()
    assert tuple(catalog.public_areas) == tuple(_contracts()["AssuranceArea"])


def test_the_census_declares_the_tables_each_store_schema_expects() -> None:
    from daecore.assurance.census import META_TABLES, STORE_TABLES
    from daecore.memory.canonical.store_schema import EXPECTED_ENCRYPTED_TABLES
    from daecore.storage.encrypted_meta_schema import EXPECTED_ENCRYPTED_META_TABLES

    assert STORE_TABLES == EXPECTED_ENCRYPTED_TABLES
    assert META_TABLES == EXPECTED_ENCRYPTED_META_TABLES


def test_census_rejects_a_new_unregistered_surface() -> None:
    from daecore.assurance.census import CensusItem, CensusKind, RuntimeCensus
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.census import collect_runtime_census

    census = RuntimeCensus((*collect_runtime_census().items,
                           CensusItem(CensusKind.CLI, "cli:future-command")))

    actual = {item.ref for item in census.items}
    declared = _catalog_refs(build_builtin_catalog())
    assert actual - declared == {"cli:future-command"}
    assert declared - actual == set()
