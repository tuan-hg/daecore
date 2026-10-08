from __future__ import annotations

import json

import pytest


def _optional_capability():
    from daecore.assurance.contracts import ApplicabilityPolicy, CapabilityContract

    return CapabilityContract(
        capability_id="models.gpu-acceleration",
        owner="daecore.inference",
        declaration_version=1,
        applicability=ApplicabilityPolicy.OPTIONAL_EXPLICIT,
        allowed_disabled_reasons=frozenset({"hardware_unavailable", "operator_disabled"}),
        activation_probe_id="models.gpu-acceleration.activation",
        entrypoint_refs=(),
        persisted_authority_refs=(),
    )


def test_missing_registry_read_does_not_provision(tmp_path) -> None:
    from daecore.assurance.intent import read_intent_registry

    path = tmp_path / "missing" / "assurance-intent.json"

    registry = read_intent_registry(path)

    assert registry.revision == 0
    assert registry.records == {}
    assert registry.history == ()
    assert not path.exists()
    assert not path.parent.exists()


def test_compare_and_swap_preserves_every_accepted_revision(tmp_path) -> None:
    from daecore.assurance.intent import (
        ActivationIntent,
        StaleIntentRevisionError,
        read_intent_registry,
        write_capability_intent,
    )

    path = tmp_path / "assurance-intent.json"
    capability = _optional_capability()
    first = write_capability_intent(
        path,
        capability=capability,
        intent=ActivationIntent.DISABLED,
        reason_code="hardware_unavailable",
        source="setup",
        source_version="0.2.0",
        expected_revision=0,
    )
    second = write_capability_intent(
        path,
        capability=capability,
        intent=ActivationIntent.ENABLED,
        reason_code="operator_enabled",
        source="operator",
        source_version="0.2.0",
        expected_revision=1,
    )

    assert first.revision == 1
    assert second.revision == 2
    assert [item.registry_revision for item in second.history] == [1, 2]
    assert second.records[capability.capability_id].intent is ActivationIntent.ENABLED
    assert not path.with_suffix(".tmp").exists()
    assert json.loads(path.read_text(encoding="utf-8"))["registry_revision"] == 2

    with pytest.raises(StaleIntentRevisionError):
        write_capability_intent(
            path,
            capability=capability,
            intent=ActivationIntent.DISABLED,
            reason_code="operator_disabled",
            source="operator",
            source_version="0.2.0",
            expected_revision=1,
        )

    assert read_intent_registry(path) == second


def test_intent_rejects_unknown_reason_and_disabling_required_capability(tmp_path) -> None:
    from daecore.assurance.contracts import ApplicabilityPolicy, CapabilityContract
    from daecore.assurance.intent import ActivationIntent, write_capability_intent

    optional = _optional_capability()
    with pytest.raises(ValueError, match="reason"):
        write_capability_intent(
            tmp_path / "intent.json",
            capability=optional,
            intent=ActivationIntent.DISABLED,
            reason_code="made_up",
            source="operator",
            source_version="0.2.0",
            expected_revision=0,
        )

    required = CapabilityContract(
        capability_id="storage.encryption",
        owner="daecore.storage",
        declaration_version=1,
        applicability=ApplicabilityPolicy.REQUIRED,
        allowed_disabled_reasons=frozenset(),
        activation_probe_id="storage.encryption.activation",
        entrypoint_refs=(),
        persisted_authority_refs=(),
    )
    with pytest.raises(ValueError, match="required capability"):
        write_capability_intent(
            tmp_path / "intent.json",
            capability=required,
            intent=ActivationIntent.DISABLED,
            reason_code="operator_disabled",
            source="operator",
            source_version="0.2.0",
            expected_revision=0,
        )


def test_lifecycle_reconciliation_only_manages_its_declared_capabilities(tmp_path) -> None:
    from daecore.assurance.contracts import ApplicabilityPolicy, CapabilityContract
    from daecore.assurance.intent import (
        ActivationIntent,
        reconcile_lifecycle_intents,
        write_capability_intent,
    )

    first = _optional_capability()
    second = CapabilityContract(
        capability_id="host.integrations",
        owner="daecore.setup",
        declaration_version=1,
        applicability=ApplicabilityPolicy.OPTIONAL_EXPLICIT,
        allowed_disabled_reasons=frozenset({"no_supported_host", "operator_disabled"}),
        activation_probe_id="host.integrations.activation",
        entrypoint_refs=(),
        persisted_authority_refs=(),
    )
    path = tmp_path / "assurance-intent.json"
    existing = write_capability_intent(
        path,
        capability=first,
        intent=ActivationIntent.ENABLED,
        reason_code="operator_enabled",
        source="operator",
        source_version="0.2.0",
        expected_revision=0,
    )

    result = reconcile_lifecycle_intents(
        path,
        capabilities=(second, first),
        source="update",
        source_version="0.2.0",
        managed_capability_ids=frozenset({second.capability_id}),
    )

    assert result.revision == existing.revision + 1
    assert result.records[first.capability_id].intent is ActivationIntent.ENABLED
    assert result.records[second.capability_id].intent is ActivationIntent.DISABLED
    assert result.records[second.capability_id].reason_code == "operator_disabled"
    assert result.records[second.capability_id].source == "update"


def test_lifecycle_reconciliation_repairs_defaults_but_preserves_operator_choice(tmp_path) -> None:
    from daecore.assurance.intent import (
        ActivationIntent,
        reconcile_lifecycle_intents,
        write_capability_intent,
    )

    capability = _optional_capability()
    path = tmp_path / "assurance-intent.json"
    setup_default = write_capability_intent(
        path,
        capability=capability,
        intent=ActivationIntent.DISABLED,
        reason_code="operator_disabled",
        source="setup",
        source_version="0.2.0",
        expected_revision=0,
    )

    repaired = reconcile_lifecycle_intents(
        path,
        capabilities=(capability,),
        source="update",
        source_version="0.2.1",
        managed_capability_ids=frozenset({capability.capability_id}),
        enabled_capability_ids=frozenset({capability.capability_id}),
    )

    assert repaired.revision == setup_default.revision + 1
    assert repaired.records[capability.capability_id].intent is ActivationIntent.ENABLED
    assert repaired.records[capability.capability_id].source == "update"

    operator_choice = write_capability_intent(
        path,
        capability=capability,
        intent=ActivationIntent.DISABLED,
        reason_code="operator_disabled",
        source="operator",
        source_version="0.2.1",
        expected_revision=repaired.revision,
    )
    preserved = reconcile_lifecycle_intents(
        path,
        capabilities=(capability,),
        source="update",
        source_version="0.2.2",
        managed_capability_ids=frozenset({capability.capability_id}),
        enabled_capability_ids=frozenset({capability.capability_id}),
    )

    assert preserved == operator_choice


def test_builtin_update_scope_does_not_decide_host_integration_intent(tmp_path) -> None:
    from daecore.assurance.intent import ActivationIntent
    from daecore.assurance_runtime.builtin import reconcile_builtin_intents

    registry = reconcile_builtin_intents(
        source="update",
        source_version="0.2.0",
        home_dir=tmp_path,
        managed_capability_ids=frozenset({"models.acceleration"}),
        enabled_capability_ids=frozenset({"models.acceleration"}),
    )

    assert set(registry.records) == {"models.acceleration"}
    assert registry.records["models.acceleration"].intent is ActivationIntent.ENABLED


def test_missing_and_unknown_optional_intent_fail_closed(tmp_path) -> None:
    from daecore.assurance.intent import (
        IntentRegistry,
        resolve_capability_intent,
        validate_intent_registry,
    )

    capability = _optional_capability()
    missing = resolve_capability_intent(capability, IntentRegistry(0, {}, ()))
    assert not missing.valid
    assert missing.applicable
    assert missing.reason_code == "missing_intent"

    path = tmp_path / "assurance-intent.json"
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "registry_revision": 1,
            "history": [{
                "feature_id": "future.capability",
                "intent": "disabled",
                "reason_code": "operator_disabled",
                "source": "setup",
                "source_version": "0.2.0",
                "updated_at": "2026-08-14T00:00:00Z",
                "registry_revision": 1,
            }],
            "records": {
                "future.capability": {
                    "feature_id": "future.capability",
                    "intent": "disabled",
                    "reason_code": "operator_disabled",
                    "source": "setup",
                    "source_version": "0.2.0",
                    "updated_at": "2026-08-14T00:00:00Z",
                    "registry_revision": 1,
                }
            },
        }),
        encoding="utf-8",
    )
    from daecore.assurance.intent import read_intent_registry

    with pytest.raises(ValueError, match="unknown capabilities"):
        validate_intent_registry(read_intent_registry(path), (capability,))


def test_malformed_current_projection_is_rejected(tmp_path) -> None:
    from daecore.assurance.intent import read_intent_registry

    path = tmp_path / "assurance-intent.json"
    path.write_text(
        json.dumps({
            "schema_version": 1,
            "registry_revision": 1,
            "history": [{
                "feature_id": "models.gpu-acceleration",
                "intent": "disabled",
                "reason_code": "operator_disabled",
                "source": "setup",
                "source_version": "0.2.0",
                "updated_at": "2026-08-14T00:00:00Z",
                "registry_revision": 1,
            }],
            "records": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="accepted history"):
        read_intent_registry(path)
