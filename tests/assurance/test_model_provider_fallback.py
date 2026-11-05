from __future__ import annotations


def _health(provider_id: str):
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return next(
        health
        for health in build_builtin_catalog().health_contracts.values()
        if health.provider_id == provider_id
    )


def test_unsupported_registered_reranker_is_typed_degradation() -> None:
    from daecore.doctor.render import message_for_reason
    from daecore.inference.assurance_provider import (
        ModelExecutionReport,
        ModelInferenceProvider,
        ModelInventory,
    )

    inventory = ModelInventory(
        configured_models=3,
        required_models=1,
        required_ready_models=1,
        ready_models=2,
        artifact_ready_models=2,
        classifier_ready=True,
        classifier_installed=True,
        reranker_applicable=False,
        valid_policy=True,
        identity_digest="a" * 64,
        work_bytes=1,
    )
    provider = ModelInferenceProvider(
        object(),
        inventory_supplier=lambda: inventory,
        execution_supplier=lambda _inventory: ModelExecutionReport(2, 0),
    )

    standard = provider.observe(_health(provider.provider_id))
    deep = provider.observe_campaign(_health(provider.provider_id), None)

    assert standard.verdict.value == deep.verdict.value == "warn"
    assert standard.reason_code == deep.reason_code == "reranker_provider_unavailable"
    assert deep.counts["probed_models"] == 2
    assert message_for_reason(standard.reason_code) == (
        "The reranker cannot run with the installed ONNX provider; "
        "search ranks results without it."
    )
    # The per-provider applicability matrix behind this verdict is pinned in
    # tests/inference/test_model_status.py (the status authority's own suite).
