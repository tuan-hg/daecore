"""Residency uses measured capacity and artifact-derived needs, without placement guesses."""
import json
from dataclasses import FrozenInstanceError, replace

import pytest

from daecore.inference.residency import (
    BuildClass,
    BuildMemory,
    ModelNeed,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
    decide,
    host_memory_shortfall_mb,
)
from tests._helpers.memory_capacity import capacity


def memory(*, host=10000, device=10000, embed=2000, classify=1000, scratch=100):
    return BuildMemory(capacity(host, provider='CPUExecutionProvider'),
                       capacity(device) if device != 'cpu' else None,
                       ModelNeed(embed, scratch), ModelNeed(classify, scratch),
                       ModelNeed(embed, scratch), ModelNeed(classify, scratch),
                       embedder_target='cpu' if device == 'cpu' else 'accelerator')


@pytest.mark.parametrize('build', list(BuildClass))
def test_exact_fit_uses_one_working_batch_with_both_models_resident(build):
    m = memory(host=3100, device=3100)
    assert decide(build, m).mode is ResidencyMode.CORESIDENT
    assert decide(build, replace(m, device=capacity(3099))).mode is ResidencyMode.SEQUENTIAL
    assert decide(build, replace(m, host=capacity(3099))).mode is ResidencyMode.SEQUENTIAL


@pytest.mark.parametrize('build', list(BuildClass))
@pytest.mark.parametrize('domain', ['host', 'device'])
def test_sequential_fit_and_measured_shortfall(build, domain):
    assert decide(build, memory(host=2100, device=2100)).mode is ResidencyMode.SEQUENTIAL
    expected = ResidencyMode.SEQUENTIAL if build is BuildClass.DELTA else ResidencyMode.OFFLINE_REQUIRED
    result = decide(build, replace(memory(host=2100, device=2100), **{domain: capacity(2099)}))
    assert result.mode is expected and result.pressure
    assert result.batch_cap == 1
    shortfall = 1 / (1 << 20) if domain == 'host' and build is not BuildClass.DELTA else None
    assert host_memory_shortfall_mb(result) == shortfall


@pytest.mark.parametrize('build', list(BuildClass))
@pytest.mark.parametrize('domain', ['host', 'device', 'artifact'])
def test_unknown_never_refuses_or_moves_the_model_to_cpu(build, domain):
    m = memory()
    if domain == 'artifact':
        m = replace(m, device_embedder=ModelNeed(None))
    else:
        m = replace(m, **{domain: capacity(None)})
    result = decide(build, m)
    assert result.mode is ResidencyMode.SEQUENTIAL
    assert result.embedder_target == 'accelerator' and result.batch_cap == 1
    assert result.capacity_unknown and result.host_shortfall_mb is None


def test_cpu_uses_the_same_capacity_without_fixed_two_or_four_gib_floor():
    result = decide(BuildClass.FULL, memory(host=2100, device='cpu'))
    assert result.mode is ResidencyMode.SEQUENTIAL and result.embedder_target == 'cpu'
    assert not result.pressure
    assert decide(BuildClass.FULL, memory(host=None, device='cpu')).batch_cap == 1
    assert decide(BuildClass.FULL, memory(host=2099, device='cpu')).mode is ResidencyMode.OFFLINE_REQUIRED


@pytest.mark.parametrize('override,expected', [('cpu', ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER),
    ('coresident', ResidencyMode.CORESIDENT), ('sequential', ResidencyMode.SEQUENTIAL),
    ('offline', ResidencyMode.OFFLINE_REQUIRED)])
def test_explicit_operator_override_is_retained_in_the_receipt(override, expected):
    result = decide(BuildClass.FULL, memory(host=0), override=override)
    assert result.mode is expected and result.override == override
    assert result.to_payload()['override'] == override
    assert result.pressure


def test_total_card_size_never_proves_coresidency():
    small = memory(host=10000, device=2100)
    large = replace(small, device=replace(small.device, total_bytes=128 << 30))
    assert decide(BuildClass.FULL, small).mode is decide(BuildClass.FULL, large).mode is ResidencyMode.SEQUENTIAL


def test_future_larger_model_changes_the_decision_without_a_constant_edit():
    assert decide(BuildClass.FULL, memory()).mode is ResidencyMode.CORESIDENT
    assert decide(BuildClass.FULL, memory(embed=10001)).mode is ResidencyMode.OFFLINE_REQUIRED


@pytest.mark.parametrize('override', [None, 'auto', '', 'unknown'])
def test_auto_and_unknown_overrides_decide_normally(override):
    result = decide(BuildClass.FULL, memory(), override=override)
    assert result.mode is ResidencyMode.CORESIDENT and result.rule == 'coresident-fit'
    assert result.override is None


def test_to_payload_is_json_safe_and_carries_the_evidence():
    evidence = memory(host=5000, device=4000)
    evidence = replace(evidence, host=replace(evidence.host, reserve_bytes=123),
                       device=replace(evidence.device, reserve_bytes=456))
    payload = decide(BuildClass.FULL, evidence).to_payload()
    assert json.loads(json.dumps(payload)) == payload
    assert type(payload['mode']) is str and payload['mode'] == 'coresident'
    assert type(payload['build_class']) is str and payload['build_class'] == 'full'
    assert payload['rule'] == 'coresident-fit' and payload['override'] is None
    assert payload['vram_reserve_mb'] == 456 / (1 << 20)
    assert payload['ram_reserve_mb'] == 123 / (1 << 20)
    assert payload['vram_free_mb'] == 4000 / (1 << 20)
    assert payload['ram_available_mb'] == 5000 / (1 << 20)
    assert not payload['capacity_unknown'] and not payload['pressure']


def test_escalation_error_exposes_decision_and_neutral_message():
    result = decide(BuildClass.COLD, memory(device=0))
    assert result.mode is ResidencyMode.OFFLINE_REQUIRED
    error = ResidencyEscalationRequired(result)
    assert isinstance(error, RuntimeError) and error.decision is result
    assert error.decision.rule == 'memory-insufficient'
    assert str(error) == result.reason and str(error)[0].isupper()
    assert not any(ch.isdigit() for ch in str(error))
    assert '/' not in str(error) and '\\' not in str(error)
    with pytest.raises(ResidencyEscalationRequired) as caught:
        raise error
    assert caught.value.decision is result


def test_build_class_and_mode_public_values():
    assert [value.name for value in BuildClass] == ['DELTA', 'FULL', 'COLD', 'CLASSIFIER_HEAVY']
    assert [value.name for value in ResidencyMode] == [
        'CORESIDENT', 'SEQUENTIAL', 'SEQUENTIAL_CPU_CLASSIFIER', 'OFFLINE_REQUIRED',
    ]
    assert BuildClass.DELTA.value == 'delta'
    assert ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER.value == 'sequential-cpu-classifier'


def test_decide_returns_frozen_decision():
    result = decide(BuildClass.FULL, memory())
    assert isinstance(result, ResidencyDecision)
    with pytest.raises(FrozenInstanceError):
        result.mode = ResidencyMode.OFFLINE_REQUIRED


def test_residency_env_vars_are_registered():
    from daecore import envconf
    spec = envconf.REGISTRY['DAECORE_RESIDENCY']
    assert spec.type_ is str and spec.default == 'auto'
    assert spec.owner is envconf.OwnerCategory.SEARCH
    assert 'DAECORE_VRAM_RESERVE_MB' not in envconf.REGISTRY
    for name in ('DAECORE_RAM_RESERVE_MB',):
        spec = envconf.REGISTRY[name]
        assert spec.type_ is int and spec.default == 0
        assert spec.owner is envconf.OwnerCategory.SEARCH
