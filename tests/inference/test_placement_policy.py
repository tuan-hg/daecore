"""An accelerated realization may borrow CPU only for tiny shape/control work.

DirectML and CUDA both leave shape assembly and mask construction on CPU. The
proof keeps that an allowance, never a whole-graph fallback, and candidate
preparation runs it on the exact graph and chain a realization serves.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.assurance_provider import (
    _placement_profiled_provider,
    _profile_placement_failure,
)

DML = 'DmlExecutionProvider'
CUDA = 'CUDAExecutionProvider'
CPU = 'CPUExecutionProvider'


def _event(provider: str, op_name: str) -> dict:
    return {'args': {'provider': provider, 'op_name': op_name}}


def _shape_event(op_name: str) -> dict:
    return {
        'args': {
            'provider': CPU,
            'op_name': op_name,
            'input_type_shape': [{'int64': [3]}],
            'output_type_shape': [{'int64': [3]}],
        },
    }


@pytest.mark.parametrize('accelerated', [DML, CUDA])
def test_profile_requires_real_work_on_the_accelerated_provider(accelerated):
    assert _profile_placement_failure([_shape_event('Concat')], accelerated) == (
        f'no node ran on {accelerated}'
    )


@pytest.mark.parametrize('accelerated', [DML, CUDA])
def test_profile_allows_tiny_shape_ops_beside_accelerated_compute(accelerated):
    assert _profile_placement_failure([
        _event(accelerated, 'MatMul'),
        _shape_event('Concat'),
        _shape_event('Reshape'),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', [DML, CUDA])
def test_profile_rejects_substantive_cpu_compute(accelerated):
    assert _profile_placement_failure([
        _event(accelerated, 'MatMul'),
        _event(CPU, 'Softmax'),
    ], accelerated) == 'Softmax ran on CPU'


def test_profile_rejects_work_on_a_provider_outside_the_proved_chain():
    """DirectML nodes prove nothing about a CUDA chain, and vice versa."""
    assert _profile_placement_failure([_event(DML, 'MatMul')], CUDA) == (
        f'MatMul ran on {DML}, outside the proved chain'
    )


def test_only_accelerated_lead_providers_are_profiled():
    assert _placement_profiled_provider([DML, CPU]) == DML
    assert _placement_profiled_provider([CUDA, CPU]) == CUDA
    assert _placement_profiled_provider([CPU]) is None
    assert _placement_profiled_provider([]) is None


def _reranker_instance(required: str, *, cpu_allowance: bool = True):
    return SimpleNamespace(
        batch_size=2,
        required_provider=required,
        include_cpu_control_provider=cpu_allowance,
        weights_path='managed/model.onnx',
        rerank=lambda _query, passages, **_kwargs: [0.5] * len(passages),
    )


def _serve(monkeypatch, instance, required: str, failure: str | None, probes):
    monkeypatch.setattr(
        'daecore.inference.lora_reranker.make_reranker', lambda **_kw: instance,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers', lambda: [required, CPU],
    )
    monkeypatch.setattr(
        'daecore.inference.assurance_provider.placement_failure',
        lambda path, providers: (
            probes.append((Path(path), tuple(providers))) or failure
        ),
    )


@pytest.mark.parametrize('required', [DML, CUDA])
def test_prepare_reranker_proves_the_declared_chain_on_the_served_graph(
    monkeypatch, required,
):
    from daecore.inference.model import prepare

    probes = []
    _serve(monkeypatch, _reranker_instance(required), required, None, probes)

    prepare.prepare_reranker('daecore/gte-reranker-modernbert')

    assert probes == [(Path('managed/model.onnx'), (required, CPU))]


def test_prepare_reranker_proves_a_strict_realization_without_cpu(monkeypatch):
    """A realization that declares no CPU allowance is proved without one."""
    from daecore.inference.model import prepare

    probes = []
    _serve(
        monkeypatch,
        _reranker_instance(CUDA, cpu_allowance=False),
        CUDA,
        None,
        probes,
    )

    prepare.prepare_reranker('daecore/gte-reranker-modernbert')

    assert probes == [(Path('managed/model.onnx'), (CUDA,))]


@pytest.mark.parametrize('required, label', [(DML, 'DirectML'), (CUDA, 'CUDA')])
def test_prepare_reranker_refuses_with_the_probe_reason(
    monkeypatch, required, label,
):
    from daecore.inference.model import prepare

    _serve(
        monkeypatch, _reranker_instance(required), required, 'Softmax ran on CPU', [],
    )

    with pytest.raises(
        RuntimeError, match=f'reranker {label} placement probe: Softmax ran on CPU',
    ):
        prepare.prepare_reranker('daecore/gte-reranker-modernbert')
