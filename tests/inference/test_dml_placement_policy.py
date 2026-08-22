"""DirectML may borrow CPU only for a small, named control-op set."""
from pathlib import Path
from types import SimpleNamespace

from daecore.inference.assurance_provider import (
    _dml_profile_has_only_control_cpu_ops,
)


def _event(provider: str, op_name: str) -> dict:
    return {'args': {'provider': provider, 'op_name': op_name}}


def test_profile_requires_real_directml_work():
    assert not _dml_profile_has_only_control_cpu_ops([
        _event('CPUExecutionProvider', 'Shape'),
    ])


def test_profile_allows_named_cpu_control_ops_beside_directml_compute():
    assert _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
        _event('CPUExecutionProvider', 'Shape'),
        _event('CPUExecutionProvider', 'Reshape'),
    ])


def test_profile_rejects_substantive_cpu_compute():
    assert not _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
        _event('CPUExecutionProvider', 'Softmax'),
    ])


def test_prepare_reranker_runs_the_exact_graph_placement_probe(monkeypatch):
    from daecore.inference.model import prepare

    instance = SimpleNamespace(
        batch_size=2,
        required_provider='DmlExecutionProvider',
        weights_path='managed/model.onnx',
        rerank=lambda _query, passages, **_kwargs: [0.5] * len(passages),
    )
    monkeypatch.setattr(
        'daecore.inference.lora_reranker.make_reranker', lambda **_kw: instance,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
    )
    probes = []
    monkeypatch.setattr(
        'daecore.inference.assurance_provider._probe_onnx_graph',
        lambda path, providers: probes.append((Path(path), tuple(providers))) or True,
    )

    prepare.prepare_reranker('daecore/gte-reranker-modernbert')

    assert probes == [(
        Path('managed/model.onnx'),
        ('DmlExecutionProvider', 'CPUExecutionProvider'),
    )]
