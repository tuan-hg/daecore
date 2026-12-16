"""Vulkan must score with the packaged Ettin graph, whose masks hold at every token width."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import providers
from daecore.inference import vulkan_scorer as scoring
from daecore.inference.roles import lora_reranker
from daecore.model_ids import RERANKER_MODEL_ID
from daecore.runtime_contracts import ONNX_RUNTIME_VERSION, WEBGPU_PROVIDER
from tests._helpers.simulated_host import simulate_host

VULKAN = [WEBGPU_PROVIDER, 'CPUExecutionProvider']
CPU = ['CPUExecutionProvider']


class Options(dict):
    add_session_config_entry = dict.__setitem__


@pytest.fixture
def export(tmp_path, monkeypatch):
    """A small stand-in for the registered export, opened through the real selection."""
    source = tmp_path / 'bundle' / 'model.vulkan.onnx'
    source.parent.mkdir()
    source.write_bytes(b'registered export')
    package = tmp_path / 'package'
    package.mkdir()
    (package / scoring.GRAPH).write_bytes(b'corrected graph')
    monkeypatch.setattr(scoring, 'PACKAGE', package)
    monkeypatch.setattr(scoring, 'SOURCE_SIZE', source.stat().st_size)
    monkeypatch.setattr(scoring, 'SOURCE_SHA256', hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(scoring, 'GRAPH_SHA256', hashlib.sha256(b'corrected graph').hexdigest())
    # Attaching the plugin needs the plugin installed. The choice of graph does not.
    monkeypatch.setattr(providers, 'session_arguments', lambda _chain, *, options, cuda_memory_limit_bytes: {'sess_options': options})
    simulate_host(monkeypatch, 'linux')
    return source


def _open(path, chain):
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda graph, **kw: (graph, kw))
    return providers.create_session(runtime, path, chain, Options, None)


def test_packaged_graph_belongs_to_the_registered_export():
    spec = lora_reranker.RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    source = next(a for a in spec.artifacts if a.local_path == scoring.SOURCE)
    assert (source.source_sha256, source.download_bytes) == (scoring.SOURCE_SHA256, scoring.SOURCE_SIZE)
    data = (scoring.PACKAGE / scoring.GRAPH).read_bytes()
    assert hashlib.sha256(data).hexdigest() == scoring.GRAPH_SHA256
    assert b'pkg.torch.onnx.stack_trace' not in data


def test_vulkan_opens_the_packaged_graph_with_the_bundle_weights(export):
    (graph, arguments), scorer = _open(export, VULKAN)
    assert (graph, scorer) == (b'corrected graph', scoring.SCORER)
    assert arguments['sess_options']['session.model_external_initializers_file_folder_path'] == str(export.parent)


@pytest.mark.parametrize('case', ['cpu', 'metal', 'another model'])
def test_every_other_route_keeps_the_file_it_was_given(export, monkeypatch, case):
    if case == 'metal':
        simulate_host(monkeypatch, 'darwin')
    if case == 'another model':
        export.write_bytes(b'embedding exports')
    (graph, _), scorer = _open(export, CPU if case == 'cpu' else VULKAN)
    assert (graph, scorer) == (str(export), None)


@pytest.mark.parametrize('damage', ['missing', 'changed'])
def test_vulkan_never_falls_back_to_the_graph_with_wrong_masks(export, damage):
    packaged = scoring.PACKAGE / scoring.GRAPH
    packaged.unlink() if damage == 'missing' else packaged.write_bytes(b'damaged')
    with pytest.raises(ValueError, match='packaged Vulkan reranker graph'):
        _open(export, VULKAN)


@pytest.mark.parametrize('opened', [scoring.SCORER, None])
def test_the_reranker_refuses_a_worker_that_opened_another_graph(monkeypatch, opened):
    simulate_host(monkeypatch, 'linux')
    closed = []
    session = SimpleNamespace(scorer=opened, get_providers=lambda: VULKAN)
    monkeypatch.setattr(lora_reranker, '_stage_rerank_bundle', lambda *_a, **_kw: 'bundle')
    monkeypatch.setattr('daecore.inference.model.cache.record_runtime_bundle', lambda *_a, **_kw: None)
    monkeypatch.setattr(lora_reranker, 'LoraOnnxReranker',
                        lambda **_kw: SimpleNamespace(session=session, close=lambda: closed.append(True)))
    if opened:
        assert lora_reranker.make_reranker(providers=VULKAN).realization == 'vulkan-fp32'
    else:
        with pytest.raises(lora_reranker.RerankerProviderUnavailable, match='packaged Vulkan graph'):
            lora_reranker.make_reranker(providers=VULKAN)
    assert closed == ([] if opened else [True])


def test_packaged_masks_hide_padding_and_distant_tokens_at_every_width():
    """Run only the packaged graph's masks, which need no weights, against their definition."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    model = onnx.load(scoring.PACKAGE / scoring.GRAPH, load_external_data=False)
    made = {name: node for node in model.graph.node for name in node.output}
    attentions = [node for node in model.graph.node if node.op_type == 'MultiHeadAttention']
    uses = [node.input[5] for node in attentions]
    names = sorted(set(uses))
    assert len(attentions) == 22 and len(names) == 2
    needed, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name in made and name not in needed:
            needed.update(made[name].output)
            pending.extend(made[name].input)
    nodes = [node for node in model.graph.node if node.output[0] in needed]
    # A true/false tensor anywhere on this path is what the WebGPU plugin gets wrong.
    assert not {node.op_type for node in nodes} & {'And', 'Or', 'Not', 'Where', 'Less', 'LessOrEqual', 'GreaterOrEqual'}
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    read = {name for node in nodes for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in read]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    inputs = [item for item in model.graph.input if item.name in read]
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    del model.graph.output[:]
    model.graph.output.extend(helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in names)
    session = ort.InferenceSession(model.SerializeToString(), providers=CPU)

    for width in (1, 4, 63, 64, 65, 66, 67, 68, 128, 131):
        real = np.ones((3, width), np.int64)
        real[1, max(1, width // 2):] = 0
        real[2, max(1, width - 1):] = 0
        padding = np.broadcast_to((real == 0)[:, None, None, :], (3, 1, width, width))
        position = np.arange(width)
        far = np.abs(position[:, None] - position[None]) > 64
        expected = {14: padding | far, 8: padding}
        for name, mask in zip(names, session.run(names, {'attention_mask': real}), strict=True):
            hidden = expected[uses.count(name)]
            assert mask.dtype == np.float32 and np.array_equal(mask, np.where(hidden, np.float32(-65504), np.float32(0)))


@pytest.mark.skipif('ETTIN_VULKAN_TEST_MODEL' not in os.environ, reason='requires the registered model and a Vulkan GPU')
def test_vulkan_matches_the_cpu_at_every_width_remainder(tmp_path, monkeypatch):
    """Run explicitly on a GPU with the WebGPU plugin installed."""
    import numpy as np
    import onnxruntime as ort

    from daecore.inference.placement import inspect_placement
    from daecore.inference.sessions.locked_session import device_serialization
    from daecore.testing.launch import activate

    model = Path(os.environ['ETTIN_VULKAN_TEST_MODEL']).resolve(strict=True)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with activate(tmp_path) as lease:
        for key, value in lease.items():
            monkeypatch.setenv(key, value)
        failure = inspect_placement(model, VULKAN, scratch_root=tmp_path)
        assert not failure, failure
        random = np.random.default_rng(1216)
        with device_serialization(VULKAN):
            reference, original = providers.create_session(ort, model, CPU, providers.resident_session_options, None)
            corrected, scorer = providers.create_session(ort, model, VULKAN, providers.resident_session_options, None)
            assert (original, scorer) == (None, scoring.SCORER)
            for index, width in enumerate((31, 32, 33, 34, 64, 65, 66, 67, 68, 127, 128, 129, 130, 256, 257, 512, 515,
                                           768, 1023, 1024, 1025, 1050, 1152, 1153)):
                rows = 1 + index % 4
                tokens = random.integers(100, 38000, size=(rows, width), dtype=np.int64)
                real = np.ones_like(tokens)
                for row in range(1, rows):
                    stop = max(3, width * row // rows)
                    tokens[row, stop:] = real[row, stop:] = 0
                feeds = {'input_ids': tokens, 'attention_mask': real}
                expected, actual = reference.run(None, feeds)[0], corrected.run(None, feeds)[0]
                assert actual.shape == (rows, 1)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-3, err_msg=f'{rows} rows of {width} tokens')
            del reference, corrected
