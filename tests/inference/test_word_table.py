"""On a GPU the search model reads its word table from the model file and answers as the full graph does."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto, helper, numpy_helper

from daecore.inference import providers, word_table
from daecore.inference.memory_budget import MEMORY_BUDGET
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.inference.placement import inspect_placement
from daecore.inference.sessions import worker_process
from daecore.model_ids import EMBEDDER_MODEL_ID
from daecore.runtime_contracts import WEBGPU_PROVIDER
from tests._helpers.simulated_host import simulate_host

CPU = 'CPUExecutionProvider'
CUDA = ['CUDAExecutionProvider', CPU]
VULKAN = [WEBGPU_PROVIDER, CPU]
WORDS, WIDTH = 500, 6
WEIGHTS = 'model.onnx.data'


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A small search model with the registered export's layout, taken for that export. Its sessions run on the CPU."""
    random = np.random.default_rng(1223)
    text = ['batch', 'sequence']
    graph = helper.make_graph(
        [helper.make_node('Gather', [word_table.TABLE, 'input_ids'], [word_table.ROWS], name='lookup'),
         helper.make_node('MatMul', [word_table.ROWS, 'weights'], ['hidden'], name='mix'),
         helper.make_node('Cast', ['attention_mask'], ['real'], to=TensorProto.FLOAT, name='real'),
         helper.make_node('Unsqueeze', ['real', 'last'], ['shown'], name='shown'),
         helper.make_node('Mul', ['hidden', 'shown'], ['kept'], name='hide'),
         helper.make_node('ReduceSum', ['kept', 'tokens'], ['embeddings'], keepdims=0, name='pool')],
        'small-search-model',
        [helper.make_tensor_value_info(name, TensorProto.INT64, text) for name in ('input_ids', 'attention_mask')],
        [helper.make_tensor_value_info('embeddings', TensorProto.FLOAT, ['batch', WIDTH])],
        [numpy_helper.from_array(random.standard_normal((WIDTH, WIDTH), 'f4'), 'weights'),
         numpy_helper.from_array(np.array([2]), 'last'), numpy_helper.from_array(np.array([1]), 'tokens'),
         numpy_helper.from_array(random.standard_normal((WORDS, WIDTH), 'f4'), word_table.TABLE)],
        value_info=[helper.make_tensor_value_info(word_table.ROWS, TensorProto.FLOAT, [*text, WIDTH]),
                    helper.make_tensor_value_info('hidden', TensorProto.FLOAT, [*text, WIDTH])],
    )
    built = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    built.ir_version = 10
    path = tmp_path / 'bundle' / word_table.MODEL
    path.parent.mkdir()
    onnx.save_model(built, path, save_as_external_data=True, location=WEIGHTS, size_threshold=100)
    monkeypatch.setattr(word_table, 'MODEL_SIZE', path.stat().st_size)
    monkeypatch.setattr(word_table, 'MODEL_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    monkeypatch.setattr(word_table, 'TABLE_BYTES', WORDS * WIDTH * 4)
    monkeypatch.setattr(providers, 'session_arguments', lambda _chain, *, options, cuda_memory_limit_bytes: {
        'sess_options': options, 'providers': [CPU]})
    simulate_host(monkeypatch, 'linux')
    return path


def _open(path, chain, runtime=onnxruntime):
    session, scorer = providers.create_session(runtime, path, chain, providers.resident_session_options, None)
    assert scorer is None
    return session


@pytest.mark.parametrize('chain', [CUDA, VULKAN], ids=['cuda', 'vulkan'])
def test_a_gpu_session_answers_as_the_full_graph(model, chain):
    # The number of threads changes the last digits of a product on the CPU, so both get the same options.
    full = onnxruntime.InferenceSession(str(model), providers.resident_session_options(), providers=[CPU])
    session = _open(model, chain)
    assert type(session) is not type(full)
    for read in ('get_inputs', 'get_outputs'):
        assert ([(item.name, item.type, item.shape) for item in getattr(session, read)()]
                == [(item.name, item.type, item.shape) for item in getattr(full, read)()])
    random = np.random.default_rng(7)
    for rows, width in ((1, 1), (1, 14), (3, 40), (4, 333)):
        feeds = {'input_ids': random.integers(0, WORDS, (rows, width)), 'attention_mask': np.ones((rows, width), 'i8')}
        feeds['attention_mask'][rows // 2:, width // 2 + 1:] = 0
        before = {name: value.copy() for name, value in feeds.items()}
        expected = full.run(None, feeds)[0]
        assert session.run(None, feeds, onnxruntime.RunOptions())[0].tobytes() == expected.tobytes()
        assert all(np.array_equal(feeds[name], before[name]) for name in before) and feeds.keys() == before.keys()


def test_the_gpu_part_loses_only_the_lookup_and_its_table(model):
    expected = onnx.load(model, load_external_data=False)
    graph = expected.graph
    graph.node.remove(next(node for node in graph.node if node.name == 'lookup'))
    graph.initializer.remove(next(item for item in graph.initializer if item.name == word_table.TABLE))
    rows = next(item for item in graph.value_info if item.name == word_table.ROWS)
    graph.input[0].CopyFrom(rows)
    graph.value_info.remove(rows)
    _lookup, others = word_table.divided(model.read_bytes())
    assert onnx.load_from_string(others) == expected


def test_an_unknown_token_is_refused_as_the_full_graph_does(model):
    feeds = {'input_ids': np.array([[1, WORDS]]), 'attention_mask': np.ones((1, 2), 'i8')}
    for session in (onnxruntime.InferenceSession(str(model), providers=[CPU]), _open(model, CUDA)):
        with pytest.raises(Exception, match=f'idx={WORDS} must be within'):
            session.run(None, feeds)


def test_the_model_file_can_be_replaced_while_a_session_reads_it(model):
    feeds = {'input_ids': np.arange(40).reshape(2, 20), 'attention_mask': np.ones((2, 20), 'i8')}
    session = _open(model, CUDA)
    before = session.run(None, feeds)[0].tobytes()
    repaired = model.with_name('repaired')
    repaired.write_bytes(bytes(9))
    repaired.replace(model.with_name(WEIGHTS))
    assert session.run(None, feeds)[0].tobytes() == before


@pytest.mark.parametrize('case', ['cpu', 'metal', 'another model'])
def test_every_other_route_opens_the_file_it_was_given(model, monkeypatch, case):
    if case == 'metal':
        simulate_host(monkeypatch, 'darwin')
    if case == 'another model':
        model.write_bytes(model.read_bytes()[:-1] + b'\0')
    chain = {'cpu': [CPU], 'metal': VULKAN, 'another model': CUDA}[case]
    opened = SimpleNamespace(__version__='test', InferenceSession=lambda path, **_kw: path)
    assert _open(model, chain, opened) == str(model)
    assert word_table.bytes_in_file(model, chain[0]) == 0


def test_the_checked_export_is_the_registered_one():
    files = {item.local_path: item for item in EMBED_MODEL_SPECS[EMBEDDER_MODEL_ID].artifacts}
    model = files[word_table.MODEL]
    assert (model.source_sha256, model.local_bytes) == (word_table.MODEL_SHA256, word_table.MODEL_SIZE)


@pytest.mark.parametrize('caller', ['model process', 'setup check'])
def test_a_gpu_only_has_to_hold_what_the_session_loads(model, tmp_path, monkeypatch, caller):
    monkeypatch.setattr(providers, 'ensure_cuda_ready', lambda _chain: None)
    # The stand-in session runs on the CPU, so both callers refuse it after they asked for its memory.
    if caller == 'model process':
        with pytest.raises(RuntimeError, match='did not load as requested'):
            worker_process.handle_request({
                'request_id': 1, 'operation': 'create_session', 'session_id': 's', 'model_path': str(model),
                'providers': CUDA, 'options': {'disable_cpu_fallback': False, 'intra_op_threads': 1}, 'geometry': None,
            }, sessions={})
    else:
        assert 'did not load' in inspect_placement(model, CUDA, scratch_root=tmp_path)
    loaded = sum(path.stat().st_size for path in model.parent.iterdir()) - WORDS * WIDTH * 4
    asked = [(row['provider'], row['required_bytes']) for row in MEMORY_BUDGET.admissions()
             if row['operation'] == 'session construction']
    assert asked == [(CUDA[0], loaded), (CPU, loaded)]


@pytest.mark.skipif('SEARCH_GPU_TEST_MODEL' not in os.environ, reason='requires the registered search model and a GPU')
@pytest.mark.parametrize('chain', [CUDA, VULKAN], ids=['cuda', 'vulkan'])
def test_the_registered_model_keeps_its_vectors_on_a_gpu(tmp_path, monkeypatch, chain):
    """Run explicitly on a GPU, with the CUDA or the WebGPU packages installed."""
    from daecore.inference.sessions.locked_session import device_serialization
    from daecore.testing.launch import activate

    model = Path(os.environ['SEARCH_GPU_TEST_MODEL']).resolve(strict=True)
    if chain is VULKAN:
        pytest.importorskip('onnxruntime_ep_webgpu')
    elif chain[0] not in onnxruntime.get_available_providers():
        pytest.skip('this ONNX Runtime has no CUDA')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    with activate(tmp_path) as lease:
        for key, value in lease.items():
            monkeypatch.setenv(key, value)
        failure = inspect_placement(model, chain, scratch_root=tmp_path)
        assert not failure, failure
        random = np.random.default_rng(1223)
        with device_serialization(chain):
            arguments = providers.session_arguments(chain, options=providers.resident_session_options())
            full, session = onnxruntime.InferenceSession(str(model), **arguments), _open(model, chain)
            [table] = [item for item in onnx.load(model, load_external_data=False).graph.initializer
                       if item.name == word_table.TABLE]
            assert word_table.TABLE_BYTES == np.prod(table.dims) * 4
            for index, width in enumerate((32, 64, 96, 160, 256, 416, 640, 1024)):
                rows = 1 + index % 4
                feeds = {'input_ids': random.integers(5, table.dims[0], (rows, width)),
                         'attention_mask': np.ones((rows, width), 'i8')}
                feeds['attention_mask'][1:, width // 2:] = 0
                expected, actual = full.run(None, feeds)[0], session.run(None, feeds)[0]
                # A card can change the last digit between two runs of the same session.
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6, err_msg=f'{rows} rows of {width}')
            del full, session
