"""CUDA runs the search model's packaged steps only on a card that is fast and right in half precision."""
from __future__ import annotations

import hashlib
import weakref
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import TensorProto

from daecore.inference import search_graph, word_table
from daecore.inference.failures import AcceleratorError
from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.model_ids import EMBEDDER_MODEL_ID

SOURCE, STEPS = b'the export', b'the packaged steps'
RIGHT = np.array(search_graph._KNOWN)
POOL_IS_FULL = 'BFCArena::AllocateRawInternal Available memory of 8397312 is smaller than requested bytes of 9103872'


class _Session:
    def __init__(self, card):
        self.card = card

    def run(self, _names, _feeds, _options):
        if self.card.fails == 'answering':
            raise self.card.error()
        return [self.card.answer]


@pytest.fixture
def card(tmp_path, monkeypatch):
    """A card of a chosen generation that gives a chosen answer. ``opened`` lists the steps it was given."""
    state = SimpleNamespace(generation=8, answer=RIGHT, fails=None, error=None, opened=[], held=lambda: None)
    state.file = tmp_path / 'search.onnx'
    state.file.write_bytes(STEPS)
    for name, value in {'GRAPH': state.file, 'GRAPH_SHA256': hashlib.sha256(STEPS).hexdigest(),
                        'SOURCE_SHA256': hashlib.sha256(SOURCE).hexdigest(),
                        'cuda_generation': lambda: state.generation}.items():
        monkeypatch.setattr(search_graph, name, value)

    def open_session(steps):
        state.opened.append(steps)
        if state.fails == 'opening':
            raise state.error()
        session = _Session(state)
        state.held = weakref.ref(session)
        return session

    state.open = lambda source=SOURCE: search_graph.open_packaged(onnxruntime, source, open_session)
    return state


def _refused_after_a_try(card):
    # The export's own steps come next, and two copies of the weights may not fit on the card.
    return card.open() is None and card.opened == [STEPS] and card.held() is None


@pytest.mark.parametrize('generation', [7, 8, 12])
def test_a_fast_card_with_the_right_answer_runs_the_packaged_steps(card, capsys, generation):
    card.generation = generation
    session = card.open()
    assert session is not None and session is card.held()
    assert card.opened == [STEPS]
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('generation', [None, 5, 6])
def test_a_slow_or_unknown_card_is_not_even_tried(card, generation):
    card.generation = generation
    assert card.open() is None
    assert card.opened == []


@pytest.mark.parametrize('answer', [
    np.full_like(RIGHT, np.nan), np.zeros_like(RIGHT), RIGHT[::-1], RIGHT + 0.003 * (np.arange(16).reshape(2, 8) == 13),
], ids=['no numbers', 'zeros', 'rows swapped', 'one number off'])
def test_a_card_with_wrong_numbers_is_refused_and_named(card, capsys, answer):
    card.answer = answer
    assert _refused_after_a_try(card)
    assert 'wrong numbers in half precision' in capsys.readouterr().err


@pytest.mark.parametrize('when', ['opening', 'answering'])
def test_a_card_that_cannot_run_the_packaged_steps_is_refused(card, capsys, when):
    card.fails, card.error = when, lambda: RuntimeError('Could not find an implementation for MatMul(13)')
    assert _refused_after_a_try(card)
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('error', [
    MemoryError, lambda: RuntimeError(POOL_IS_FULL),
    lambda: AcceleratorError('gpu_allocation_failed', provider='CUDAExecutionProvider')], ids=['system', 'runtime', 'daecore'])
@pytest.mark.parametrize('when', ['opening', 'answering'])
def test_a_lack_of_memory_is_reported_and_not_taken_for_a_bad_card(card, when, error):
    card.fails, card.error = when, error
    with pytest.raises(type(error())):
        card.open()


@pytest.mark.parametrize('case', ['missing', 'changed', 'another export'])
def test_only_the_checked_file_runs_and_only_for_its_export(card, case):
    if case == 'missing':
        card.file.unlink()
    elif case == 'changed':
        card.file.write_bytes(STEPS + b'\0')
    assert card.open(b'another export' if case == 'another export' else SOURCE) is None
    assert card.opened == []


def test_the_packaged_steps_hold_no_learned_weights():
    data = search_graph.GRAPH.read_bytes()
    assert hashlib.sha256(data).hexdigest() == search_graph.GRAPH_SHA256
    assert b'pkg.torch.onnx.stack_trace' not in data
    graph = onnx.load_from_string(data).graph
    assert [item.name for item in (*graph.input, *graph.output)] == [word_table.ROWS, 'attention_mask', 'embeddings']
    weights = next(item for item in EMBED_MODEL_SPECS[EMBEDDER_MODEL_ID].artifacts if item.local_path == 'model.onnx.data')
    for tensor in graph.initializer:
        if tensor.data_location != TensorProto.EXTERNAL:
            assert np.prod(tensor.dims) <= 3, tensor.name
            continue
        place = {entry.key: entry.value for entry in tensor.external_data}
        assert place['location'] == weights.local_path
        assert int(place['offset']) + int(place['length']) <= weights.local_bytes


def test_the_running_sum_and_the_softmax_stay_in_full_precision():
    """The running sum reaches 157,000 on real text, and half precision ends at 65,504."""
    graph = onnx.load_from_string(search_graph.GRAPH.read_bytes()).graph
    halved = {name for node in graph.node for name in node.output
              if node.op_type == 'Cast' and next(a.i for a in node.attribute if a.name == 'to') == TensorProto.FLOAT16}
    halved |= {item.name for item in graph.initializer if item.data_type == TensorProto.FLOAT16}
    for node in graph.node:
        if node.op_type not in {'Cast', 'Shape'} and halved.intersection(node.input):
            halved.update(node.output)
    kinds = {node.op_type for node in graph.node if halved.intersection(node.input)}
    assert {'MatMul', 'FusedMatMul', 'RotaryEmbedding', 'FastGelu'} <= kinds
    assert not kinds & {'Add', 'Softmax', 'Sqrt', 'Div'}
