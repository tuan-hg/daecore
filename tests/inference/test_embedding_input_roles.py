"""Native inference keeps role prefixes and limits isolated on one session."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from daecore.inference.model.registry import (
    EMBED_MODEL_SPECS,
    EmbedModelSpec,
    embed_model_fingerprint,
)
from daecore.inference.sequence_budget import QueryWindowExceeded
from tests._helpers.model_memory import held_sessions, wait_until_released
from tests._helpers.search_vocabulary import SPACE, word_merges, write_vocabulary

X = f'{SPACE}x'


def test_queries_passages_and_memory_validation_share_one_vocabulary(embedding, tmp_path, monkeypatch):
    from daecore.inference import passage_geometry

    monkeypatch.setattr(passage_geometry, 'resolve_staged_embedder_bundle', lambda _model: tmp_path)
    counting = passage_geometry.prepared_retrieval_tokenizer('fixture')
    assert embedding.model.tokenizer is counting
    assert len(counting.encode('x' * 100)) == 102, 'the counter knows no window'


@pytest.fixture
def embedding(tmp_path, request):
    import onnx
    from onnx import TensorProto, helper

    from daecore.inference.model.registry import RealizationGeometry
    from daecore.inference.roles.embedding import ManagedTextEmbedding

    ids = write_vocabulary(tmp_path / 'tokenizer.json', word_merges('query', 'passage', f'{SPACE}x'),
                           letters=''.join(sorted(set(f'querypassage{SPACE}x'))))
    graph = helper.make_graph([
        helper.make_node('Cast', ['input_ids'], ['floats'], to=TensorProto.FLOAT),
        helper.make_node('ReduceSum', ['floats', 'axis'], ['embeddings'], keepdims=1),
    ], 'input-role-proof',
        [helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['rows', 'length']),
         helper.make_tensor_value_info('attention_mask', TensorProto.INT64, ['rows', 'length'])],
        [helper.make_tensor_value_info('embeddings', TensorProto.FLOAT, ['rows', 1])],
        initializer=[helper.make_tensor('axis', TensorProto.INT64, [1], [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 10
    onnx.save(model, tmp_path / 'model.onnx')
    passage_limit, query_limit = getattr(request, 'param', (9, 5))
    spec = EmbedModelSpec(model_id='daecore-test/input-roles', hf_repo='daecore-test/input-roles', dim=1,
                          onnx_file='model.onnx', revision='test', content_tokenizer_sha256='test', artifacts=(),
                          pooling='DISABLED', normalize=False, max_seq_len=passage_limit, query_max_seq_len=query_limit,
                          query_prefix='query ', document_prefix='passage ',
                          batch_geometry=(('CPUExecutionProvider', RealizationGeometry(
                              max_tokens=passage_limit, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=1,
                          )),))
    embedding = ManagedTextEmbedding(spec, providers=['CPUExecutionProvider'], threads=1, specific_model_path=str(tmp_path))
    embedding.row = lambda *words: [ids['<bos>'], *(ids[word] for word in words), ids['<eos>']]
    return embedding


def test_managed_close_releases_native_memory_before_another_model_runs(embedding):
    from daecore.inference.sessions.model_worker import create_resident_session

    held = held_sessions()
    assert len(held) == 1
    embedding.close()
    embedding.close()
    with pytest.raises(ValueError, match='closed'):
        list(embedding.embed(['x']))
    # The worker builds another model only once this release has run there.
    other = create_resident_session(embedding.model.model_path, providers=['CPUExecutionProvider'])
    try:
        assert not held & held_sessions()
    finally:
        other.close()


def test_role_inputs_include_prefix_and_special_tokens_in_total_budget(embedding):
    text = ' '.join(['x'] * 20)
    # A query that fits its window, counting prefix and special tokens, is read whole.
    question = embedding.row('query', X, X)
    assert embedding.model.tokenize(['x x'], input_role='query')[0].ids == question
    np.testing.assert_array_equal(list(embedding.embed(['x x'], input_role='query')), [[sum(question)]])
    # A longer one is refused, never cut; a passage is still bounded by its own window.
    with pytest.raises(QueryWindowExceeded) as caught:
        embedding.model.tokenize([text], input_role='query')
    assert (caught.value.model, caught.value.tokens, caught.value.limit) == ('embedder', 23, 5)
    with pytest.raises(QueryWindowExceeded):
        list(embedding.embed([text], input_role='query'))
    passage = embedding.row('passage', *[X] * 6)
    assert embedding.model.tokenize([text], input_role='passage')[0].ids == passage
    np.testing.assert_array_equal(list(embedding.embed([text])), [[sum(passage)]])


@pytest.mark.parametrize('step', [1, 4])
@pytest.mark.parametrize('role', ['passage', 'query'])
@pytest.mark.parametrize('embedding', [(8, 8)], indirect=True)
def test_retry_uses_each_text_once_and_preserves_the_smaller_batches(embedding, role, step, monkeypatch):
    from tests.inference._batch_support import warm_background_holds

    encoder = embedding.model
    encoder._width_step = step  # the graphics card's row widths come in steps
    texts = ['x', 'x x x x x', '', 'x x x']
    if role == 'passage':
        texts[1] += ' x' * 10  # The longest passage is truncated before the retry.
    rows = [row.ids for row in encoder.tokenize(texts, input_role=role)]
    calls, attempted = [], []
    encode = encoder.tokenizer.encode
    monkeypatch.setattr(encoder.tokenizer, 'encode', lambda text: calls.append(text) or encode(text))
    run = encoder.model.run

    def observe(names, feeds, *args, **kwargs):
        attempted.append(feeds)
        if len(attempted) == 1:
            raise RuntimeError('out of memory')
        return run(names, feeds, *args, **kwargs)

    monkeypatch.setattr(encoder.model, 'run', observe)
    warm_background_holds(embedding._geometry)
    # A slow machine would otherwise split the second half once more.
    monkeypatch.setattr(embedding._geometry, 'observe_hold', lambda *_measured: None)
    result = list(embedding.embed(texts, batch_size=4, input_role=role))
    for feeds, group in zip(attempted, ((1, 3, 0, 2), (1, 3), (0, 2)), strict=True):
        width = -(-max(len(rows[index]) for index in group) // step) * step
        filled = [rows[index] + [encoder.tokenizer.fill] * (width - len(rows[index])) for index in group]
        np.testing.assert_array_equal(feeds['input_ids'], filled)
        np.testing.assert_array_equal(feeds['attention_mask'], [[int(at < len(rows[index])) for at in range(width)] for index in group])
    assert [row[0] for row in result] == [sum(ids) for ids in rows]
    prefix = embedding.input_spec.document_prefix if role == 'passage' else embedding.input_spec.query_prefix
    assert calls == [prefix + text for text in texts]


def test_concurrent_query_and_passage_calls_share_session_without_tokenizer_mutation(embedding):
    session = embedding.model.model
    roles = ['query', 'passage'] * 20
    # A query must fit its window whole; a passage is bounded by its own.
    texts = {'query': 'x x', 'passage': 'x ' * 20}

    def run(role):
        return float(list(embedding.embed([texts[role]], input_role=role))[0][0])

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, roles))
    sums = [sum(embedding.row('query', X, X)), sum(embedding.row('passage', *[X] * 6))]
    assert results == sums * 20
    assert embedding.model.model is session


def test_separate_planning_views_keep_native_inputs_and_one_footprint(embedding):
    from daecore.inference.roles.embedding import ManagedTextEmbedding

    original_session = embedding.model.model
    before = held_sessions()
    assert len(before) == 1
    watcher = ManagedTextEmbedding(
        embedding.input_spec, providers=['CPUExecutionProvider'], threads=1,
        specific_model_path=str(embedding.model.model_path.parent), share_with=embedding,
    )
    assert watcher.model.model is original_session
    assert watcher.model.model.execution_identity == original_session.execution_identity
    assert held_sessions() == before
    assert watcher._geometry is not embedding._geometry
    texts = {'passage': ['x', 'x ' * 20, 'x x'], 'query': ['x', 'x x']}
    for role in ('passage', 'query'):
        np.testing.assert_array_equal(list(watcher.embed(texts[role], input_role=role)),
                                      list(embedding.embed(texts[role], input_role=role)))
    inputs = {'passage': 'x ' * 20, 'query': 'x x'}
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(lambda view, role: list(view.embed([inputs[role]], input_role=role)), view, role)
                 for view, role in [(watcher, 'passage'), (embedding, 'query')] * 10]
        sums = [sum(embedding.row('passage', *[X] * 6)), sum(embedding.row('query', X, X))]
        assert [float(call.result(timeout=5)[0][0]) for call in calls] == sums * 10
    watcher.close()
    assert held_sessions() == before
    np.testing.assert_array_equal(list(embedding.embed(['x'])), [[sum(embedding.row('passage', X))]])
    embedding.close()
    assert original_session.execution_identity is None
    wait_until_released(before)


def test_both_views_say_that_their_model_was_unloaded_until_the_next_use(embedding):
    from daecore.inference.roles.embedding import ManagedTextEmbedding
    from daecore.inference.sessions import model_worker

    watcher = ManagedTextEmbedding(
        embedding.input_spec, providers=['CPUExecutionProvider'], threads=1,
        specific_model_path=str(embedding.model.model_path.parent), share_with=embedding,
    )
    assert not embedding.unloaded and not watcher.unloaded
    assert model_worker.unload_unused_cpu_models(0)
    assert embedding.unloaded and watcher.unloaded and embedding.execution_identity is None
    np.testing.assert_array_equal(list(watcher.embed(['x'])), [[sum(embedding.row('passage', X))]])
    assert not embedding.unloaded and not watcher.unloaded and len(held_sessions()) == 1
    watcher.close()
    embedding.close()
    assert not embedding.unloaded, 'a closed view has nothing to load'


@pytest.mark.parametrize('kwargs', [{'input_role': 'unknown'}, {'batch_size': 0}, {'batch_size': True}])
def test_invalid_input_geometry_is_refused(embedding, kwargs):
    with pytest.raises(ValueError):
        list(embedding.embed(['x'], **kwargs))


def test_role_contract_changes_invalidate_embeddings(monkeypatch):
    model_id, spec = next(iter(EMBED_MODEL_SPECS.items()))
    original = embed_model_fingerprint(model_id)
    for changes in ({'document_prefix': 'passage '}, {'query_max_seq_len': 64}, {'query_prefix': 'query '}):
        monkeypatch.setitem(EMBED_MODEL_SPECS, model_id, replace(spec, **changes))
        assert embed_model_fingerprint(model_id) != original


@pytest.mark.parametrize('changes', [{'document_prefix': None}, {'query_prefix': 1},
                                    {'query_max_seq_len': 0}, {'query_max_seq_len': True}, {'query_max_seq_len': 99999}])
def test_role_contract_rejects_invalid_registered_values(changes):
    spec = next(iter(EMBED_MODEL_SPECS.values()))
    with pytest.raises(ValueError):
        replace(spec, **changes)
