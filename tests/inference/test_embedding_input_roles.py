"""Native inference keeps role prefixes and limits isolated on one session."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from daecore.inference.model.registry import (
    EMBED_MODEL_SPECS,
    EmbedModelSpec,
    _register_custom,
    embed_model_fingerprint,
)
from daecore.inference.sequence_budget import QueryWindowExceeded
from tests._helpers.model_memory import held_sessions, wait_until_released


def test_queries_and_memory_validation_share_only_equivalent_vocabularies(tmp_path, monkeypatch):
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    from daecore.inference import passage_geometry
    from daecore.tokenizer_assets import query_tokenizer_for_bundle

    passage = Tokenizer(models.WordLevel({'[UNK]': 0, 'two': 1, 'words': 2}, unk_token='[UNK]'))
    passage.pre_tokenizer = pre_tokenizers.Whitespace()
    passage.save(str(tmp_path / 'tokenizer.json'))
    passage.enable_padding(length=8)
    passage.enable_truncation(max_length=4)
    monkeypatch.setattr(passage_geometry, 'resolve_staged_embedder_bundle', lambda _model: tmp_path)
    counting = passage_geometry.prepared_retrieval_tokenizer('fixture')
    assert query_tokenizer_for_bundle(tmp_path, passage) is counting
    assert counting.encode('two words').ids == [1, 2]
    # FastEmbed may add sidecar tokens when constructing the serving encoder.
    passage.add_special_tokens([AddedToken('two words', single_word=True)])
    query = query_tokenizer_for_bundle(tmp_path, passage)
    assert query.encode('two words').ids == [3]
    assert counting.encode('two words').ids == [1, 2]
    assert passage.padding['length'] == 8 and passage.truncation['max_length'] == 4


@pytest.fixture
def embedding(tmp_path, request):
    import onnx
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from daecore.inference.model.registry import RealizationGeometry
    from daecore.inference.roles.embedding import ManagedTextEmbedding

    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, '[CLS]': 1, '[SEP]': 2,
                                           'query': 3, 'passage': 4, 'x': 5}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 1), ('[SEP]', 2)],
    )
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    for name, body in [('config.json', {'pad_token_id': 0}),
                       ('tokenizer_config.json', {'model_max_length': 9, 'pad_token': '[UNK]'}),
                       ('special_tokens_map.json', {'unk_token': '[UNK]', 'cls_token': '[CLS]', 'sep_token': '[SEP]'})]:
        (tmp_path / name).write_text(json.dumps(body), encoding='utf-8')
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
    _register_custom(spec)
    return ManagedTextEmbedding(spec, providers=['CPUExecutionProvider'], threads=1, specific_model_path=str(tmp_path))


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
    assert embedding.model.tokenize(['x x'], input_role='query')[0].ids == [1, 3, 5, 5, 2]
    np.testing.assert_array_equal(list(embedding.embed(['x x'], input_role='query')), [[16.0]])
    # A longer one is refused, never cut; a passage is still bounded by its own window.
    with pytest.raises(QueryWindowExceeded) as caught:
        embedding.model.tokenize([text], input_role='query')
    assert (caught.value.model, caught.value.tokens, caught.value.limit) == ('embedder', 23, 5)
    with pytest.raises(QueryWindowExceeded):
        list(embedding.embed([text], input_role='query'))
    assert embedding.model.tokenize([text], input_role='passage')[0].ids == [1, 4, 5, 5, 5, 5, 5, 5, 2]
    np.testing.assert_array_equal(list(embedding.embed([text])), [[37.0]])


def test_managed_encoder_shares_the_verified_counter_but_keeps_its_own_limits(embedding, tmp_path, monkeypatch):
    from tokenizers import Tokenizer

    from daecore.inference.roles import embedding as roles
    from daecore.tokenizer_assets import load_untruncated_tokenizer

    spec = embedding.input_spec
    text = ' '.join(['x'] * 20)
    baseline = list(embedding.embed([text]))
    embedding.close()

    # Register the miniature model with the same special tokens in the file and sidecar.
    path = tmp_path / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.add_special_tokens(['[UNK]', '[CLS]', '[SEP]'])
    tokenizer.save(str(path))
    counter, digest = load_untruncated_tokenizer(path)
    proof = digest, hashlib.sha256(counter.to_str().encode()).hexdigest()
    monkeypatch.setattr(roles, 'EMBEDDING_QUERY_VIEW', proof)
    shared = roles.ManagedTextEmbedding(
        spec, providers=['CPUExecutionProvider'], threads=1, specific_model_path=str(tmp_path),
    )
    try:
        np.testing.assert_array_equal(list(shared.embed([text])), baseline)
        with pytest.raises(QueryWindowExceeded) as caught:
            list(shared.embed([text], input_role='query'))
        assert (caught.value.tokens, caught.value.limit) == (23, 5)
        assert len(counter.encode(text)) == 22
        # Detect a loader that silently allocated another equivalent vocabulary.
        shared.model.tokenizer.model.unk_token = 'x'
        assert counter.model.unk_token == 'x'
    finally:
        shared.close()


@pytest.mark.parametrize('direction,multiple', [('right', None), ('left', 4)])
@pytest.mark.parametrize('role', ['passage', 'query'])
@pytest.mark.parametrize('embedding', [(8, 8)], indirect=True)
def test_retry_uses_each_text_once_and_preserves_the_smaller_batches(embedding, role, direction, multiple, monkeypatch):
    from tests.inference._batch_support import warm_background_holds

    encoder = embedding.model
    tokenizer = encoder.tokenizer
    tokenizer.enable_padding(direction=direction, pad_id=6, pad_to_multiple_of=multiple)
    query, _ = encoder._query
    encoder._query = query, tokenizer.padding
    texts = ['x', 'x x x x x', '', 'x x x']
    if role == 'passage':
        texts[1] += ' x' * 10  # The longest passage is truncated before the retry.
    groups = [[texts[i] for i in indexes] for indexes in ((1, 3, 0, 2), (1, 3), (0, 2))]
    expected = [encoder.tokenize(group, input_role=role) for group in groups]
    calls, attempted = [], []

    class Counted:
        def encode_batch(self, values):
            calls.extend(values)
            return tokenizer.encode_batch(values)

        def encode(self, value):
            calls.append(value)
            return query.encode(value)

        def __getattr__(self, name):
            return getattr(tokenizer, name)

    monkeypatch.setattr(encoder, 'tokenizer', Counted())
    monkeypatch.setattr(encoder, '_query', (Counted(), tokenizer.padding))
    run = encoder.model.run

    def observe(names, feeds, *args, **kwargs):
        attempted.append(feeds)
        if len(attempted) == 1:
            raise RuntimeError('out of memory')
        return run(names, feeds, *args, **kwargs)

    monkeypatch.setattr(encoder.model, 'run', observe)
    warm_background_holds(embedding._geometry)
    result = list(embedding.embed(texts, batch_size=4, input_role=role))
    assert len(attempted) == len(expected)
    for feeds, rows in zip(attempted, expected, strict=True):
        np.testing.assert_array_equal(feeds['input_ids'], [row.ids for row in rows])
        np.testing.assert_array_equal(feeds['attention_mask'], [row.attention_mask for row in rows])
    assert [row[0] for row in result] == [sum(expected[n][i].ids) for n, i in ((2, 0), (1, 0), (2, 1), (1, 1))]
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
    assert results == [16.0, 37.0] * 20
    assert embedding.model.model is session
    assert embedding.model.tokenizer.truncation['max_length'] == 9


def test_separate_planning_views_keep_native_inputs_and_one_footprint(embedding):
    from daecore.inference.roles.embedding import ManagedTextEmbedding

    original_session = embedding.model.model
    before = held_sessions()
    assert len(before) == 1
    watcher = ManagedTextEmbedding(
        embedding.input_spec, providers=['CPUExecutionProvider'], threads=1,
        specific_model_path=str(embedding.model._model_dir), share_with=embedding,
    )
    assert watcher.model.model is original_session
    assert watcher.model.model.execution_identity == original_session.execution_identity
    assert held_sessions() == before
    assert watcher._geometry is not embedding._geometry
    texts = {'passage': ['x', 'x ' * 20, 'x ' * 2], 'query': ['x', 'x ' * 2]}
    for role in ('passage', 'query'):
        np.testing.assert_array_equal(list(watcher.embed(texts[role], input_role=role)),
                                      list(embedding.embed(texts[role], input_role=role)))
    inputs = {'passage': 'x ' * 20, 'query': 'x x'}
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(lambda view, role: list(view.embed([inputs[role]], input_role=role)), view, role)
                 for view, role in [(watcher, 'passage'), (embedding, 'query')] * 10]
        assert [float(call.result(timeout=5)[0][0]) for call in calls] == [37.0, 16.0] * 10
    watcher.close()
    assert held_sessions() == before
    np.testing.assert_array_equal(list(embedding.embed(['x'])), [[12.0]])
    embedding.close()
    assert original_session.execution_identity is None
    wait_until_released(before)

@pytest.mark.parametrize('kwargs', [{'input_role': 'unknown'}, {'batch_size': 0}, {'batch_size': True}, {'parallel': 2}])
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
