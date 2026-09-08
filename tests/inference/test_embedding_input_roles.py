"""Native inference keeps role prefixes and limits isolated on one session."""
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


@pytest.fixture
def embedding(tmp_path, request):
    import onnx
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from daecore.inference.embedding import ManagedTextEmbedding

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
                          query_prefix='query ', document_prefix='passage ')
    _register_custom(spec)
    return ManagedTextEmbedding(spec, providers=['CPUExecutionProvider'], threads=1, specific_model_path=str(tmp_path))


def test_role_inputs_include_prefix_and_special_tokens_in_total_budget(embedding):
    text = ' '.join(['x'] * 20)
    assert embedding.model.tokenize([text], input_role='query')[0].ids == [1, 3, 5, 5, 2]
    assert embedding.model.tokenize([text], input_role='passage')[0].ids == [1, 4, 5, 5, 5, 5, 5, 5, 2]
    np.testing.assert_array_equal(list(embedding.embed([text], input_role='query')), [[16.0]])
    np.testing.assert_array_equal(list(embedding.embed([text])), [[37.0]])


def test_concurrent_query_and_passage_calls_share_session_without_tokenizer_mutation(embedding):
    session = embedding.model.model
    roles = ['query', 'passage'] * 20

    def run(role):
        return float(list(embedding.embed(['x ' * 20], input_role=role))[0][0])

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, roles))
    assert results == [16.0, 37.0] * 20
    assert embedding.model.model is session
    assert embedding.model.tokenizer.truncation['max_length'] == 9


@pytest.mark.parametrize('embedding', [(128, 64)], indirect=True)
def test_directml_padding_covers_both_native_role_tokenizers(embedding):
    from daecore.inference.directml_worker import quantize_embedder_padding

    assert quantize_embedder_padding(embedding)
    for role, maximum in (('query', 64), ('passage', 128)):
        tokens = embedding.model.tokenize(['x', 'x ' * 200], input_role=role)
        assert {len(value.ids) for value in tokens} == {maximum}
        assert sum(tokens[0].attention_mask) == 4
        assert sum(tokens[1].attention_mask) == maximum
    assert embedding.model.tokenizer.padding['pad_to_multiple_of'] == 64
    assert embedding.model._query_tokenizer.padding['pad_to_multiple_of'] == 64


def test_admission_preserves_its_window_after_adding_the_document_prefix(embedding):
    from tokenizers import Tokenizer

    from daecore.inference.admission_teacher import AdmissionTeacherEmbedder

    tokenizer = Tokenizer.from_str(embedding.model.tokenizer.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()
    teacher = AdmissionTeacherEmbedder(embedding, tokenizer=tokenizer, max_tokens=5,
                                       input_prefix='passage ', separator_text='')
    # CLS + passage prefix + two retained payload tokens + SEP. The teacher
    # returns raw selected text; the model adds the prefix exactly once.
    np.testing.assert_array_equal(list(teacher.embed(['x ' * 20])), [[17.0]])


@pytest.mark.parametrize('kwargs', [{'input_role': 'unknown'}, {'batch_size': 0}, {'batch_size': True}, {'parallel': 2}])
def test_invalid_input_geometry_is_refused(embedding, kwargs):
    with pytest.raises(ValueError):
        list(embedding.embed(['x'], **kwargs))


def test_role_contract_changes_invalidate_embeddings(monkeypatch):
    model_id, spec = next(iter(EMBED_MODEL_SPECS.items()))
    original = embed_model_fingerprint(model_id)
    for changes in ({'document_prefix': 'passage '}, {'query_max_seq_len': 128}, {'query_prefix': 'query '}):
        monkeypatch.setitem(EMBED_MODEL_SPECS, model_id, replace(spec, **changes))
        assert embed_model_fingerprint(model_id) != original


@pytest.mark.parametrize('changes', [{'document_prefix': None}, {'query_prefix': 1},
                                    {'query_max_seq_len': 0}, {'query_max_seq_len': True}, {'query_max_seq_len': 99999}])
def test_role_contract_rejects_invalid_registered_values(changes):
    spec = next(iter(EMBED_MODEL_SPECS.values()))
    with pytest.raises(ValueError):
        replace(spec, **changes)
