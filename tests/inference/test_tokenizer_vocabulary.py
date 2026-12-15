"""A shared vocabulary must not share truncation, padding or changed preprocessing."""
import gc
import hashlib
import json
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastembed.common.preprocessor_utils import load_tokenizer
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)

from daecore.tokenizer_assets import load_untruncated_tokenizer, query_tokenizer_for_bundle


def _bundle(folder):
    path = folder / 'tokenizer.json'
    tokenizer = Tokenizer(models.BPE({'a': 0, 'b': 1, 'ab': 2, '[UNK]': 3}, [('a', 'b')], unk_token='[UNK]'))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.decoder = decoders.BPEDecoder()
    tokenizer.add_special_tokens([AddedToken('[SEP]', normalized=False)])
    tokenizer.add_tokens([AddedToken('a b', single_word=True, lstrip=True)])
    tokenizer.post_processor = processors.TemplateProcessing(
        single='$A [SEP]', special_tokens=[('[SEP]', 4)],
    )
    tokenizer.enable_truncation(max_length=3)
    tokenizer.enable_padding(length=3, pad_id=3, pad_token='[UNK]')
    tokenizer.save(str(path))
    (folder / 'tokenizer_config.json').write_text(json.dumps({'model_max_length': 3, 'pad_token': '[UNK]'}))
    expected = Tokenizer.from_file(str(path))
    expected.no_padding()
    expected.no_truncation()
    proof = hashlib.sha256(path.read_bytes()).hexdigest(), hashlib.sha256(expected.to_str().encode()).hexdigest()
    return path, proof, expected


@pytest.mark.parametrize('counter_first', [False, True])
def test_independent_role_settings_share_the_model_in_either_order(tmp_path, counter_first):
    path, proof, expected = _bundle(tmp_path)
    if counter_first:
        counter, _ = load_untruncated_tokenizer(path)
    passage, _ = load_tokenizer(tmp_path)
    before = passage.to_str()
    query = query_tokenizer_for_bundle(tmp_path, passage, verified_view=proof)
    if not counter_first:
        counter, _ = load_untruncated_tokenizer(path)
    assert query is counter and query.to_str() == expected.to_str()
    assert passage.to_str() == before
    sample = 'ab ab ab ab ab [SEP] a b'
    assert len(passage.encode(sample)) == 3 < len(query.encode(sample))
    passage.enable_padding(length=7, direction='left')
    passage.enable_truncation(max_length=5)
    assert len(passage.encode(sample)) == 7
    assert query.encode(sample).ids == expected.encode(sample).ids
    assert query.padding is None and query.truncation is None
    # An equivalent copy would also pass all the encoding checks. Probe the
    # shared BPE model only after encoding, on this fixture's private handles.
    passage.model.dropout = 0.25
    assert query.model.dropout == 0.25
    reference = weakref.ref(query)
    del query, counter
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize('change', ['bytes', 'proof', 'normalizer', 'model', 'special switch', 'extra token'])
def test_unverified_pipeline_cannot_replace_the_counter(tmp_path, change):
    path, proof, expected = _bundle(tmp_path)
    if change == 'extra token':
        (tmp_path / 'special_tokens_map.json').write_text(json.dumps({'mask_token': '[SIDE]'}))
    passage, _ = load_tokenizer(tmp_path)
    if change == 'bytes':
        path.write_bytes(path.read_bytes() + b'\n')
    elif change == 'proof':
        proof = proof[0], '0' * 64
    elif change == 'normalizer':
        passage.normalizer = normalizers.Lowercase()
    elif change == 'model':
        passage.model.dropout = 0.5
    elif change == 'special switch':
        passage.encode_special_tokens = True
    before = passage.to_str()
    query = query_tokenizer_for_bundle(tmp_path, passage, verified_view=proof)
    counter, _ = load_untruncated_tokenizer(path)
    assert counter.to_str() == expected.to_str() and counter.model.dropout is None
    assert passage.to_str() == before
    if change == 'extra token':
        assert query is not counter
        assert query.encode('[SIDE]').ids == [passage.token_to_id('[SIDE]'), 4]
        assert query.padding is None and query.truncation is None
    else:
        assert query is counter
    passage.model.dropout = 0.75
    assert counter.model.dropout is None


def test_concurrent_construction_converges_on_one_vocabulary_across_paths(tmp_path):
    path, proof, expected = _bundle(tmp_path)
    other = tmp_path / 'staged'
    other.mkdir()
    (other / path.name).write_bytes(path.read_bytes())

    def open_role(i):
        folder = other if i % 2 else tmp_path
        if i % 3 == 0:
            return load_untruncated_tokenizer(folder / path.name)[0], None
        passage = Tokenizer.from_file(str(folder / path.name))
        return query_tokenizer_for_bundle(folder, passage, verified_view=proof), passage

    with ThreadPoolExecutor(max_workers=6) as pool:
        roles = list(pool.map(open_role, range(12)))
    counter = roles[0][0]
    assert all(query is counter for query, _ in roles)
    assert counter.to_str() == expected.to_str()
    counter.model.dropout = 0.125
    assert all(passage.model.dropout == 0.125 for _, passage in roles if passage is not None)
