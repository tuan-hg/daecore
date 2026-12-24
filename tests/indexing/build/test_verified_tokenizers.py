"""Check passage metadata and first use against actual tokenizer files."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import tokenizers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.processors import TemplateProcessing

from daecore.chunking.counter import CompositeTotalTokenCounter
from daecore.inference import passage_geometry
from daecore.inference.roles import lora_reranker, reranker_files
from daecore.inference.sequence_budget import content_tokenizer_fingerprint


def _save(path, word):
    tokenizer = Tokenizer(WordLevel(vocab={'[UNK]': 0, '[CLS]': 1, '[SEP]': 2, word: 3}, unk_token='[UNK]'))
    tokenizer.post_processor = TemplateProcessing(single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 1), ('[SEP]', 2)])
    tokenizer.save(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def staged(tmp_path, monkeypatch):
    files = {'retrieval': tmp_path / 'tokenizer.json', 'reranker': tmp_path / 'second.json'}
    known = {_save(path, name): content_tokenizer_fingerprint(path) for name, path in files.items()}
    monkeypatch.setattr(passage_geometry, '_VERIFIED_CONTENT', known)
    monkeypatch.setattr(tokenizers, '__version__', '0.23.3')
    reranker = files['reranker']
    profile = SimpleNamespace(single_template_tokens=2, passage_total_tokens=800)
    spec = SimpleNamespace(content_tokenizer_sha256=content_tokenizer_fingerprint(reranker),
                           sequence_profile=profile, passage_geometry_identity=lambda: {'sha256': 'a' * 64})
    monkeypatch.setitem(lora_reranker.RERANK_BUNDLE_SPECS, 'fixture', spec)
    monkeypatch.setattr(reranker_files, 'stage_reranker_tokenizer', lambda _: reranker)
    config = SimpleNamespace(embedder_model='fixture', reranker_model='fixture')

    def geometry():
        return passage_geometry.passage_geometry_for_config(config, embedder_bundle_path=tmp_path)

    return files, geometry, profile


def test_metadata_and_first_use_match_eager_loading(staged):
    files, geometry, _ = staged
    expected = CompositeTotalTokenCounter.from_files(files)
    result = geometry()
    assert result.max_total_tokens == 800
    counter = result.counter
    assert counter is geometry().counter
    assert counter.identity == expected.identity and counter.artifact_sha256 == expected.artifact_sha256
    texts = ['', 'retrieval', 'reranker', '三', '[CLS]']
    assert [counter.count_each(t) for t in texts] == [expected.count_each(t) for t in texts]
    for name in files:
        assert counter.measure_batch(texts, offset_tokenizer=name) == expected.measure_batch(texts, offset_tokenizer=name)


@pytest.mark.parametrize('name', ['retrieval', 'reranker'])
def test_changed_artifact_cannot_supply_counts_under_the_old_identity(staged, name):
    files, geometry, _ = staged
    counter = geometry().counter
    _save(files[name], 'different')
    with pytest.raises(ValueError, match='tokenizer changed'):
        counter.count_total('different')


def test_template_cost_must_still_match(staged):
    _, geometry, profile = staged
    profile.single_template_tokens = 1
    with pytest.raises(passage_geometry.PassageGeometryError, match='template costs'):
        geometry()


def test_unknown_reranker_content_uses_full_validation(staged):
    files, geometry, _ = staged
    _save(files['reranker'], 'unregistered')
    with pytest.raises(passage_geometry.PassageGeometryError, match='does not match'):
        geometry()


def test_unqualified_runtime_measures_the_template(staged, monkeypatch):
    files, geometry, _ = staged
    monkeypatch.setattr(tokenizers, '__version__', 'unqualified')
    counter = geometry().counter
    _save(files['reranker'], 'different')
    assert counter.count_each('reranker') == {'retrieval': 3, 'reranker': 3}


def test_cached_geometry_rechecks_replaced_files(staged):
    files, geometry, _ = staged
    original = geometry().counter
    _save(files['retrieval'], 'new-vocabulary')
    current = geometry().counter
    assert current.identity != original.identity
    assert current.artifact_sha256 == CompositeTotalTokenCounter.from_files(files).artifact_sha256
