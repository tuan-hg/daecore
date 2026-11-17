"""Independent query and passage budgets for the registered reranker."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference.roles import lora_reranker as reranker_module
from daecore.inference.sequence_budget import (
    MODERNBERT_PAIR_TEMPLATE_SHA256,
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
    RERANK_PASSAGE_TOTAL_TOKENS,
    RERANK_QUERY_CONTENT_TOKENS,
    RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    RerankQueryOverflow,
    content_tokenizer_fingerprint,
    materialize_hf_rerank_pairs,
    rerank_contract_identity,
    tokenize_hf_rerank_pairs,
    tokenizer_post_processor_fingerprint,
)

_INSTALLED_MODEL = Path(".daecore/models/managed/ettin-150m-memory-reranker-ft-v1")
_RELEASE_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "fixtures/model_records/packaging/ettin-150m-memory-reranker-ft-v1/cuda-vulkan"
    / "publication-manifest.json"
)


def _account_home() -> Path:
    """The account's own home, which the suite's sandboxed HOME and USERPROFILE hide.

    Only read here, to find the operator's installed model; its hash is checked below.
    """
    if os.name == "nt":
        found = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x28, None, 0, found):  # CSIDL_PROFILE
            pytest.skip("the Windows profile folder is unavailable")
        return Path(found.value)
    import pwd

    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def _registered_tokenizer_path() -> Path:
    """The published tokenizer from installed models; a clean machine skips."""
    release = json.loads(_RELEASE_MANIFEST.read_text(encoding="utf-8"))
    expected = release["files"]["tokenizer.json"]["sha256"]
    for path in sorted((_account_home() / _INSTALLED_MODEL).glob("*/tokenizer.json")):
        if hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            return path
    pytest.skip("published Ettin tokenizer is not installed on this machine")


def _envelope_only_reranker():
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = _registered_tokenizer_path()
    instance = reranker_module.LoraOnnxReranker.__new__(
        reranker_module.LoraOnnxReranker
    )
    instance.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    instance.tokenizer.no_padding()
    instance.tokenizer.no_truncation()
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    return instance


def _content(token_count: int) -> str:
    # Under the registered, fingerprint-pinned tokenizer, leading-space "a"
    # is one content token. The assertion makes a tokenizer drift fail loudly.
    value = " a" * token_count
    tokenizer = _envelope_only_reranker().tokenizer
    assert len(tokenizer.encode(value, add_special_tokens=False).ids) == token_count
    return value


def test_registered_profile_keeps_full_dense_passage_window() -> None:
    profile = PRODUCTION_RERANK_SEQUENCE_PROFILE

    assert RETRIEVAL_PASSAGE_TOTAL_TOKENS == 1024
    assert RERANK_PASSAGE_TOTAL_TOKENS == RETRIEVAL_PASSAGE_TOTAL_TOKENS
    assert RERANK_QUERY_CONTENT_TOKENS == 128
    assert profile.passage_content_tokens == 1022
    assert PRODUCTION_RERANK_PAIR_TOTAL_TOKENS == 1153
    assert profile.pair_total_tokens == PRODUCTION_RERANK_PAIR_TOTAL_TOKENS


@pytest.mark.parametrize(
    ("passage_total", "visible_content"),
    ((1023, 1021), (1024, 1022), (1025, 1022)),
)
def test_passage_boundary_is_independent_of_query(
    passage_total: int,
    visible_content: int,
) -> None:
    instance = _envelope_only_reranker()
    query_encoding = instance._encode_query(_content(RERANK_QUERY_CONTENT_TOKENS))
    pair = instance._encode_pairs(
        query_encoding,
        [_content(passage_total - 2)],
    )[0]

    assert pair.sequence_ids.count(1) == visible_content
    assert len(pair.ids) == (
        RERANK_QUERY_CONTENT_TOKENS + visible_content + 3
    )
    assert len(pair.ids) <= PRODUCTION_RERANK_PAIR_TOTAL_TOKENS


@pytest.mark.parametrize("query_tokens", (127, 128))
def test_query_boundary_does_not_change_passage_tokens(query_tokens: int) -> None:
    instance = _envelope_only_reranker()
    query_encoding = instance._encode_query(_content(query_tokens))
    pair = instance._encode_pairs(query_encoding, [_content(1023)])[0]

    assert pair.sequence_ids.count(1) == 1022
    assert len(query_encoding.ids) == query_tokens


def test_the_query_window_counts_what_scoring_reads() -> None:
    instance = _envelope_only_reranker()

    assert instance.query_window(_content(128)) == (128, RERANK_QUERY_CONTENT_TOKENS)
    assert instance.query_window(_content(129)) == (129, RERANK_QUERY_CONTENT_TOKENS)
    # The count agrees with scoring's own boundary: the longest window it reads whole.
    assert len(instance._encode_query(_content(128)).ids) == 128


def test_query_overflow_is_typed_before_pair_assembly() -> None:
    instance = _envelope_only_reranker()

    with pytest.raises(RerankQueryOverflow) as caught:
        instance._encode_query(_content(129))

    assert caught.value.actual_tokens == 129
    assert caught.value.limit == RERANK_QUERY_CONTENT_TOKENS
    assert caught.value.action == "bypass"
    assert str(caught.value) == (
        "reranker query has 129 content tokens; limit is 128; action=bypass"
    )


def test_training_pair_ids_match_registered_serving_assembly() -> None:
    tokenizer_path = _registered_tokenizer_path()

    from tokenizers import Tokenizer

    backend = Tokenizer.from_file(str(tokenizer_path))

    def _pad(features, **_kwargs):
        assert len(features) == 1
        return {
            name: [feature[name] for feature in features]
            for name in features[0]
        }

    tokenizer = SimpleNamespace(
        backend_tokenizer=backend,
        model_input_names=("input_ids", "attention_mask"),
        pad=_pad,
    )
    query = "why did the deployment fail?"
    passage = "The rollout stopped because the signed configuration drifted."

    training = tokenize_hf_rerank_pairs(
        tokenizer,
        query,
        [passage],
        profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
        return_tensors=None,
    )
    serving = _envelope_only_reranker()
    pair = serving._encode_pairs(serving._encode_query(query), [passage])[0]

    assert training["input_ids"][0] == pair.ids
    assert training["attention_mask"][0] == pair.attention_mask


@pytest.mark.parametrize('query,passages', [
    ('', []),
    ('hello', ['', 'hello', 'hello world', 'hello', '\u4f60\u597d caf\u00e9']),
    ('hello ' * 128, ['hello ' * 1021, 'hello ' * 1022, 'hello ' * 1023, '']),
])
def test_batched_passages_match_training_tokens_without_private_assets(tmp_path, query, passages):
    from tokenizers import Tokenizer

    from tests._helpers.rerank_staging import build_pair_tokenizer

    path = build_pair_tokenizer(tmp_path / 'tokenizer.json')
    instance = reranker_module.LoraOnnxReranker.__new__(reranker_module.LoraOnnxReranker)
    instance.tokenizer = Tokenizer.from_file(str(path))
    instance.tokenizer.no_padding()
    instance.tokenizer.no_truncation()
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    pairs = instance._encode_pairs(instance._encode_query(query), passages)
    expected = materialize_hf_rerank_pairs(
        SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(path)),
                        model_input_names=('input_ids', 'attention_mask', 'token_type_ids')),
        query, passages, profile=PRODUCTION_RERANK_SEQUENCE_PROFILE,
    )
    assert [{'input_ids': pair.ids, 'attention_mask': pair.attention_mask,
             'token_type_ids': pair.type_ids} for pair in pairs] == expected


@pytest.mark.parametrize('passage', [('hello', 'world'), ['hello', 'world'], None, b'hello', 1])
def test_batched_passages_preserve_scalar_input_refusal(passage):
    instance = reranker_module.LoraOnnxReranker.__new__(reranker_module.LoraOnnxReranker)
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    with pytest.raises(TypeError, match='^TextInputSequence must be str$'):
        instance._encode_pairs(None, [passage])


def test_tokenizer_identity_separates_content_from_pair_template(
    tmp_path: Path,
) -> None:
    tokenizer_path = _registered_tokenizer_path()
    original = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    changed_geometry = {**original, "padding": None, "truncation": None}
    changed_content = {
        **changed_geometry,
        "normalizer": {"type": "Lowercase"},
    }
    changed_template = {
        **changed_geometry,
        "post_processor": {"type": "Sequence", "processors": []},
    }
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    third = tmp_path / "third.json"
    fourth = tmp_path / "fourth.json"
    first.write_text(json.dumps(original), encoding="utf-8")
    second.write_text(json.dumps(changed_geometry), encoding="utf-8")
    third.write_text(json.dumps(changed_content), encoding="utf-8")
    fourth.write_text(json.dumps(changed_template), encoding="utf-8")

    assert content_tokenizer_fingerprint(first) == content_tokenizer_fingerprint(
        second
    )
    assert content_tokenizer_fingerprint(first) != content_tokenizer_fingerprint(
        third
    )
    assert content_tokenizer_fingerprint(first) == content_tokenizer_fingerprint(
        fourth
    )
    assert tokenizer_post_processor_fingerprint(
        first
    ) != tokenizer_post_processor_fingerprint(fourth)
    assert tokenizer_post_processor_fingerprint(
        first
    ) == MODERNBERT_PAIR_TEMPLATE_SHA256


def test_ranking_contract_identity_invalidates_on_every_semantic_field() -> None:
    profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    base = rerank_contract_identity(
        profile=profile,
        reranker_model="reranker-a",
        reranker_revision="revision-a",
        content_tokenizer_sha256="a" * 64,
        pair_template_sha256="c" * 64,
    )
    variants = [
        {"profile": dataclasses.replace(profile, passage_total_tokens=1023)},
        {"profile": dataclasses.replace(profile, query_content_tokens=127)},
        {"profile": dataclasses.replace(profile, single_template_tokens=1)},
        {"profile": dataclasses.replace(profile, pair_template_tokens=4)},
        {"profile": dataclasses.replace(profile, query_overflow_action="refuse")},
        {"reranker_model": "reranker-b"},
        {"reranker_revision": "revision-c"},
        {"content_tokenizer_sha256": "b" * 64},
        {"pair_template_sha256": "d" * 64},
        {"pair_order": "passage-query"},
        {"query_prefix": "Represent this query: "},
        {"passage_prefix": "Passage: "},
        {"score_semantics": "probability-descending"},
        {"score_transform": "sigmoid"},
    ]

    for changed in variants:
        kwargs = {
            "profile": profile,
            "reranker_model": "reranker-a",
            "reranker_revision": "revision-a",
            "content_tokenizer_sha256": "a" * 64,
            "pair_template_sha256": "c" * 64,
            "pair_order": "query-passage",
            "query_prefix": "",
            "passage_prefix": "",
            "score_semantics": "single-logit-descending",
            "score_transform": "identity",
            **changed,
        }
        assert rerank_contract_identity(**kwargs)["sha256"] != base["sha256"]


@pytest.mark.parametrize("post_processor", [None, "TemplateProcessing"])
def test_pair_template_fingerprint_rejects_unstructured_payload(
    tmp_path: Path,
    post_processor: object,
) -> None:
    path = tmp_path / "tokenizer.json"
    path.write_text(
        json.dumps({"post_processor": post_processor}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="structured post_processor"):
        tokenizer_post_processor_fingerprint(path)


def test_registered_reranker_sorts_by_exact_length_and_restores_input_order() -> None:
    np = pytest.importorskip("numpy")
    instance = reranker_module.LoraOnnxReranker.__new__(
        reranker_module.LoraOnnxReranker
    )
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    instance.batch_size = 2
    instance.pad_multiple_of_four = False
    instance._geometry = None
    instance._batch_lock = __import__("threading").Lock()
    instance.length_sort = True
    instance.required_provider = None
    instance._provider = 'CPUExecutionProvider'
    instance.input_names = {"input_ids", "attention_mask"}
    instance._pad_id = 0
    instance._pad_type_id = 0
    instance._pad_token = "[PAD]"
    observed_batches: list[tuple[tuple[int, int], list[int]]] = []

    class _Encoding:
        def __init__(self, item: int, length: int) -> None:
            self.ids = [10 + item] + [1] * (length - 1)
            self.attention_mask = [1] * length
            self.type_ids = [0] * length

        def pad(self, length: int, **_kwargs) -> None:
            pad = length - len(self.ids)
            self.ids.extend([0] * pad)
            self.attention_mask.extend([0] * pad)
            self.type_ids.extend([0] * pad)

    lengths = {"p0": 5, "p1": 2, "p2": 4, "p3": 3}
    instance._encode_query = lambda _query: object()
    instance._encode_pairs = lambda _query, passages: [
        _Encoding(int(passage[1:]), lengths[passage]) for passage in passages
    ]

    class _Session:
        execution_identity = 'test-native-session'

        def run(self, _outputs, feeds):
            ids = feeds["input_ids"]
            observed_batches.append((ids.shape, ids[:, 0].tolist()))
            return [np.array([[value] for value in ids[:, 0]], dtype=np.float32)]

    instance.session = _Session()

    assert list(instance.rerank("query", ["p0", "p1", "p2", "p3"])) == [
        10.0,
        11.0,
        12.0,
        13.0,
    ]
    assert observed_batches == [((2, 5), [10, 12]), ((2, 3), [13, 11])]
