"""Independent query and passage budgets for the registered reranker."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from daecore.inference import lora_reranker as reranker_module
from daecore.inference.sequence_budget import (
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
    PRODUCTION_RERANK_SEQUENCE_PROFILE,
    RERANK_PASSAGE_TOTAL_TOKENS,
    RERANK_QUERY_CONTENT_TOKENS,
    RETRIEVAL_PASSAGE_TOTAL_TOKENS,
    RerankQueryOverflow,
    content_tokenizer_fingerprint,
    rerank_profile_identity,
)


def _registered_tokenizer_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "models"
        / "gte-reranker-modernbert"
        / "tokenizer.json"
    )


def _envelope_only_reranker():
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = _registered_tokenizer_path()
    if not tokenizer_path.is_file():
        pytest.skip("registered GTE reranker tokenizer is not installed")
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
    pair = instance._encode_pair(
        query_encoding,
        _content(passage_total - 2),
    )

    assert pair.sequence_ids.count(1) == visible_content
    assert len(pair.ids) == (
        RERANK_QUERY_CONTENT_TOKENS + visible_content + 3
    )
    assert len(pair.ids) <= PRODUCTION_RERANK_PAIR_TOTAL_TOKENS


@pytest.mark.parametrize("query_tokens", (127, 128))
def test_query_boundary_does_not_change_passage_tokens(query_tokens: int) -> None:
    instance = _envelope_only_reranker()
    query_encoding = instance._encode_query(_content(query_tokens))
    pair = instance._encode_pair(query_encoding, _content(1023))

    assert pair.sequence_ids.count(1) == 1022
    assert len(query_encoding.ids) == query_tokens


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


def test_content_tokenizer_fingerprint_ignores_only_runtime_geometry(
    tmp_path: Path,
) -> None:
    original = json.loads(_registered_tokenizer_path().read_text(encoding="utf-8"))
    changed_geometry = {**original, "padding": None, "truncation": None}
    changed_content = {
        **changed_geometry,
        "normalizer": {"type": "Lowercase"},
    }
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    third = tmp_path / "third.json"
    first.write_text(json.dumps(original), encoding="utf-8")
    second.write_text(json.dumps(changed_geometry), encoding="utf-8")
    third.write_text(json.dumps(changed_content), encoding="utf-8")

    assert content_tokenizer_fingerprint(first) == content_tokenizer_fingerprint(
        second
    )
    assert content_tokenizer_fingerprint(first) != content_tokenizer_fingerprint(
        third
    )


def test_profile_identity_invalidates_on_every_semantic_field() -> None:
    profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    base = rerank_profile_identity(
        profile=profile,
        reranker_model="reranker-a",
        reranker_revision="revision-a",
        dense_model="dense-a",
        dense_revision="revision-b",
        content_tokenizer_sha256="a" * 64,
    )
    variants = [
        {"profile": dataclasses.replace(profile, passage_total_tokens=1023)},
        {"profile": dataclasses.replace(profile, query_content_tokens=127)},
        {"profile": dataclasses.replace(profile, single_template_tokens=1)},
        {"profile": dataclasses.replace(profile, pair_template_tokens=4)},
        {"profile": dataclasses.replace(profile, query_overflow_action="refuse")},
        {"reranker_model": "reranker-b"},
        {"reranker_revision": "revision-c"},
        {"dense_model": "dense-b"},
        {"dense_revision": "revision-d"},
        {"content_tokenizer_sha256": "b" * 64},
    ]

    for changed in variants:
        kwargs = {
            "profile": profile,
            "reranker_model": "reranker-a",
            "reranker_revision": "revision-a",
            "dense_model": "dense-a",
            "dense_revision": "revision-b",
            "content_tokenizer_sha256": "a" * 64,
            **changed,
        }
        assert rerank_profile_identity(**kwargs)["sha256"] != base["sha256"]


def test_registered_reranker_sorts_by_exact_length_and_restores_input_order() -> None:
    np = pytest.importorskip("numpy")
    instance = reranker_module.LoraOnnxReranker.__new__(
        reranker_module.LoraOnnxReranker
    )
    instance.sequence_profile = PRODUCTION_RERANK_SEQUENCE_PROFILE
    instance.batch_size = 2
    instance.length_sort = True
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
    instance._encode_pair = lambda _query, passage: _Encoding(
        int(passage[1:]), lengths[passage]
    )

    class _Session:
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
    assert observed_batches == [((2, 3), [11, 13]), ((2, 5), [12, 10])]
