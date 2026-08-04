"""Token envelopes for dense retrieval and reranking.

Dense retrieval and reranking receive the same passage token window. The
reranker owns a separate query window and accounts for its pair template after
both inputs are independently bounded. The registered default reranker uses
this independent envelope; unregistered BERT-family models keep their local
512-token total-pair default.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

RETRIEVAL_PASSAGE_TOTAL_TOKENS = 1024
RERANK_PASSAGE_TOTAL_TOKENS = 1024
RERANK_QUERY_CONTENT_TOKENS = 128
RERANK_SINGLE_TEMPLATE_TOKENS = 2
RERANK_PAIR_TEMPLATE_TOKENS = 3
RERANK_QUERY_OVERFLOW_ACTION = "bypass"

# Backward-compatible name used by the dense model registry. It describes the
# single-passage total, not a reranker pair total.
DENSE_SEQUENCE_BUDGET = RETRIEVAL_PASSAGE_TOTAL_TOKENS

# Normalized content-tokenizer fingerprint shared by the pinned GTE dense,
# GTE reranker, and Ettin ModernBERT tokenizers. Padding, truncation, decoding,
# and pair-template settings are excluded; the pair template is measured and
# bound separately below.
MODERNBERT_CONTENT_TOKENIZER_SHA256 = (
    "6f9182ddbd1771a33efa005a49940184bd36829fb9d300320e669cd0bc8b81af"
)


@dataclass(frozen=True)
class RerankSequenceProfile:
    """Independent input limits for a registered cross-encoder."""

    passage_total_tokens: int
    query_content_tokens: int
    single_template_tokens: int
    pair_template_tokens: int
    query_overflow_action: str

    def __post_init__(self) -> None:
        if min(
            self.passage_total_tokens,
            self.query_content_tokens,
            self.single_template_tokens,
            self.pair_template_tokens,
        ) < 1:
            raise ValueError("reranker sequence-profile budgets must be positive")
        if self.single_template_tokens >= self.passage_total_tokens:
            raise ValueError("single-text template consumes the passage budget")
        if self.query_overflow_action not in {"bypass", "refuse", "truncate-query"}:
            raise ValueError("unsupported reranker query-overflow action")

    @property
    def passage_content_tokens(self) -> int:
        return self.passage_total_tokens - self.single_template_tokens

    @property
    def pair_total_tokens(self) -> int:
        return (
            self.passage_content_tokens
            + self.query_content_tokens
            + self.pair_template_tokens
        )

    def identity_payload(self) -> dict[str, int | str]:
        return {
            **asdict(self),
            "pair_total_tokens": self.pair_total_tokens,
            "passage_content_tokens": self.passage_content_tokens,
        }


PRODUCTION_RERANK_SEQUENCE_PROFILE = RerankSequenceProfile(
    passage_total_tokens=RERANK_PASSAGE_TOTAL_TOKENS,
    query_content_tokens=RERANK_QUERY_CONTENT_TOKENS,
    single_template_tokens=RERANK_SINGLE_TEMPLATE_TOKENS,
    pair_template_tokens=RERANK_PAIR_TEMPLATE_TOKENS,
    query_overflow_action=RERANK_QUERY_OVERFLOW_ACTION,
)
PRODUCTION_RERANK_PAIR_TOTAL_TOKENS = (
    PRODUCTION_RERANK_SEQUENCE_PROFILE.pair_total_tokens
)


class RerankQueryOverflow(ValueError):
    """The query exceeded its declared content-token envelope."""

    def __init__(self, *, actual_tokens: int, limit: int, action: str) -> None:
        self.actual_tokens = int(actual_tokens)
        self.limit = int(limit)
        self.action = str(action)
        super().__init__(
            f"reranker query has {self.actual_tokens} content tokens; "
            f"limit is {self.limit}; action={self.action}"
        )


def content_tokenizer_fingerprint(tokenizer_json: str | Path) -> str:
    """Hash only tokenizer fields that determine content-token identities."""

    payload = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    material = {
        key: payload.get(key)
        for key in (
            "version",
            "added_tokens",
            "normalizer",
            "pre_tokenizer",
            "model",
        )
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def rerank_profile_identity(
    *,
    profile: RerankSequenceProfile,
    reranker_model: str,
    reranker_revision: str,
    dense_model: str,
    dense_revision: str,
    content_tokenizer_sha256: str,
    serving: dict[str, object] | None = None,
) -> dict[str, object]:
    """Return the canonical ranking/training identity for one envelope."""

    material: dict[str, object] = {
        "schema": "daecore.rerank-sequence-profile.v1",
        "content_tokenizer_sha256": content_tokenizer_sha256,
        "dense_model": dense_model,
        "dense_revision": dense_revision,
        "reranker_model": reranker_model,
        "reranker_revision": reranker_revision,
        "sequence": profile.identity_payload(),
    }
    if serving is not None:
        material["serving"] = dict(serving)
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**material, "sha256": hashlib.sha256(encoded).hexdigest()}


def tokenize_hf_rerank_pairs(
    tokenizer,
    query: str,
    passages: list[str],
    *,
    profile: RerankSequenceProfile,
    return_tensors: str = "pt",
):
    """Materialize independently bounded pairs with a Hugging Face tokenizer.

    A production bypass/refusal remains fail-closed for training. The governed
    training material must satisfy the served query envelope; this helper never
    hides an out-of-contract row by silently truncating it.
    """

    query_ids = list(
        tokenizer(
            query,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
    )
    if len(query_ids) > profile.query_content_tokens:
        if profile.query_overflow_action == "truncate-query":
            query_ids = query_ids[: profile.query_content_tokens]
        else:
            raise RerankQueryOverflow(
                actual_tokens=len(query_ids),
                limit=profile.query_content_tokens,
                action=profile.query_overflow_action,
            )

    features: list[dict[str, object]] = []
    for passage in passages:
        passage_ids = list(
            tokenizer(
                passage,
                add_special_tokens=False,
                truncation=True,
                max_length=profile.passage_content_tokens,
            )["input_ids"]
        )
        prepared = dict(
            tokenizer.prepare_for_model(
                query_ids,
                passage_ids,
                add_special_tokens=True,
                truncation=False,
                return_attention_mask=True,
            )
        )
        emitted = prepared.get("input_ids")
        expected_length = (
            len(query_ids) + len(passage_ids) + profile.pair_template_tokens
        )
        if not isinstance(emitted, list) or len(emitted) != expected_length:
            raise RuntimeError(
                "training tokenizer pair template does not match the "
                "registered sequence profile"
            )
        if len(emitted) > profile.pair_total_tokens:
            raise RuntimeError("training tokenizer emitted an over-budget pair")
        features.append(prepared)

    return tokenizer.pad(
        features,
        padding=True,
        return_tensors=return_tensors,
    )


__all__ = [
    "DENSE_SEQUENCE_BUDGET",
    "MODERNBERT_CONTENT_TOKENIZER_SHA256",
    "RERANK_PAIR_TEMPLATE_TOKENS",
    "PRODUCTION_RERANK_PAIR_TOTAL_TOKENS",
    "PRODUCTION_RERANK_SEQUENCE_PROFILE",
    "RERANK_PASSAGE_TOTAL_TOKENS",
    "RERANK_QUERY_CONTENT_TOKENS",
    "RERANK_QUERY_OVERFLOW_ACTION",
    "RERANK_SINGLE_TEMPLATE_TOKENS",
    "RETRIEVAL_PASSAGE_TOTAL_TOKENS",
    "RerankQueryOverflow",
    "RerankSequenceProfile",
    "content_tokenizer_fingerprint",
    "rerank_profile_identity",
    "tokenize_hf_rerank_pairs",
]
