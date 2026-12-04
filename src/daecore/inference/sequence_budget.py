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
RERANK_PAIR_ORDER = "query-passage"
RERANK_SCORE_SEMANTICS = "single-logit-descending"
RERANK_SCORE_TRANSFORM = "identity"

# Normalized content-tokenizer fingerprint of the pinned Ettin ModernBERT
# tokenizer. Padding, truncation, decoding,
# and pair-template settings are excluded; the pair template is measured and
# bound separately below.
MODERNBERT_CONTENT_TOKENIZER_SHA256 = (
    "6f9182ddbd1771a33efa005a49940184bd36829fb9d300320e669cd0bc8b81af"
)
# Exact tokenizer post-processor used to assemble single and pair inputs. The
# content-tokenizer hash intentionally excludes this material so vocabulary
# identity and pair-assembly identity remain independently inspectable.
MODERNBERT_PAIR_TEMPLATE_SHA256 = (
    "656266c8676a1fea3d65a8d1ed50a165117db796fe4a4bae0438bcf5a7325b0d"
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


class QueryWindowExceeded(ValueError):
    """A ranking model would read only part of a query.

    Recall refuses such a query rather than rank a shortened question: no
    retrieval stage reads it whole. ``tokens`` and ``limit`` are counted in
    the named model's own terms.
    """

    def __init__(self, *, model: str, tokens: int, limit: int) -> None:
        self.model = str(model)
        self.tokens = int(tokens)
        self.limit = int(limit)
        super().__init__(f"the {self.model} reads at most {self.limit} query tokens; this query has {self.tokens}")


def content_tokenizer_fingerprint(tokenizer_json: str | Path) -> str:
    """Hash only tokenizer fields that determine content-token identities."""

    payload = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    return _content_tokenizer_fingerprint(payload)


def _content_tokenizer_fingerprint(payload: dict[str, object]) -> str:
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


def tokenizer_post_processor_fingerprint(tokenizer_json: str | Path) -> str:
    """Hash the exact tokenizer template that assembles model inputs."""

    payload = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    return _tokenizer_post_processor_fingerprint(payload)


def tokenizer_identity_fingerprints(
    tokenizer_json: str | Path,
) -> tuple[str, str]:
    """Read tokenizer JSON once and return content plus pair-template identity."""

    payload = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("tokenizer.json must contain an object")
    return (
        _content_tokenizer_fingerprint(payload),
        _tokenizer_post_processor_fingerprint(payload),
    )


def _tokenizer_post_processor_fingerprint(payload: dict[str, object]) -> str:
    post_processor = payload.get("post_processor")
    if not isinstance(post_processor, dict):
        raise ValueError("tokenizer.json has no structured post_processor")
    encoded = json.dumps(
        post_processor,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def rerank_contract_identity(
    *,
    profile: RerankSequenceProfile,
    reranker_model: str,
    reranker_revision: str,
    content_tokenizer_sha256: str,
    pair_template_sha256: str,
    pair_order: str = RERANK_PAIR_ORDER,
    query_prefix: str = "",
    passage_prefix: str = "",
    score_semantics: str = RERANK_SCORE_SEMANTICS,
    score_transform: str = RERANK_SCORE_TRANSFORM,
) -> dict[str, object]:
    """Return backend-independent reranker behavior and training identity.

    Provider, precision, graph format, runtime, and scheduling deliberately do
    not enter this identity. This hash names intended ranking behavior; it is
    not proof that a particular serving realization preserves that behavior.
    Serving realizations carry a separate identity and are qualified before release.
    """

    material: dict[str, object] = {
        "schema": "daecore.rerank-ranking-contract.v1",
        "content_tokenizer_sha256": content_tokenizer_sha256,
        "pair_template_sha256": pair_template_sha256,
        "input_semantics": {
            "pair_order": pair_order,
            "passage_prefix": passage_prefix,
            "query_prefix": query_prefix,
        },
        "reranker_model": reranker_model,
        "reranker_revision": reranker_revision,
        "score_semantics": {
            "higher_is_better": True,
            "kind": score_semantics,
            "transform": score_transform,
        },
        "sequence": profile.identity_payload(),
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return {**material, "sha256": hashlib.sha256(encoded).hexdigest()}


__all__ = [
    "MODERNBERT_CONTENT_TOKENIZER_SHA256",
    "MODERNBERT_PAIR_TEMPLATE_SHA256",
    "RERANK_PAIR_TEMPLATE_TOKENS",
    "PRODUCTION_RERANK_PAIR_TOTAL_TOKENS",
    "PRODUCTION_RERANK_SEQUENCE_PROFILE",
    "RERANK_PASSAGE_TOTAL_TOKENS",
    "RERANK_PAIR_ORDER",
    "RERANK_QUERY_CONTENT_TOKENS",
    "RERANK_QUERY_OVERFLOW_ACTION",
    "RERANK_SCORE_SEMANTICS",
    "RERANK_SCORE_TRANSFORM",
    "RERANK_SINGLE_TEMPLATE_TOKENS",
    "RETRIEVAL_PASSAGE_TOTAL_TOKENS",
    "QueryWindowExceeded",
    "RerankQueryOverflow",
    "RerankSequenceProfile",
    "content_tokenizer_fingerprint",
    "rerank_contract_identity",
    "tokenizer_post_processor_fingerprint",
    "tokenizer_identity_fingerprints",
]
