"""Active passage token counter and token limit shared by builds and imports."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from daecore import file_probe
from daecore.tokenizer_assets import load_untruncated_tokenizer


class PassageGeometryError(ValueError):
    """Raised when passage geometry cannot be constructed consistently for the active models."""


def document_tokenizer_digests() -> frozenset[str]:
    """Artifact identities qualified for exact document counts without character positions."""
    from daecore.inference.model.registry import EMBEDDING_QUERY_VIEW
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.model_ids import RERANKER_MODEL_ID

    spec = RERANK_BUNDLE_SPECS.get(RERANKER_MODEL_ID)
    hashes = {EMBEDDING_QUERY_VIEW[0]}
    if spec is not None:
        hashes.update(a.installed_sha256 or a.source_sha256 for a in spec.artifacts if a.local_path == 'tokenizer.json')
    return frozenset(hashes)


def stage_embedder_bundle(model_id: str) -> Path:
    """Stage registered artifacts without constructing an inference session."""
    from daecore.inference.model.registry import register_embed_model

    staged = register_embed_model(model_id)
    return Path(staged)


def resolve_staged_embedder_bundle(model_id: str) -> Path | None:
    """Return an already-qualified bundle without downloading or migrating it."""
    from daecore.inference.model.assets import bundle_ready
    from daecore.inference.model.registry import embed_bundle

    bundle = embed_bundle(model_id)
    if bundle is None:
        return None
    return bundle.dir() if bundle_ready(bundle) else None


def stage_passage_tokenizer(
    model_id: str,
    *,
    embedder_bundle_path: str | Path | None,
) -> Path:
    """Return staged tokenizer bytes without constructing an ONNX session."""
    if embedder_bundle_path is not None:
        tokenizer = Path(embedder_bundle_path) / "tokenizer.json"
        if not file_probe.path_is_file(tokenizer):
            raise ValueError(f"embedder bundle has no tokenizer.json: {embedder_bundle_path}")
        return tokenizer
    raise ValueError(
        f"release embedder {model_id!r} requires its verified managed bundle"
    )


def _tokenizer_file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


@lru_cache(maxsize=16)
def _cached_content_tokenizer_fingerprint(
    tokenizer_path: str,
    tokenizer_stamp: tuple[int, int, int, int, int],
) -> str:
    del tokenizer_stamp
    from daecore.inference.sequence_budget import content_tokenizer_fingerprint

    return content_tokenizer_fingerprint(tokenizer_path)


@lru_cache(maxsize=16)
def _cached_passage_counter(
    retrieval_tokenizer: str,
    retrieval_stamp: tuple[int, int, int, int, int],
    reranker_tokenizer: str | None,
    reranker_stamp: tuple[int, int, int, int, int] | None,
):
    """Reuse tokenizer parses and token-count caches until staged bytes move."""
    del retrieval_stamp, reranker_stamp
    from daecore.chunking.counter import CompositeTotalTokenCounter

    files = {"retrieval": Path(retrieval_tokenizer)}
    if reranker_tokenizer is not None:
        files["reranker"] = Path(reranker_tokenizer)
    return CompositeTotalTokenCounter.from_files(files)


def _prepared_embedder_bundle(model_id: str) -> Path:
    bundle = resolve_staged_embedder_bundle(model_id)
    if bundle is None:
        raise PassageGeometryError('the embedding model is not prepared yet')
    return bundle


@lru_cache(maxsize=1)
def _cached_retrieval_tokenizer(path: Path, stamp: tuple[int, int, int, int, int]):
    del stamp
    tokenizer, _ = load_untruncated_tokenizer(path)
    return tokenizer


def prepared_retrieval_tokenizer(model_id: str):
    """Keep the current embedding tokenizer for validation without retaining saved texts."""
    path = stage_passage_tokenizer(model_id, embedder_bundle_path=_prepared_embedder_bundle(model_id))
    return _cached_retrieval_tokenizer(path.resolve(), _tokenizer_file_stamp(path))


def passage_geometry_for_config(
    config,
    *,
    embedder_bundle_path: str | Path | None = None,
    prepared_only: bool = False,
):
    """Construct exact passage geometry for every registered consumer.

    ``prepared_only`` reads only tokenizers already prepared on this device and never downloads one: agent-memory
    imports use it so they wait for model preparation when the required files are missing.
    """
    from daecore.chunking.geometry import PassageGeometry
    from daecore.inference.model.registry import get_embed_spec
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.inference.sequence_budget import RETRIEVAL_PASSAGE_TOTAL_TOKENS

    model_id = str(config.embedder_model)
    if embedder_bundle_path is not None:
        bundle = embedder_bundle_path
    elif prepared_only:
        bundle = _prepared_embedder_bundle(model_id)
    else:
        bundle = stage_embedder_bundle(model_id)
    tokenizer = stage_passage_tokenizer(
        model_id,
        embedder_bundle_path=bundle,
    )
    # The embedder's own window, as the config fingerprint reads it (config.effective_embedder_max_seq).
    embed_spec = get_embed_spec(model_id)
    embedder_max_seq = embed_spec.max_seq_len if embed_spec is not None else RETRIEVAL_PASSAGE_TOTAL_TOKENS
    reranker_tokenizer: Path | None = None
    total_token_limits = [
        RETRIEVAL_PASSAGE_TOTAL_TOKENS,
        int(embedder_max_seq),
    ]
    reranker_model = str(config.reranker_model)
    reranker_spec = RERANK_BUNDLE_SPECS.get(reranker_model)
    if reranker_spec is not None:
        reranker_profile = reranker_spec.sequence_profile
        if reranker_profile is None:
            raise PassageGeometryError("registered reranker has no sequence profile")
        passage_contract = reranker_spec.passage_geometry_identity()
        if passage_contract is None:
            raise PassageGeometryError("registered reranker has no passage geometry identity")
        observed_content_tokenizer = _cached_content_tokenizer_fingerprint(
            str(tokenizer.resolve()),
            _tokenizer_file_stamp(tokenizer),
        )
        if observed_content_tokenizer == reranker_spec.content_tokenizer_sha256:
            reranker_tokenizer = tokenizer
        else:
            from daecore.inference.roles.lora_reranker import (
                resolve_staged_reranker_tokenizer,
                stage_reranker_tokenizer,
            )

            if prepared_only:
                reranker_tokenizer = resolve_staged_reranker_tokenizer(reranker_model)
                if reranker_tokenizer is None:
                    raise PassageGeometryError('the reranking model is not prepared yet')
            else:
                reranker_tokenizer = stage_reranker_tokenizer(reranker_model)
            if reranker_tokenizer is None:
                raise PassageGeometryError(
                    "registered reranker tokenizer could not be staged for passage geometry"
                )
            if (
                _cached_content_tokenizer_fingerprint(
                    str(reranker_tokenizer.resolve()),
                    _tokenizer_file_stamp(reranker_tokenizer),
                )
                != reranker_spec.content_tokenizer_sha256
            ):
                raise PassageGeometryError(
                    "staged reranker tokenizer does not match its registered passage geometry"
                )
        total_token_limits.append(int(reranker_profile.passage_total_tokens))
    counter = _cached_passage_counter(
        str(tokenizer.resolve()),
        _tokenizer_file_stamp(tokenizer),
        str(reranker_tokenizer.resolve()) if reranker_tokenizer is not None else None,
        (
            _tokenizer_file_stamp(reranker_tokenizer)
            if reranker_tokenizer is not None
            else None
        ),
    )
    if reranker_spec is not None:
        observed_template_tokens = counter.count_each("")["reranker"]
        if observed_template_tokens != reranker_profile.single_template_tokens:
            raise PassageGeometryError(
                "retrieval and reranker single-passage template costs differ"
            )
    return PassageGeometry(
        counter=counter,
        max_total_tokens=min(total_token_limits),
    )


__all__ = [
    "PassageGeometryError",
    "document_tokenizer_digests",
    "passage_geometry_for_config",
    "prepared_retrieval_tokenizer",
    "resolve_staged_embedder_bundle",
    "stage_embedder_bundle",
    "stage_passage_tokenizer",
]
