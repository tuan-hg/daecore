"""Active passage token counter and token limit shared by builds and imports."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from daecore import file_probe
from daecore.tokenizer_assets import load_untruncated_tokenizer


class PassageGeometryError(ValueError):
    """Raised when passage geometry cannot be constructed consistently for the active models."""


def document_tokenizer_digests() -> frozenset[str]:
    """Artifact identities qualified for exact document counts without character positions."""
    from daecore.inference.model.registry import SEARCH_TOKENIZER_SHA256
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.model_ids import RERANKER_MODEL_ID

    spec = RERANK_BUNDLE_SPECS.get(RERANKER_MODEL_ID)
    hashes = {SEARCH_TOKENIZER_SHA256}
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


# Exact file bytes, content fingerprints and two-token single templates qualified together.
_VERIFIED_CONTENT = {
    '216e2a79606fe879c9f17c529c71cd241338407fd5646b595ffd3c4b9ea1d503':
        'fd0ed01e5ece1180b4ab14645493e7df6b18906717ace3075fafa53b35928b76',
    '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30':
        '6f9182ddbd1771a33efa005a49940184bd36829fb9d300320e669cd0bc8b81af',
}


@dataclass(frozen=True)
class _Tokenizer:
    path: Path
    digest: str
    content: str
    stamp: tuple[int, ...]


def _inspect(path, *, check_content=True):
    path = path.resolve()
    return _inspect_staged(path, _tokenizer_file_stamp(path), check_content)


@lru_cache(maxsize=16)
def _inspect_staged(path, stamp, check_content):
    from daecore.inference.sequence_budget import content_tokenizer_fingerprint

    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    content = _VERIFIED_CONTENT.get(digest, '')
    if check_content and not content:
        content = content_tokenizer_fingerprint(path)
    if _tokenizer_file_stamp(path) != stamp:
        raise PassageGeometryError('tokenizer changed during verification')
    return _Tokenizer(path, digest, content, stamp)


@lru_cache(maxsize=16)
def _cached_passage_counter(retrieval, reranker):
    from tokenizers import __version__

    from daecore.chunking.counter import CompositeTotalTokenCounter

    files = {'retrieval': retrieval.path}
    if reranker is None:
        return CompositeTotalTokenCounter.from_files(files), None
    files['reranker'] = reranker.path
    digests = {'retrieval': retrieval.digest, 'reranker': reranker.digest}
    if __version__ in ('0.22.2', '0.23.3') and set(digests.values()) <= _VERIFIED_CONTENT.keys():
        return CompositeTotalTokenCounter.from_files(files, verified_sha256=digests), 2
    counter = CompositeTotalTokenCounter.from_files(files)
    if counter.artifact_sha256 != digests:
        raise PassageGeometryError('tokenizer changed during verification')
    return counter, counter.count_each('')['reranker']


def _reranker_tokenizer(model, spec, retrieval, prepared_only):
    from daecore.inference.roles.lora_reranker import (
        resolve_staged_reranker_tokenizer,
        stage_reranker_tokenizer,
    )

    if retrieval.content == spec.content_tokenizer_sha256:
        return retrieval
    if prepared_only:
        path = resolve_staged_reranker_tokenizer(model)
        if path is None:
            raise PassageGeometryError('the reranking model is not prepared yet')
    else:
        path = stage_reranker_tokenizer(model)
        if path is None:
            raise PassageGeometryError('registered reranker tokenizer could not be staged for passage geometry')
    reranker = _inspect(path)
    if reranker.content != spec.content_tokenizer_sha256:
        raise PassageGeometryError('staged reranker tokenizer does not match its registered passage geometry')
    return reranker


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
    """Check passage rules. Agent imports use prepared_only to avoid downloading missing models."""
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
    embed_spec = get_embed_spec(model_id)
    embedder_max_seq = embed_spec.max_seq_len if embed_spec is not None else RETRIEVAL_PASSAGE_TOTAL_TOKENS
    reranker_tokenizer = None
    total_token_limits = [
        RETRIEVAL_PASSAGE_TOTAL_TOKENS,
        int(embedder_max_seq),
    ]
    reranker_model = str(config.reranker_model)
    reranker_spec = RERANK_BUNDLE_SPECS.get(reranker_model)
    retrieval = _inspect(tokenizer, check_content=reranker_spec is not None)
    if reranker_spec is not None:
        reranker_profile = reranker_spec.sequence_profile
        if reranker_profile is None:
            raise PassageGeometryError("registered reranker has no sequence profile")
        passage_contract = reranker_spec.passage_geometry_identity()
        if passage_contract is None:
            raise PassageGeometryError("registered reranker has no passage geometry identity")
        reranker_tokenizer = _reranker_tokenizer(reranker_model, reranker_spec, retrieval, prepared_only)
        total_token_limits.append(int(reranker_profile.passage_total_tokens))
    counter, template_tokens = _cached_passage_counter(retrieval, reranker_tokenizer)
    if reranker_spec is not None and template_tokens != reranker_profile.single_template_tokens:
        raise PassageGeometryError("retrieval and reranker single-passage template costs differ")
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
