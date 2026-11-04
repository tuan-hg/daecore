"""Whether a new profile changes the embeddings the index serves.

The running index, the served profile and the candidate's profile are compared here, so an update can plan a rebuild
before it changes anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ConfigUnavailableError(RuntimeError):
    """Configuration could not load — a hard stop, not compat uncertainty.

    Candidate convergence needs this same configuration. An unreadable index
    can require a fenced rebuild, but invalid configuration must be repaired
    before the updater can plan that work.
    """


@dataclass(frozen=True)
class ServedEmbeddingIdentity:
    contract: str
    corpus_provider: str
    corpus_realization: str
    query_realization: str
    generation: int | None


_UNREADABLE_EMBEDDING_IDENTITY = ServedEmbeddingIdentity(
    contract='unreadable',
    corpus_provider='unreadable',
    corpus_realization='unreadable',
    query_realization='unreadable',
    generation=None,
)


def embedding_transition_required(
    served: ServedEmbeddingIdentity | None,
    target_profile,
) -> bool:
    """Whether activating ``target_profile`` first owes new corpus vectors."""
    if served is None:
        return False
    from daecore.inference.profile import ModelRole

    target_corpus = target_profile.placement(ModelRole.CORPUS_EMBEDDING)
    target_query = target_profile.placement(ModelRole.QUERY_EMBEDDING)
    return (
        served.generation is None
        or served.contract != target_profile.embedding_compatibility.contract_id
        or served.corpus_provider != target_corpus.provider
        or served.corpus_realization != target_corpus.realization
        or served.query_realization != target_query.realization
    )


def _runtime_targets_match(recorded: object, current: Path | None) -> bool:
    if recorded is None or current is None:
        return recorded is None and current is None
    try:
        return Path(str(recorded)).resolve() == Path(current).resolve()
    except OSError:
        return False


def profile_record_needs_rewrite(
    record,
    *,
    target_profile,
    requested_mode: str,
    requested_source: str,
    current_runtime: Path | None,
    runtime_version: str,
    runtime_distribution: str,
    profile_suspect: bool,
) -> bool:
    """Whether verified runtime reality differs from the persisted authority."""
    if record is None:
        return True
    runtime = record.active_runtime
    return bool(
        record.active_profile != target_profile.profile_id
        or record.requested_mode != requested_mode
        or record.requested_source != requested_source
        or runtime.get('onnx_runtime_version') != runtime_version
        or runtime.get('distribution') != runtime_distribution
        or not _runtime_targets_match(runtime.get('runtime_target'), current_runtime)
        or record.verification.get('result') != 'pass'
        or record.acceleration_unfinished is not None
        or profile_suspect
    )


def index_embedding_identity() -> ServedEmbeddingIdentity | None:
    """The complete execution identity of the served index.

    ``None`` means no index exists. A present generation must carry every
    execution field; missing or unreadable metadata returns one explicit
    unreadable identity so the caller requires candidate-owned convergence.
    This never treats incomplete stamps as a compatible no-op.
    """
    from daecore.config import load_config

    try:
        config = load_config()
    except Exception as exc:  # noqa: BLE001 - the caller names the fault
        from daecore.term import reason

        raise ConfigUnavailableError(reason(exc)) from exc
    try:
        from daecore.storage.index import connections, metadata
        from daecore.storage.index.generations import index_exists

        if not index_exists(config.index_path):
            return None
        from daecore.storage.index.pointer import read_pointer

        pointer = read_pointer(config.index_path)
        conn = connections.open_db_readonly(config.index_path, allow_wal=True)
        try:
            values = {
                key: metadata.get_meta(conn, key)
                for key in (
                    'embed_compat_contract',
                    'corpus_embed_provider',
                    'corpus_embed_realization',
                    'query_embed_realization',
                )
            }
        finally:
            conn.close()
        if any(value is None for value in values.values()):
            return _UNREADABLE_EMBEDDING_IDENTITY
        return ServedEmbeddingIdentity(
            contract=str(values['embed_compat_contract']),
            corpus_provider=str(values['corpus_embed_provider']),
            corpus_realization=str(values['corpus_embed_realization']),
            query_realization=str(values['query_embed_realization']),
            generation=pointer.generation if pointer is not None else None,
        )
    except Exception:  # noqa: BLE001 - uncertainty must not skip the gate
        return _UNREADABLE_EMBEDDING_IDENTITY


__all__ = [
    'ConfigUnavailableError',
    'ServedEmbeddingIdentity',
    'embedding_transition_required',
    'index_embedding_identity',
    'profile_record_needs_rewrite',
]
