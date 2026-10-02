"""Checkpoint identity for re-embedding an unpublished index generation."""
from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from daecore import term
from daecore.config import Config
from daecore.inference import residency
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import discovery, global_build
from daecore.retrieval.build import residency as build_residency
from daecore.retrieval.build.state import BuildStateIntegrityError, clear_finalized_build_receipt
from daecore.storage.index import chunk_projection, connections, metadata, model_policy, profiles
from daecore.storage.index.search_atoms import search_revision
from daecore.term import Progress
from daecore.term import task as _term_task

_CHECKPOINT_KEY = 'reembed_checkpoint'


class ReembedSourceChanged(RuntimeError):
    """The serving input changed before its replacement could be published."""


def source_identity(conn, source_path: str | Path) -> dict:
    """Read the source watermark in one SQLite snapshot owned by the caller."""
    return {
        'path': str(Path(source_path).resolve()),
        'rebuild_nonce': metadata.get_meta(conn, 'rebuild_nonce'),
        'search_revision': search_revision(conn),
    }


def read_source_identity(source_path: str | Path) -> dict:
    conn = connections.open_db_readonly(source_path, allow_wal=True)
    try:
        conn.execute('BEGIN')
        return source_identity(conn, source_path)
    finally:
        conn.close()


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def read_checkpoint(conn, identity: dict) -> bool | None:
    """Return ready/unfinished only for this exact operation identity."""
    raw = metadata.get_meta(conn, _CHECKPOINT_KEY)
    if raw is None:
        return None
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {'identity', 'ready'}
                or type(value['ready']) is not bool
                or _json(value['identity']) != _json(identity)):
            return None
        return value['ready']
    except (ValueError, TypeError):
        return None


def verify_coverage(conn) -> int:
    """Every exact text, including memory-only text, must have one vector and its sign code."""
    count = int(conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0])
    vectors = int(conn.execute('SELECT count(*) FROM vec_chunks').fetchone()[0])
    codes = int(conn.execute('SELECT count(*) FROM vec_codes').fetchone()[0])
    missing = conn.execute(
        'SELECT 1 FROM search_atoms a LEFT JOIN vec_chunks v ON v.rowid=a.atom_id '
        'LEFT JOIN vec_codes c ON c.rowid=a.atom_id '
        'WHERE v.rowid IS NULL OR c.rowid IS NULL LIMIT 1',
    ).fetchone()
    if vectors != count or codes != count or missing is not None:
        raise BuildStateIntegrityError('re-embed did not cover every search text')
    return count


def compatible_candidate(path: Path, identity: dict) -> bool:
    """Environmental read errors propagate; mismatched work is not reused."""
    from daecore.storage.index.chunk_projection import vector_schema_matches

    conn = connections.open_db_readonly(path, allow_wal=True)
    try:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='daecore_meta'").fetchone() is None:
            return False
        ready = read_checkpoint(conn, identity)
        if ready is None:
            return False
        if not vector_schema_matches(conn, identity['dimension']):
            return False
        if conn.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            return False
        if ready:
            try:
                verify_coverage(conn)
            except BuildStateIntegrityError:
                return False
        return True
    finally:
        conn.close()


def initialize(conn, identity: dict) -> None:
    """Clear inherited vectors and bind the replacement in one transaction."""
    orphan = conn.execute(
        'SELECT 1 FROM search_atoms a WHERE NOT EXISTS ('
        'SELECT 1 FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id '
        'WHERE r.atom_id=a.atom_id) LIMIT 1',
    ).fetchone()
    if orphan is not None:
        raise BuildStateIntegrityError('search text has no canonical occurrence; rebuild the index')
    conn.execute('BEGIN')
    try:
        chunk_projection.recreate_vec_chunks(conn, identity['dimension'])
        # A copied full-build receipt describes the old vectors and model.
        clear_finalized_build_receipt(conn)
        write_checkpoint(conn, identity, ready=False)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def write_checkpoint(conn, identity: dict, *, ready: bool) -> None:
    """Caller commits this with the state transition it describes."""
    metadata.set_meta(conn, _CHECKPOINT_KEY, _json({'identity': identity, 'ready': ready}))


def reembed_index(
    config: Config,
    *,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
) -> dict:
    """Re-embed every existing chunk's stored content with the configured
    embedder, swapping ONLY the dense vectors + embedder meta.

    Skips re-parse and re-classification: chunks, FTS/BM25, facet stamps, graph
    references, and memory rows are content-derived and embedder-independent,
    so they are preserved verbatim. This is the fast path for an embedder swap
    (an embedder change is not a content change) — it halves a refresh by
    skipping the parser + classifier passes.

    Falls back to a full ``build_index`` in two cases: (1) no existing
    populated index (nothing to re-embed from), and (2) the corpus drifted
    since the last build (``_reembed_content_drift`` — modified/added/removed
    sources). Case 2 is the safety guard: re-vectoring existing chunks while
    advancing the freshness markers would otherwise stamp stale text as
    current, so a full build (which re-reads sources AND swaps the embedder)
    runs instead.

    Each vector batch commits into an unpublished generation copy. Compatible
    interrupted work resumes from its missing vectors; source, configuration,
    and provider changes cannot reuse that progress. Metadata is finalized and
    source currency rechecked before the atomic pointer flip. Readers keep the
    serving generation until publication; failure never deletes their file.
    """
    from daecore.storage.index import generations as gens
    from daecore.storage.index import pointer

    started = time.perf_counter()
    base_path = Path(config.index_path)
    db_path = str(pointer.resolve_index_path(base_path))
    if not global_build._existing_index_is_populated(db_path):
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail='no populated index exists to re-embed',
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    layout_drift = freshness._reembed_layout_drift(db_path)
    if layout_drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=str(layout_drift),
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    # Content-drift guard: reembed re-vectors the EXISTING chunks and never
    # re-reads sources. If the corpus changed since the last build, advancing
    # the freshness markers (config_hash + indexed_at) would stamp stale text
    # as current — a green refresh hiding wrong recall. A full build is the
    # right action then (it picks up the content AND the embedder swap), so
    # fall back to it rather than silently re-vectoring stale content. The
    # check resolves workspaces without an admission session, so it may run
    # ahead of the residency gate below; it has to, because its fallback
    # re-gates as FULL.
    drift = freshness._reembed_content_drift(config)
    if drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=f'{drift}; re-embed-only does not re-read sources',
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    # Residency gate — after the two full-build fallbacks (which re-gate as
    # FULL inside build_index) and before this path's own embedder load. A
    # reembed re-vectors every chunk, so it escalates like a heavy build.
    build_residency._residency_gate(config, residency.BuildClass.REEMBED)

    effective_embedder = config.embedder_model
    effective_dim = model_policy.infer_embed_dim(effective_embedder)
    from daecore.retrieval.build.identity import (
        embedding_semantic_sha256_for_config,
        passage_geometry_for_config,
        stage_embedder_bundle,
    )

    staged_bundle = stage_embedder_bundle(effective_embedder)
    geometry = passage_geometry_for_config(
        config,
        embedder_bundle_path=staged_bundle,
    )
    geometry_drift = freshness._reembed_geometry_drift(db_path, geometry)
    if geometry_drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=str(geometry_drift),
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)
    embedding_fingerprint = embedding_semantic_sha256_for_config(
        config,
        embedder_bundle_path=staged_bundle,
    )
    from daecore.retrieval.build import reembed as checkpoint

    with gens.generation_lease(base_path):
        if str(pointer.resolve_index_path(base_path)) != db_path:
            raise checkpoint.ReembedSourceChanged('serving generation changed; repeat the refresh')
        identity = {
            'source': checkpoint.read_source_identity(db_path),
            'embedding': embedding_fingerprint,
            'configuration': (config.registry_signature or '') if config.is_global else config.index_signature(),
            'dimension': effective_dim,
        }
        adoption = gens.adopt_or_begin_generation(
            base_path, adopt_probe=lambda path: checkpoint.compatible_candidate(path, identity),
        )
        target = adoption.target
        if not adoption.adopted:
            connections.snapshot_index_copy(db_path, target)
            candidate = connections.open_db(target)
            try:
                if checkpoint.source_identity(candidate, db_path) != identity['source']:
                    raise checkpoint.ReembedSourceChanged('index changed while copied; repeat the refresh')
                checkpoint.initialize(candidate, identity)
            finally:
                candidate.close()
        # Keep unpublished progress on every interruption. A publication error
        # may already have installed this file, so neither side is deleted.
        result = _reembed_core(
            config, str(target), effective_embedder, effective_dim,
            embedding_fingerprint=embedding_fingerprint, checkpoint_identity=identity,
        )
        source_rebuild_nonce = result.pop('_source_rebuild_nonce', None)

        def source_drift():
            if checkpoint.read_source_identity(db_path) != identity['source']:
                return 'index changed during re-embedding'
            return freshness._reembed_content_drift(config)

        drift = source_drift()
        if drift is not None:
            raise checkpoint.ReembedSourceChanged(f'{drift}; repeat the refresh')
        if generation_activator is None:
            gens.commit_generation(base_path, target)
        else:
            generation_activator(
                base_path, target, None,
                expected_source_rebuild_nonce=source_rebuild_nonce,
                source_drift_validator=source_drift,
            )
        gens.prune_generations(base_path)

    duration_ms = (time.perf_counter() - started) * 1000
    result[global_build.LAST_INDEX_DURATION_MS_META] = duration_ms
    global_build._record_last_index_duration(str(target), duration_ms)
    return result


def _reembed_full_fallback(config: Config, generation_activator) -> dict:
    """Keep paired activation when re-embed must widen to a full rebuild."""
    if generation_activator is None:
        return global_build.build_index(config)
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise discovery.EmptyRebuildError(
            "no workspace registered — nothing to rebuild for profile activation"
        )
    return global_build.build_global_index(
        config,
        registry,
        generation_activator=generation_activator,
    )


def _reembed_core(
    config: Config,
    db_path: str,
    effective_embedder: str,
    effective_dim: int,
    *,
    embedding_fingerprint: str,
    checkpoint_identity: dict,
) -> dict:
    """Resume vectors in an unpublished generation and seal its final metadata."""
    from daecore.retrieval.build import reembed as checkpoint
    from daecore.retrieval.build.state import WalCheckpointCadence
    from daecore.retrieval.build.vectors import embed_missing_texts

    conn = connections.open_db(db_path)
    try:
        text_count = int(conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0])
        source_rebuild_nonce = checkpoint_identity['source']['rebuild_nonce']
        ready = checkpoint.read_checkpoint(conn, checkpoint_identity)
        if ready is None:
            raise RuntimeError('re-embed checkpoint does not match this operation')
        cached = int(conn.execute('SELECT count(*) FROM vec_chunks').fetchone()[0])
        if ready:
            checkpoint.verify_coverage(conn)
            return {
                'chunk_count': profiles.get_chunk_count(conn), 'cached': cached,
                'embedded': 0, 'mode': 'reembed', '_source_rebuild_nonce': source_rebuild_nonce,
            }

        embedded = 0
        if cached < text_count:
            # Filtered so the printed list is what embedding actually runs on —
            # a demoted provider printed as active is a silent-downgrade report.
            providers = embedders.embed_providers_for_model(effective_embedder)
            if providers:
                from daecore.term import emit_line
                emit_line(f"  embedder providers: {providers}", stream=sys.stderr)
            with _term_task('Loading embedder', stream=sys.stderr) as _t:
                model = embedders.make_embedder(providers=providers, model_id=effective_embedder)
                _t.stop(detail=effective_embedder)
            try:
                with Progress('Re-embedding index', text_count) as progress:
                    metrics = embed_missing_texts(
                        conn, model, batch_size=embedders.EMBED_BATCH_SIZE, include_memory=True,
                        checkpoint_cadence=WalCheckpointCadence(),
                        on_progress=lambda completed, _pending: progress.update(cached + completed),
                    )
            finally:
                del model
            embedded = metrics.embedded
        checkpoint.verify_coverage(conn)
        from uuid import uuid4 as _uuid4

        conn.execute('BEGIN')
        try:
            from daecore.config import effective_embedder_max_seq
            from daecore.inference.model.registry import embed_model_fingerprint
            metadata.set_meta(conn, 'embedder_model', effective_embedder)
            metadata.set_meta(
                conn,
                'embedder_fingerprint',
                embed_model_fingerprint(effective_embedder),
            )
            metadata.set_meta(conn, 'embedder_dim', str(effective_dim))
            metadata.set_meta(
                conn, 'embedder_max_seq',
                str(effective_embedder_max_seq(effective_embedder)),
            )
            metadata.set_meta(
                conn,
                'embedding_semantic_sha256',
                embedding_fingerprint,
            )
            from daecore.inference.profile import ModelRole, active_profile

            active = active_profile().profile
            corpus = active.placement(ModelRole.CORPUS_EMBEDDING)
            query = active.placement(ModelRole.QUERY_EMBEDDING)
            for key, value in (
                (
                    'embed_compat_contract',
                    active.embedding_compatibility.contract_id,
                ),
                ('corpus_embed_provider', corpus.provider),
                ('corpus_embed_realization', corpus.realization),
                ('query_embed_realization', query.realization),
                ('execution_profile', active.profile_id),
            ):
                metadata.set_meta(conn, key, str(value))
            metadata.set_meta(conn, 'indexed_at', str(int(time.time())))
            metadata.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            metadata.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            # Match the full-build hash authority: a global index keys staleness
            # off registry_signature, while a single
            # repo off index_signature. Writing the wrong one here makes the
            # next refresh see a config-hash mismatch and discard the reembed
            # with a full rebuild.
            config_sig = (
                (config.registry_signature or '') if config.is_global
                else config.index_signature()
            )
            metadata.set_meta(conn, 'config_hash', config_sig)
            checkpoint.write_checkpoint(conn, checkpoint_identity, ready=True)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        n = profiles.get_chunk_count(conn)
        return {
            'chunk_count': n,
            'cached': cached,
            'embedded': embedded,
            'mode': 'reembed',
            '_source_rebuild_nonce': source_rebuild_nonce,
        }
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 untriaged
            pass
