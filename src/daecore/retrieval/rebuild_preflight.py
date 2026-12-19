"""What a refresh can learn about the served index and an unfinished candidate before it starts expensive work."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe


@dataclass(frozen=True)
class RebuildPreflightState:
    """Read-only evidence available before a refresh starts expensive work."""

    served_chunks: int | None = None
    served_embedder_model: str | None = None
    served_embedder_dim: str | None = None
    served_embedder_max_seq: str | None = None
    served_embedding_semantic_sha256: str | None = None
    served_geometry_version: str | None = None
    served_chunking_contract_version: str | None = None
    candidate_name: str | None = None
    candidate_chunks: int | None = None
    candidate_vectors: int | None = None
    candidate_top_sources: tuple[tuple[str, int], ...] = ()
    historical_embed_ms: float | None = None
    historical_perf_sig: str | None = None
    inspection_error: str | None = None


def inspect_rebuild(config) -> RebuildPreflightState:
    """Inspect served/candidate generations without opening a writer."""
    from daecore.storage.index import connections, metadata, pointer
    from daecore.storage.index import generations as gens

    values: dict[str, object] = {}
    errors: list[str] = []
    base = Path(config.index_path)
    try:
        served = pointer.resolve_index_path(base)
        if file_probe.path_exists(served):
            conn = connections.open_db_readonly(served, allow_wal=True)
            try:
                values.update(
                    served_chunks=int(conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
                    ).fetchone()[0]),
                    served_embedder_model=metadata.get_meta(conn, "embedder_model"),
                    served_embedder_dim=metadata.get_meta(conn, "embedder_dim"),
                    served_embedder_max_seq=metadata.get_meta(
                        conn, "embedder_max_seq"
                    ),
                    served_embedding_semantic_sha256=metadata.get_meta(
                        conn, "embedding_semantic_sha256"
                    ),
                    served_geometry_version=metadata.get_meta(
                        conn, "geometry_version"
                    ),
                    served_chunking_contract_version=metadata.get_meta(
                        conn, "chunking_contract_version"
                    ),
                )
                try:
                    perf = json.loads(
                        metadata.get_meta(conn, "ingest_perf") or "{}"
                    )
                    last = perf.get("last") if isinstance(perf, dict) else None
                    if isinstance(last, dict) and last.get("embed_ms") is not None:
                        values["historical_embed_ms"] = float(last["embed_ms"])
                        values["historical_perf_sig"] = str(perf.get("sig") or "")
                except (TypeError, ValueError):
                    pass
            finally:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - preflight evidence is advisory
        errors.append(f"served index: {exception_text.error_kind(exc)}")

    try:
        candidate = gens.next_generation_candidate(base)
        if candidate is not None:
            values["candidate_name"] = candidate.name
            conn = connections.open_db_readonly(candidate, allow_wal=True)
            try:
                try:
                    values["candidate_chunks"] = int(conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
                    ).fetchone()[0])
                    values["candidate_vectors"] = int(conn.execute(
                        "SELECT COUNT(*) FROM chunks "
                        "JOIN chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
                        "WHERE chunks.memory_id IS NULL"
                    ).fetchone()[0])
                    values["candidate_top_sources"] = tuple(
                        (str(row[0] or "<unknown>"), int(row[1]))
                        for row in conn.execute(
                            "SELECT COALESCE(NULLIF(source_path, ''), source, '<unknown>'), "
                            "COUNT(*) AS chunk_count FROM chunks "
                            "WHERE memory_id IS NULL GROUP BY 1 "
                            "ORDER BY chunk_count DESC, 1 LIMIT 3"
                        ).fetchall()
                    )
                except Exception:  # noqa: BLE001 - a pre-schema candidate is valid
                    pass
            finally:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - build performs authoritative validation
        errors.append(f"candidate: {exception_text.error_kind(exc)}")

    if errors:
        values["inspection_error"] = "; ".join(errors)
    return RebuildPreflightState(**values)


__all__ = ['RebuildPreflightState', 'inspect_rebuild']
