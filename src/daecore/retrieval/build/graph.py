"""Bounded reference-graph construction for candidate generations."""
from __future__ import annotations

import sys

from daecore import storage
from daecore.retrieval.build.source import _planned_paths


def rebuild_references(conn, workspaces, *, batch_size: int = 512) -> int:
    """Rebuild graph edges using keyset-paged chunk windows."""
    if batch_size < 1:
        raise ValueError("graph batch size must be positive")
    from daecore.graph import extract as graph_extract

    conn.execute("DELETE FROM chunk_references")
    conn.commit()
    total = 0
    for prepared in workspaces:
        config = prepared.config
        if not config.graph.enabled or not config.graph.patterns:
            continue
        indexed_files = []
        for source in config.sources:
            indexed_files.extend(_planned_paths(config, source))
        registry = graph_extract.build_reference_registry(
            config.repo_root, indexed_files
        )
        print(f"  reference registry: {len(registry)} keys", file=sys.stderr)
        compiled = graph_extract.compile_patterns(config.graph)
        workspace_id = str(prepared.entry.workspace_id)
        after_rowid = 0
        while True:
            rows = conn.execute(
                "SELECT rowid, id, content, source_path FROM chunks "
                "WHERE memory_id IS NULL AND workspace_id = ? AND rowid > ? "
                "ORDER BY rowid LIMIT ?",
                (workspace_id, after_rowid, batch_size),
            ).fetchall()
            if not rows:
                break
            conn.execute("BEGIN")
            try:
                for row in rows:
                    refs = graph_extract.extract_references(
                        str(row[2]), registry, compiled
                    )
                    own_path = row[3] or ""
                    refs = [(dst, kind, conf) for dst, kind, conf in refs if dst != own_path]
                    total += storage.insert_references(conn, str(row[1]), refs)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            after_rowid = int(rows[-1][0])
    print(f"  chunk_references rows: {total} edges inserted", file=sys.stderr)
    return total


__all__ = ["rebuild_references"]
