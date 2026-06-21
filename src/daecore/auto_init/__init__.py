"""Filesystem discovery substrate for convention-based corpus discovery.

This package's role narrowed to ONE job: walk a repo and surface the files
plausibly worth indexing (`walker.discover_candidates`) -- the cheap, model-
free, skip-dir-aware filesystem layer. The knowledge-vs-junk admission decision
(Stage-1 sniff + Stage-2 centroid) and the synthetic-config synthesis live in
`daecore.admission`, which consumes this walker.

The legacy `init --auto` pipeline (parser-shape inference, source grouping,
collision-safe naming, and `daecore.toml` emission) was deleted: Daecore no
longer emits a `daecore.toml`. Indexing is driven by pure convention discovery
-- the admission cascade admits a workspace's knowledge docs and the registry
records the workspace. A `daecore.toml` remains an optional power-user override
(read first by the indexer when present), never machine-written.
"""
from __future__ import annotations

from daecore.auto_init.walker import (
    Candidate,
    ExcludedPath,
    discover_candidates,
)

__all__ = [
    'Candidate',
    'ExcludedPath',
    'discover_candidates',
]
