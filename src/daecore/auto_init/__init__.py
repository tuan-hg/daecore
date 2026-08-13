"""Filesystem discovery substrate for convention-based corpus discovery.

This package's role narrowed to ONE job: walk a repo and surface the files
plausibly worth indexing (`walker.discover_candidates`) -- the cheap, model-
free, skip-dir-aware filesystem layer. The three-stage knowledge-vs-junk
decision and synthetic-config synthesis live in
`daecore.admission`, which consumes this walker.

Indexing is driven by convention discovery: the admission cascade admits a
workspace's knowledge documents and the registry records the workspace. An
operator can declare sources in that workspace's stanza in the installation
configuration authority; discovery never writes into the repository.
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
