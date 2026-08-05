"""Shared derivation of file-system watch targets from source configuration.

The daemon file-watcher and the index build must never disagree about which
directories back the configured ``[[sources]]``. This module is the single
source of truth for that mapping: given resolved workspace configs, it returns
the ``(directory, recursive)`` watch targets implied by each source's ``path``
and ``path_glob``.

Scope boundary: this derivation is deliberately narrow. It does NOT consult the
workspace registry, discover consented native-memory sources, or filter targets
by on-disk existence. Those impure concerns belong to the daemon watcher, which
composes this pure core with its own resolution. Keeping them out here is what
lets the build reuse the exact same derivation.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def derive_watch_specs(configs: Iterable[object]) -> list[tuple[Path, bool]]:
    """Map every config's sources into ``(abs_dir, recursive)`` watch targets.

    Each config is any object exposing ``repo_root`` and ``sources`` (each
    source exposing ``path``, ``path_glob``, and ``recursive``). ``path`` and
    ``path_glob`` are independent arms -- a source may contribute via both.

    Rules:
      - ``path`` at a file: watch its parent directory, non-recursive.
      - ``path`` at a directory: watch it with the source's ``recursive`` flag.
      - ``path_glob``: watch the literal prefix before the first wildcard
        character (``*``, ``?``, or ``[``); when the glob begins with a wildcard
        the literal prefix is empty and the repo root is watched. The target is
        recursive iff the glob contains ``**`` or the source declares
        ``recursive``.

    Duplicate directories are folded and recursive wins over non-recursive.
    Existence is intentionally NOT checked: a still-absent ``path_glob`` base is
    returned so the caller's own existence filter can drop it uniformly.
    """
    specs: list[tuple[Path, bool]] = []
    for cfg in configs:
        # `.daecoreignore` is a workspace-wide policy file. Watching the root
        # non-recursively lets the event layer surface its required full
        # reconciliation even when every declared source lives below it.
        specs.append((Path(cfg.repo_root).resolve(), False))
        if getattr(cfg, "admission_report", None) is not None:
            # Discovery owns a workspace surface, not only the directories
            # that happened to contain admitted files at build time. This also
            # covers a declared-plus-discovery workspace before its first
            # additional file is admitted. Every event still passes through
            # the one-file walker and admission cascade before projection.
            specs.append((Path(cfg.repo_root).resolve(), True))
        for source in cfg.sources:
            if source.path:
                p = (cfg.repo_root / source.path).resolve()
                if p.is_file():
                    specs.append((p.parent, False))
                elif p.is_dir():
                    specs.append((p, bool(source.recursive)))
            if source.path_glob:
                wild = next(
                    (i for i, ch in enumerate(source.path_glob) if ch in "*?["),
                    len(source.path_glob),
                )
                prefix = source.path_glob[:wild].rstrip("/")
                base = (
                    (cfg.repo_root / prefix).resolve()
                    if prefix
                    else cfg.repo_root.resolve()
                )
                recursive = "**" in source.path_glob or bool(source.recursive)
                specs.append((base, recursive))
    by_dir: dict[Path, bool] = {}
    for directory, recursive in specs:
        by_dir[directory] = by_dir.get(directory, False) or recursive
    return [(directory, recursive) for directory, recursive in by_dir.items()]


__all__ = ["derive_watch_specs"]
