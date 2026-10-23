"""Build-capture derivation of file-system change targets.

The full-index build uses precise source targets to detect edits during a
candidate build. The long-running daemon deliberately watches one recursive
root per workspace and filters events through current admission policy; sharing
this fine-grained list there would create one watchdog emitter per source.

Scope boundary: this derivation is deliberately narrow. It does NOT consult the
workspace registry, discover consented native-memory sources, or filter targets
by on-disk existence.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from daecore import file_probe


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
        # Watch the workspace root non-recursively so root-level document
        # events surface even when every declared source lives below it.
        # (Corpus policy lives in the installation's configuration
        # authority, observed by the daemon's own config observer — never
        # via repository files.)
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
                if file_probe.path_is_file(p):
                    specs.append((p.parent, False))
                elif file_probe.path_is_dir(p):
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
