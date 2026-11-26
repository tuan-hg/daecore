"""Which files each declared source matches: the discovery inventory, the frozen source
plan, collection and preimage checks, and the declared-source data-loss guard."""
from __future__ import annotations

import sys

from daecore import term
from daecore.config import Config


def _pin_build_authority_revision(config: Config, registry) -> Config:
    """Pin the corpus plane represented by the build's registry snapshot.

    Intake may commit a registry+authority transaction after a caller loaded
    its process config but before it enters the build core.  Re-resolving the
    corpus plane here makes that already-committed snapshot the build preimage
    while preserving the caller's process-stable and hard-geometry settings.
    Synthetic configs carry no configuration geometry identity and stay untouched.
    """
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config import (
        config_from_authority,
        load_authority,
        project_corpus_plane,
        validate_authority_document,
    )

    doc = load_authority('exact')
    validate_authority_document(doc, registry)
    requested = config_from_authority(doc, registry=registry)
    return project_corpus_plane(config, requested)


class EmptyRebuildError(RuntimeError):
    """Raised when a rebuild would produce zero chunks against an existing
    non-empty index. The atomic-rebuild restore path will reinstate the
    prior index from the snapshot. Set `DAECORE_ALLOW_EMPTY_REBUILD=1` to
    explicitly proceed (e.g. when intentionally clearing an index).
    """


def guard_unmatched_sources(zero_names, prev_counts_by_source, *, workspace_id, allow_empty, other_chunk_count):
    """Warn on every unmatched declaration and refuse the loss of its published passages without authorization."""
    if not zero_names:
        return ()
    collapsed = sorted(
        (name, prev_counts_by_source.get(name, 0))
        for name in zero_names
        if prev_counts_by_source.get(name, 0) > 0
    )
    for name in sorted(zero_names):
        prev = prev_counts_by_source.get(name, 0)
        prev_note = (
            f' (previously contributed {term.count(prev, "indexed chunk")})' if prev else ''
        )
        term.step(
            'warn',
            'Declared source matched no files',
            detail=(
                f'{name!r} in workspace {workspace_id!r}{prev_note}; '
                f'other sources still provide {term.count(other_chunk_count, "chunk")}'
            ),
            stream=sys.stderr,
        )
    if not collapsed:
        return ()
    names = ", ".join(f"{n!r} ({term.count(c, 'chunk')})" for n, c in collapsed)
    if allow_empty:
        term.step(
            'warn',
            'Source removal explicitly allowed',
            detail=(
                'DAECORE_ALLOW_EMPTY_REBUILD is set; dropping previously indexed '
                f'content for zero-matching source(s): {names}'
            ),
            stream=sys.stderr,
        )
        return tuple(name for name, _ in collapsed)
    raise EmptyRebuildError(
        f"declared source(s) in workspace {workspace_id!r} now match 0 files "
        f"but previously contributed indexed rows: {names}. Refusing to "
        f"silently drop that content — the discovery lane cannot re-admit "
        f"non-markdown suffixes, so the whole-index empty guard does not catch "
        f"this. Check the source path and files for a moved directory or a typo. "
        f"Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force the drop."
    )
