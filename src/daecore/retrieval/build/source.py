"""Frozen, bounded source parsing for candidate generation builds."""
from __future__ import annotations

from daecore.parsers import expand_paths


def logical_windows(chunks: list[dict], *, max_groups: int):
    """Yield windows without splitting a logical multi-part section."""
    if max_groups < 1:
        raise ValueError("logical window size must be positive")
    from daecore.retrieval import indexer as ix

    groups = ix.group_logical_sections(chunks)
    for offset in range(0, len(groups), max_groups):
        yield [
            chunk
            for group in groups[offset : offset + max_groups]
            for chunk in group
        ]


def _planned_paths(config, source):
    snapshot_store = getattr(config, "discovery_content_snapshot_store", None)
    if snapshot_store is not None:
        return snapshot_store.planned_source_paths(config.repo_root, source.name)
    return tuple(
        expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        )
    )


def plan_workspace_source_files(config):
    """Freeze source/path occurrences once for progress and parsing parity."""
    return tuple(
        (source, tuple(_planned_paths(config, source)))
        for source in config.sources
    )


def count_planned_source_files(config, *, source_plan=None) -> int:
    """Count the exact source occurrences the iterator will consume."""
    plan = source_plan or plan_workspace_source_files(config)
    return sum(len(paths) for _source, paths in plan)


def iter_workspace_chunk_windows(
    config,
    *,
    max_groups: int,
    projector=None,
    geometry=None,
    source_plan=None,
    on_started=None,
    on_parsed=None,
    on_projected=None,
    on_completed=None,
):
    """Parse the frozen source plan one file at a time.

    ``on_projected`` sees each file's canonical chunks after corpus projection,
    before any of its windows is yielded.
    """
    from daecore.parsers import source_text_overrides
    from daecore.retrieval import indexer as ix

    snapshot_store = getattr(config, "discovery_content_snapshot_store", None)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else {}
    )
    plan = source_plan or plan_workspace_source_files(config)
    with source_text_overrides(source_overrides):
        for source, planned_paths in plan:
            for path in planned_paths:
                if on_started is not None:
                    on_started(source, path)
                chunks, outcome = ix._parse_source_path(
                    source, path, config.repo_root,
                )
                if on_parsed is not None:
                    on_parsed(source, path, outcome, chunks)
                if geometry is not None:
                    chunks = geometry.canonicalize(chunks)
                if projector is not None:
                    workspace_id = str(getattr(config, "workspace_id", "") or "")
                    if not workspace_id:
                        raise ValueError("corpus projection requires a workspace id")
                    for chunk in chunks:
                        chunk["workspace_id"] = workspace_id
                    projector.project_source(chunks, source, archive=config.archive)
                if on_projected is not None:
                    on_projected(source, path, outcome, chunks)
                yield from logical_windows(chunks, max_groups=max_groups)
                if on_completed is not None:
                    on_completed(source, path, outcome, chunks)

__all__ = [
    "count_planned_source_files",
    "iter_workspace_chunk_windows",
    "logical_windows",
    "plan_workspace_source_files",
]
