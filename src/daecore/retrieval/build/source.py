"""Frozen, bounded source parsing for candidate generation builds."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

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


def auto_sources_enabled(config, *, allow_scanner_fallback: bool) -> bool:
    """Resolve the scanner fail-closed posture before any source is yielded."""
    if not any(getattr(source, "parser", None) == "auto" for source in config.sources):
        return False
    from daecore.retrieval import indexer as ix

    try:
        ix._scan_and_filter_auto_chunks([])
    except ix.ScannerUnavailableError:
        if not allow_scanner_fallback:
            raise
        return False
    return True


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
    include_auto: bool,
    enrich: bool,
    max_groups: int,
    projector=None,
    geometry=None,
    source_plan=None,
    on_started=None,
    on_parsed=None,
    on_completed=None,
):
    """Parse the frozen source plan one file at a time."""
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
            is_auto = getattr(source, "parser", None) == "auto"
            if is_auto and not include_auto:
                if any((on_started, on_parsed, on_completed)):
                    for path in planned_paths:
                        if on_started is not None:
                            on_started(source, path)
                        if on_parsed is not None:
                            on_parsed(source, path, None, [])
                        if on_completed is not None:
                            on_completed(source, path, None, [])
                continue
            for path in planned_paths:
                if on_started is not None:
                    on_started(source, path)
                chunks, outcome = ix._parse_source_path(
                    source, path, config.repo_root,
                )
                if is_auto:
                    chunks = ix._scan_and_filter_auto_chunks(chunks)
                if enrich:
                    chunks = ix._enrich_chunks_after_parse(config, chunks, full_corpus=False)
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
                    projector.project_source(chunks, source)
                yield from logical_windows(chunks, max_groups=max_groups)
                if on_completed is not None:
                    on_completed(source, path, outcome, chunks)


def run_incremental_induction(
    config,
    *,
    include_auto: bool,
    max_groups: int,
) -> bool:
    """Regenerate an induction sidecar from bounded parsing windows."""
    if not config.induce.enabled or not config.induce.reinduce_on_index:
        return False
    from daecore.parsers import induced_rules, inducer
    from daecore.retrieval import indexer as ix

    snapshot_store = getattr(config, "discovery_content_snapshot_store", None)
    if snapshot_store is None:
        raise ValueError("induction requires an admission-frozen source snapshot")
    signature_rows = [
        (
            str(source.name),
            str(fingerprint.rel_path).replace("\\", "/"),
            str(fingerprint.sha256),
        )
        for source in config.sources
        if include_auto or getattr(source, "parser", None) != "auto"
        for fingerprint in snapshot_store.source_inventory_for(source.name)
    ]
    signature_payload = json.dumps(
        sorted(signature_rows),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    signature = "sha256:" + hashlib.sha256(
        signature_payload.encode("utf-8")
    ).hexdigest()
    needed, _reason = inducer.should_reinduce(
        config.repo_root, current_signature=signature
    )
    if not needed:
        return False
    accumulator = inducer.InductionAccumulator(
        config=inducer.InductionConfig(
            confidence_threshold=config.induce.confidence_threshold,
            min_corpus_size=config.induce.min_corpus_size,
        )
    )
    saw_shape = False
    for window in iter_workspace_chunk_windows(
        config,
        include_auto=include_auto,
        enrich=False,
        max_groups=max_groups,
    ):
        for shape, chunks in ix._group_chunks_by_shape(window).items():
            saw_shape = True
            accumulator.add(shape, chunks)
    if not saw_shape:
        # Legacy named-parser chunks carry no parser_trace. Re-induction has
        # no evidence in that posture, so preserve the last promoted sidecar
        # instead of replacing it with an empty rule set.
        return False
    promoted, rejected = accumulator.finish()
    inducer.emit_sidecar(
        config.repo_root,
        promoted=promoted,
        rejected=rejected,
        corpus_signature=signature,
        induced_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        config=accumulator.config,
    )
    induced_rules._clear_cache()
    return True


__all__ = [
    "auto_sources_enabled",
    "count_planned_source_files",
    "iter_workspace_chunk_windows",
    "logical_windows",
    "plan_workspace_source_files",
    "run_incremental_induction",
]
