"""Frozen, bounded source parsing for candidate generation builds."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from daecore.config import Config
from daecore.retrieval.build.discovery import paths_for_source


def logical_windows(chunks: list[dict], *, max_groups: int):
    """Yield windows without splitting a logical multi-part section."""
    if max_groups < 1:
        raise ValueError("logical window size must be positive")

    groups = group_logical_sections(chunks)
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
    return tuple(paths_for_source(config, source))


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

    snapshot_store = getattr(config, "discovery_content_snapshot_store", None)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else None
    )
    plan = source_plan or plan_workspace_source_files(config)
    with source_text_overrides(source_overrides):
        for source, planned_paths in plan:
            for path in planned_paths:
                if on_started is not None:
                    on_started(source, path)
                chunks, outcome = parse_source_path(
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


# Reverses `parsers.builtin._build_section_chunks`'s `(part N/M)` split so the
# facet classifier can operate on a whole logical section instead of a fragment.
_PART_SUFFIX_RE = re.compile(r'\s*\(part \d+/\d+\)\s*$')
_BARE_PART_RE = re.compile(r'^part \d+/\d+$')


def logical_section_key(source_path, section_path, unique_id) -> tuple:
    """Identity shared by in-memory grouping and the durable facet work order."""
    section = (section_path or '').strip()
    if not section:
        return ('\x00solo', unique_id)
    if _BARE_PART_RE.match(section):
        return (source_path, '\x00preamble')
    return (source_path, _PART_SUFFIX_RE.sub('', section))


def group_logical_sections(chunks: list[dict]) -> list[list[dict]]:
    """Regroup `(part N/M)` chunk fragments of one section into a logical unit.

    `_build_section_chunks` splits a section body longer than MAX_SECTION_CHARS
    into `(part N/M)` fragment chunks that share one heading. The facet
    classifier should see the whole section, not each fragment, so this
    regroups the fragments; the caller classifies the concatenated group once
    and propagates the facet to every fragment.

    Each group's fragments are ordered by their `(part N/M)` number, NOT by
    input order. A full rebuild feeds chunks in parser order (already part
    order, so the sort is a no-op there), but a caller reading chunks back
    from the index gets rowid order — which diverges from part order after a
    partial-part delta re-insert (the changed part gets a new, higher rowid
    while the unchanged part keeps its old, lower one). Sorting here keeps
    reassembled section text identical regardless of how chunks were fed in.

    ONLY genuine multi-part splits reassemble. A chunk with no `section_path`
    (bullet entries, JSONL records, an unsplit preamble) is its own logical
    unit, keyed uniquely so distinct bullets are never merged — the
    `dated_entries` shape emits no section_path, so empty-base grouping would
    otherwise collapse a whole lessons.md into one unit. Returns groups in first-encounter order;
    each group is a non-empty list.
    """
    groups: dict[object, list[dict]] = {}
    order: list[object] = []
    for i, chunk in enumerate(chunks):
        key = logical_section_key(chunk.get('source_path'), chunk.get('section_path'), i)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(chunk)
    return [
        sorted(groups[k], key=lambda c: _part_order_key(c.get('section_path')))
        for k in order
    ]


def parse_source_path(source, path: Path, repo_root: Path):
    """Parse one path and consume any evidence-bearing parser outcome."""
    from daecore.parsers import get as get_parser
    from daecore.parsers import get_outcome

    outcome_parser = get_outcome(source.parser)
    if outcome_parser is None:
        parser = get_parser(source.parser)
        return list(parser(
            path,
            source.name,
            source.parser_options,
            repo_root,
        )), None

    outcome = outcome_parser(
        path,
        source.name,
        source.parser_options,
        repo_root,
    )
    if (
        outcome.disposition != 'parsed'
        or not outcome.chunks
        or outcome.malformed_records
        or outcome.skipped_records
    ):
        logging.getLogger(__name__).warning(
            'parser-outcome path=%s disposition=%s reason=%s shape=%s '
            'records=%d emitted=%d skipped=%d malformed=%d hash=%s',
            path,
            outcome.disposition,
            outcome.reason,
            outcome.verdict.shape,
            outcome.records_seen,
            outcome.records_emitted,
            outcome.skipped_records,
            outcome.malformed_records,
            outcome.input_content_hash or '-',
            # One warning per non-clean file: under an active live region the
            # term log bridge collapses these to a single count line; non-TTY
            # runs keep every line for machine logs.
            extra={
                'live_aggregate': 'non-clean parser outcomes',
                'live_aggregate_hint': 'per-file detail via `daecore sources`',
            },
        )
    return list(outcome.chunks), outcome


def _part_order_key(section_path: str | None) -> int:
    """Sort key recovering a multi-part section's original part order from its
    `(part N/M)` suffix (or a bare `part N/M`), so reassembly follows
    parser-emission order regardless of DB row order. A single-part section
    (no suffix) sorts to 0 — it is its own group anyway.
    """
    sp = section_path or ''
    # Generated partitions fit the parser's bounded object count. Authored
    # labels are untrusted and must not trigger arbitrary-size integer parsing.
    m = re.search(r'(?:^|\()part ([0-9]{1,6})/[0-9]{1,6}\)?$', sp)
    return int(m.group(1)) if m else 0


def source_path_to_abs(config: Config, source_path: str) -> Path:
    stored = Path(source_path)
    if stored.is_absolute():
        return stored
    return Path(config.repo_root) / stored


def normalize_source_path(abs_path: Path | str, repo_root: Path) -> str:
    """POSIX repo-relative path matching the form stored in `chunks.source_path`.

    The watcher receives absolute OS-native paths from watchdog; chunks
    were inserted with `parsers.relpath(filepath, repo_root)` — POSIX
    forward-slash form. Round-tripping watchdog → DB requires applying
    the same transform here. Mismatch silently produces "all chunks new"
    on every event (the DELETE finds nothing to delete and the INSERT
    succeeds against a fresh chunk_id), so this helper is load-bearing.
    """
    from daecore.parsers import relpath as _parser_relpath
    return _parser_relpath(Path(abs_path), Path(repo_root))


__all__ = [
    "count_planned_source_files",
    "iter_workspace_chunk_windows",
    "logical_windows",
    "plan_workspace_source_files",
    "group_logical_sections",
    "logical_section_key",
    "normalize_source_path",
    "parse_source_path",
    "source_path_to_abs",
]
