"""Frozen, bounded source parsing for candidate generation builds."""
from __future__ import annotations

import logging
import os
import re
from contextlib import closing, nullcontext
from pathlib import Path

from daecore.classifier.inputs import input_digest, section_input
from daecore.config import Config
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
from daecore.file_read import open_checked_regular
from daecore.retrieval.build.discovery import paths_for_source
from daecore.retrieval.corpus_date import GitState, parse_frontmatter, resolve_corpus_date
from daecore.stage_timings import stage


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
    git_state=None,
    source_plan=None,
    on_started=None,
    on_parsed=None,
    on_projected=None,
    on_last_window=None,
    on_completed=None,
):
    """Parse the frozen source plan one file at a time.

    ``on_projected`` sees each file's canonical chunks after corpus projection,
    before any of its windows is yielded. ``on_last_window`` is called just
    before a file's last window is yielded, so its consumer can commit what the
    finished file earns with that window.
    """
    from daecore.parsers import source_text_overrides

    snapshot_store = getattr(config, "discovery_content_snapshot_store", None)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else None
    )
    plan = source_plan or plan_workspace_source_files(config)
    date_cache: dict = {}
    with (
        closing(GitState()) if git_state is None else nullcontext(git_state)
    ) as dates, source_text_overrides(
        source_overrides, extraction_session=snapshot_store.extraction_session if snapshot_store is not None else None,
    ):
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
                prepare_corpus_chunks(config, chunks, git_state=dates, date_cache=date_cache)
                if projector is not None:
                    workspace_id = str(getattr(config, "workspace_id", "") or "")
                    if not workspace_id:
                        raise ValueError("corpus projection requires a workspace id")
                    for chunk in chunks:
                        chunk["workspace_id"] = workspace_id
                    projector.project_source(chunks, source)
                if on_projected is not None:
                    on_projected(source, path, outcome, chunks)
                windows = logical_windows(chunks, max_groups=max_groups)
                window = next(windows, None)
                while window is not None:
                    following = next(windows, None)
                    if following is None and on_last_window is not None:
                        on_last_window(source, path, outcome, chunks)
                    yield window
                    window = following
                if on_completed is not None:
                    on_completed(source, path, outcome, chunks)


# Generated part labels provide ordering; the parser's identity distinguishes
# separate records even when their headings and leading fragments are identical.
_PART_SUFFIX_RE = re.compile(r'\s*\(part \d+/\d+\)\s*$')
_BARE_PART_RE = re.compile(r'^part \d+/\d+$')


def _split_group(section_path, group_id) -> str | None:
    section = (section_path or '').strip()
    if isinstance(group_id, str) and group_id and (
        _BARE_PART_RE.match(section) or _PART_SUFFIX_RE.search(section)
    ):
        return group_id
    return None


def logical_section_key(source_path, section_path, unique_id, group_id=None) -> tuple:
    """Identity shared by parsed and stored logical-section reconstruction."""
    group = _split_group(section_path, group_id)
    if group is not None:
        return (source_path, group)
    return ('\x00solo', unique_id)


def group_logical_sections(chunks: list[dict]) -> list[list[dict]]:
    """Regroup `(part N/M)` chunk fragments of one section into a logical unit.

    `_build_section_chunks` splits a section body longer than MAX_SECTION_CHARS
    into `(part N/M)` fragment chunks that share one heading. This regroups
    those fragments so every route assembles the same logical section input.

    Each group's fragments are ordered by their `(part N/M)` number, NOT by
    input order. A full rebuild feeds chunks in parser order (already part
    order, so the sort is a no-op there), but a caller reading chunks back
    from the index gets rowid order — which diverges from part order after a
    partial-part delta re-insert (the changed part gets a new, higher rowid
    while the unchanged part keeps its old, lower one). Sorting here keeps
    reassembled section text identical regardless of how chunks were fed in.

    Only parser-marked multi-part splits reassemble. Unsplit records remain
    independent even when they share a heading: structured logs can emit several
    records under one section path. Returns non-empty groups in first-encounter order.
    """
    groups: dict[object, list[dict]] = {}
    order: list[object] = []
    for i, chunk in enumerate(chunks):
        key = logical_section_key(chunk.get('source_path'), chunk.get('section_path'), i,
                                  (chunk.get('metadata') or {}).get('classification_group'))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(chunk)
    return [
        sorted(groups[k], key=lambda c: _part_order_key(c.get('section_path')))
        for k in order
    ]


def parse_source_path(source, path: Path, repo_root: Path):
    """Parse one path and consume its evidence-bearing parser outcome."""
    from daecore.parsers import get as get_parser

    with stage('structure'):
        outcome = get_parser(source.parser)(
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
        or (outcome.extraction and outcome.extraction.get('omissions'))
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


def prepare_corpus_chunks(config: Config, chunks: list[dict], *, git_state=None, date_cache=None) -> None:
    """Bind logical inputs and document dates before projection copies the units.

    All fragments of a logical section share the digest of its complete input.
    Dates are resolved once per document; callers streaming a build share the
    GitState and cache across its row windows.
    """
    dates = {} if date_cache is None else date_cache
    with closing(GitState()) if git_state is None else nullcontext(git_state) as state:
        for group in group_logical_sections(chunks):
            digest = input_digest(section_input(group))
            source_path = group[0].get('source_path')
            key = (str(config.repo_root), source_path)
            if key not in dates:
                frontmatter, head = doc_frontmatter(config, source_path, {})
                dates[key] = resolve_corpus_date(
                    source_path, head, frontmatter, repo_root=config.repo_root, git_state=state,
                )
            date, basis = dates[key]
            for chunk in group:
                chunk['classifier_input_digest'] = digest
                chunk['corpus_date'] = date
                chunk[CORPUS_DATE_BASIS_KEY] = basis


def doc_frontmatter(config: Config, source_path: str | None, cache: dict) -> tuple[dict, str]:
    """Temporal frontmatter + the raw file head for a source doc, cached per
    path. Returns `(frontmatter_dict, head_text)`. Reads only the file head
    (frontmatter and any supersession/update marker sit near the top) and never
    raises — a missing/unreadable file yields `({}, '')` so corpus-date
    resolution falls through. The head is returned (not just the
    parsed dict) so the corpus_date body-marker tier can scan it without a
    second disk read.
    """
    if not source_path:
        return {}, ''
    if source_path in cache:
        return cache[source_path]
    fm: dict = {}
    head = ''
    try:
        from daecore.parsers import captured_source_path

        source = source_path_to_abs(config, source_path)
        snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
        # The copy this parse pass captured, when there is one: the head comes from the bytes the parser read.
        captured = captured_source_path(source)
        if captured is not None:
            source = captured
        elif snapshot_store is not None:
            source = snapshot_store.snapshot_for(config.repo_root, source)
            if source is None:
                raise OSError('source is absent from the frozen input plan')
        rooted = captured is None and snapshot_store is None
        with open_checked_regular(source, root=config.repo_root if rooted else None) as fd:
            # Four bytes per UTF-8 character cover the former text prefix,
            # without rejecting large regular documents or following an alias.
            head = os.read(fd, min(os.fstat(fd).st_size, 4 * 4096)).decode('utf-8', errors='replace')
            head = head.replace('\r\n', '\n').replace('\r', '\n')[:4096]
        fm = parse_frontmatter(head)
    except OSError:
        fm, head = {}, ''
    cache[source_path] = (fm, head)
    return fm, head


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
    "prepare_corpus_chunks",
    "doc_frontmatter",
]
