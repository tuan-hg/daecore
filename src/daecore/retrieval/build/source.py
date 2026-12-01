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
from daecore.retrieval.corpus_date import GitState, parse_frontmatter, resolve_corpus_date
from daecore.stage_timings import stage
from daecore.text_decoding import decode_text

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
    GitState and cache across its row windows. Without one, the state made here
    reads the working-tree state of these chunks' files alone.
    """
    from daecore.parsers import captured_source_path

    dates = {} if date_cache is None else date_cache
    paths = {Path(config.repo_root) / str(chunk['source_path']) for chunk in chunks if chunk.get('source_path')}
    with closing(GitState(paths=paths)) if git_state is None else nullcontext(git_state) as state:
        for group in group_logical_sections(chunks):
            digest = input_digest(section_input(group))
            source_path = group[0].get('source_path')
            key = (str(config.repo_root), source_path)
            if key not in dates:
                frontmatter, head = doc_frontmatter(config, source_path, {})
                dates[key] = resolve_corpus_date(
                    source_path, head, frontmatter, repo_root=config.repo_root, git_state=state,
                    captured=captured_source_path(source_path_to_abs(config, source_path)) if source_path else None,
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
        # The copy this parse pass captured, when there is one: the head comes from the bytes the parser read.
        captured = captured_source_path(source)
        if captured is not None:
            source = captured
        with open_checked_regular(source, root=config.repo_root if captured is None else None) as fd:
            # Eight bytes per character cover the former text prefix in every
            # marked encoding, four to a UTF-32 character and twice that where
            # CRLF line ends are joined, without rejecting large regular
            # documents or following an alias. The shared decoder reads it as
            # readers do.
            size = os.fstat(fd).st_size
            data = os.read(fd, min(size, 8 * 4096))
            head = decode_text(data, final=len(data) >= size).text
            head = head.replace('\r\n', '\n').replace('\r', '\n')[:4096]
        fm = parse_frontmatter(head)
    except OSError:
        fm, head = {}, ''
    cache[source_path] = (fm, head)
    return fm, head


__all__ = [
    "group_logical_sections",
    "logical_section_key",
    "normalize_source_path",
    "parse_source_path",
    "source_path_to_abs",
    "prepare_corpus_chunks",
    "doc_frontmatter",
]
