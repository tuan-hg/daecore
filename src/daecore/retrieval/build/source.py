"""Source paths as the index stores them, and the logical sections a label is given for."""
from __future__ import annotations

import re
from pathlib import Path

from daecore.config import Config
from daecore.file_read import lexical_path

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
    are stored in POSIX forward-slash form relative to the root. Round-tripping watchdog → DB requires applying
    the same transform here. Mismatch silently produces "all chunks new"
    on every event (the DELETE finds nothing to delete and the INSERT
    succeeds against a fresh chunk_id), so this helper is load-bearing.
    """
    try:
        return lexical_path(Path(abs_path)).relative_to(lexical_path(Path(repo_root))).as_posix()
    except (OSError, ValueError):
        # A path on another drive than the root has no relative form; it keeps its absolute one.
        return lexical_path(Path(abs_path)).as_posix()


__all__ = [
    "group_logical_sections",
    "logical_section_key",
    "normalize_source_path",
    "source_path_to_abs",
]
