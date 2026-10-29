"""Per-shape extractor interface for the sole auto parser.

Format owners share chunk emission and source-input lifetime; these functions
are dispatch targets, not separately selectable parser registrations.
"""
from pathlib import Path
from typing import Any

from ._csv import parse_csv_records_outcome
from ._dated import parse_dated_entries, parse_dated_incidents
from ._json import parse_json_document_outcome, parse_jsonl_records_outcome
from ._plain import parse_plaintext_blocks
from ._sections import parse_sections, parse_titled_sections
from ._source import ChunkDict, ExtractionOutcome

__all__ = [
    'extract',
    'parse_sections',
    'parse_titled_sections',
    'parse_dated_entries',
    'parse_dated_incidents',
    'parse_jsonl_records_outcome',
    'parse_json_document_outcome',
    'parse_csv_records_outcome',
    'parse_plaintext_blocks',
]


def _list_extraction(chunks: list[ChunkDict]) -> ExtractionOutcome:
    if chunks:
        return ExtractionOutcome(chunks, 'parsed', 'chunks_emitted')
    return ExtractionOutcome([], 'empty', 'no_indexable_content')


def extract(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
    shape: str,
) -> ExtractionOutcome:
    """Dispatch one supported shape while retaining extractor diagnostics."""
    if shape == 'dated_entries':
        return _list_extraction(
            parse_dated_entries(filepath, source_name, options, repo_root)
        )
    if shape == 'dated_incidents':
        return _list_extraction(
            parse_dated_incidents(filepath, source_name, options, repo_root)
        )
    if shape == 'titled_sections':
        return _list_extraction(
            parse_titled_sections(filepath, source_name, options, repo_root)
        )
    if shape == 'sections':
        return _list_extraction(
            parse_sections(filepath, source_name, options, repo_root)
        )
    if shape == 'jsonl_records':
        return parse_jsonl_records_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'csv_records':
        return parse_csv_records_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'json_document':
        return parse_json_document_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'plaintext_blocks':
        return _list_extraction(
            parse_plaintext_blocks(filepath, source_name, options, repo_root)
        )
    # ABSTAIN routes to the existing safe Markdown superset.
    return _list_extraction(
        parse_sections(filepath, source_name, options, repo_root)
    )
