"""Source-table parsing shared by authority documents and normalized inputs.

The parser reads only the fields it knows; reporting an unknown key in an
operator's file belongs to the authority parser.
"""
from __future__ import annotations

import json
import re

from daecore.config.schema import ConfigError, SourceConfig, pattern_problem

_SOURCE_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
# The keys an operator may write in a source table. Admission provenance
# (``origin``, ``origin_subtype``) is resolved by the build, never authored.
SOURCE_KEYS = frozenset({'name', 'path', 'files', 'parser_options', 'sealed'})
# The options the shipped parsers read (tests/config/test_unknown_keys.py keeps
# the two in step).
PARSER_OPTION_KEYS = frozenset({
    'chunking', 'csv_rows_per_chunk', 'date_field', 'date_from_filename',
    'doc_title_from_first_h1', 'labels', 'lead_field', 'title_field',
    'title_from_filename',
})


def _parse_source(
    d: dict,
    idx: int,
    *,
    allow_internal_provenance: bool = False,
) -> SourceConfig:
    where = f"sources[{idx}]"
    if "name" not in d:
        raise ConfigError(f"{where}: missing required field 'name'")
    name = d["name"]
    # `source.name` is a durable provenance and diagnostics identifier. Reject
    # spaces, punctuation, and mixed case so serialized source labels remain
    # portable and safe in logs, metadata, and derived cache keys.
    if not isinstance(name, str) or not _SOURCE_NAME_RE.fullmatch(name):
        raise ConfigError(
            f"{where}.name must match {_SOURCE_NAME_RE.pattern}: a lowercase "
            "letter, then letters, digits or underscores, because it is used "
            f"in provenance, diagnostics, and cache keys (got {name!r})"
        )
    if "path" not in d:
        raise ConfigError(f"{where}: missing required field 'path'")
    if not isinstance(d["path"], str):
        raise ConfigError(f"{where}.path must be a string")
    if not d["path"].strip():
        raise ConfigError(f"{where}.path must not be empty")
    raw_files = d.get("files", [])
    if not isinstance(raw_files, list) or ("files" in d and not raw_files):
        raise ConfigError(
            f"{where}.files must be a nonempty list of patterns (got {raw_files!r})"
        )
    for pattern in raw_files:
        problem = pattern_problem(pattern)
        if problem:
            raise ConfigError(f"{where}.files {problem}")
    raw_parser_options = d.get('parser_options', {})
    if not isinstance(raw_parser_options, dict):
        raise ConfigError(f"{where}.parser_options must be a table")
    try:
        json.dumps(raw_parser_options, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{where}.parser_options values must be JSON-compatible and finite"
        ) from exc

    def _bool(key: str, default: bool) -> bool:
        value = d.get(key, default)
        if not isinstance(value, bool):
            raise ConfigError(f"{where}.{key} must be a boolean (got {value!r})")
        return value

    if not allow_internal_provenance and (
        "origin" in d or "origin_subtype" in d
    ):
        raise ConfigError(
            f"{where}: origin and origin_subtype are resolved admission facts, "
            "not configurable fields"
        )
    return SourceConfig(
        name=name,
        path=d["path"],
        files=tuple(raw_files),
        parser_options=dict(raw_parser_options),
        sealed=_bool("sealed", False),
        origin=str(d.get("origin") or "declared"),
        origin_subtype=d.get("origin_subtype"),
    )


def parse_sources(
    raw_sources,
    *,
    allow_internal_provenance: bool = False,
) -> tuple[SourceConfig, ...]:
    """Parse one source-table array through the canonical source validator."""
    if not isinstance(raw_sources, list):
        raise ConfigError("daecore.toml: [[sources]] must be an array of tables")
    parsed: list[SourceConfig] = []
    for index, source in enumerate(raw_sources):
        if not isinstance(source, dict):
            raise ConfigError(f"sources[{index}] must be a table")
        parsed.append(
            _parse_source(
                source,
                index,
                allow_internal_provenance=allow_internal_provenance,
            )
        )
    sources = tuple(parsed)
    seen_names: set[str] = set()
    for source in sources:
        if source.name in seen_names:
            raise ConfigError(f"sources has a duplicate name (got {source.name!r})")
        seen_names.add(source.name)
    return sources
