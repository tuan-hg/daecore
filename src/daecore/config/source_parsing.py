"""Source-table parsing shared by authority documents and normalized inputs."""
from __future__ import annotations

import json
import re

from daecore.config.schema import ConfigError, SourceConfig

_SOURCE_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
_SOURCE_ALLOWED_KEYS = frozenset({
    'name', 'path', 'path_glob', 'glob', 'recursive', 'parser',
    'parser_options', 'exclude_globs', 'purpose', 'examples',
    'embedding_eligible', 'sealed', 'sealed_globs', 'origin',
    'origin_subtype',
})


def _parse_source(
    d: dict,
    idx: int,
    *,
    allow_internal_provenance: bool = False,
) -> SourceConfig:
    where = f"sources[{idx}]"
    unknown = sorted(set(d) - _SOURCE_ALLOWED_KEYS)
    if unknown:
        raise ConfigError(
            f"{where}: unsupported key(s) {', '.join(unknown)}"
        )
    if "name" not in d:
        raise ConfigError(f"{where}: missing required field 'name'")
    name = d["name"]
    # `source.name` is a durable provenance and diagnostics identifier. Reject
    # spaces, punctuation, and mixed case so serialized source labels remain
    # portable and safe in logs, metadata, and derived cache keys.
    if not isinstance(name, str) or not _SOURCE_NAME_RE.fullmatch(name):
        raise ConfigError(
            f"{where}.name {name!r} must match {_SOURCE_NAME_RE.pattern} "
            f"(starts with a lowercase letter, then letters/digits/underscores; "
            "used in provenance, diagnostics, and cache keys)"
        )
    has_path = "path" in d
    has_path_glob = "path_glob" in d
    if not has_path and not has_path_glob:
        raise ConfigError(f"{where}: must declare either 'path' or 'path_glob'")
    if has_path and has_path_glob:
        raise ConfigError(
            f"{where}: declare 'path' or 'path_glob', not both"
        )
    for key in ('path', 'path_glob', 'glob'):
        if d.get(key) is not None and not isinstance(d[key], str):
            raise ConfigError(f"{where}.{key} must be a string")
        if isinstance(d.get(key), str) and not d[key].strip():
            raise ConfigError(f"{where}.{key} must not be empty")
    # `parser` is internal and fixed: every source is chunked by the universal
    # `auto` parser, which detects each file's shape and dispatches to the
    # matching extractor. Reject the retired TOML field so the file cannot
    # claim to configure behavior that the runtime ignores.
    if "parser" in d:
        raise ConfigError(
            f"{where}.parser is not configurable; remove the field"
        )
    parser = "auto"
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

    raw_excludes = d.get("exclude_globs", [])
    if not isinstance(raw_excludes, list) or not all(
        isinstance(pattern, str) and pattern.strip()
        for pattern in raw_excludes
    ):
        raise ConfigError(
            f"{where}.exclude_globs must be a list of non-empty strings "
            f"(got {raw_excludes!r})"
        )
    raw_purpose = d.get("purpose", "")
    if not isinstance(raw_purpose, str):
        raise ConfigError(f"{where}.purpose must be a string (got {raw_purpose!r})")
    if "purpose" in d and not raw_purpose.strip():
        raise ConfigError(f"{where}.purpose must not be empty")
    raw_examples = d.get("examples", [])
    if not isinstance(raw_examples, list) or not all(
        isinstance(example, str) and example.strip()
        for example in raw_examples
    ):
        raise ConfigError(
            f"{where}.examples must be a list of non-empty strings "
            f"(got {raw_examples!r})"
        )
    raw_sealed_globs = d.get("sealed_globs", [])
    if not isinstance(raw_sealed_globs, list) or not all(
        isinstance(pattern, str) and pattern.strip()
        for pattern in raw_sealed_globs
    ):
        raise ConfigError(
            f"{where}.sealed_globs must be a list of non-empty strings "
            f"(got {raw_sealed_globs!r})"
        )
    if not allow_internal_provenance and (
        "origin" in d or "origin_subtype" in d
    ):
        raise ConfigError(
            f"{where}: origin and origin_subtype are resolved admission facts, "
            "not configurable fields"
        )
    return SourceConfig(
        name=name,
        path=d.get("path"),
        path_glob=d.get("path_glob"),
        glob=d.get("glob"),
        recursive=_bool("recursive", False),
        parser=parser,
        parser_options=dict(raw_parser_options),
        exclude_globs=tuple(raw_excludes),
        purpose=raw_purpose,
        examples=tuple(raw_examples),
        embedding_eligible=_bool("embedding_eligible", True),
        sealed=_bool("sealed", False),
        sealed_globs=tuple(raw_sealed_globs),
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
            raise ConfigError(f"duplicate source name: {source.name!r}")
        seen_names.add(source.name)
    return sources
