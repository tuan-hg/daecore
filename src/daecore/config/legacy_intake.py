"""Strict one-time intake of repository ignore policy and overlap evidence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from daecore.config.schema import ConfigError


@dataclass(frozen=True)
class LegacyIgnoreInput:
    payload: bytes | None
    patterns: tuple[str, ...]


def load_legacy_ignore(path: Path) -> LegacyIgnoreInput:
    """Read one legacy ``.daecoreignore`` without widening on failure."""
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return LegacyIgnoreInput(None, ())
    except OSError as exc:
        raise ConfigError(f'{path}: legacy ignore input is unreadable ({exc})') from exc
    if not path.is_file():
        raise ConfigError(f'{path}: legacy ignore input is not a regular file')
    try:
        text = payload.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ConfigError(
            f'{path}: legacy ignore input is not valid UTF-8 ({exc})'
        ) from exc
    from daecore.config.authority import validate_ignore_pattern

    lines = (line.strip() for line in text.splitlines())
    patterns = tuple(
        validate_ignore_pattern(line, where='legacy ignore', source=path)
        for line in lines
        if line and not line.startswith('#')
    )
    return LegacyIgnoreInput(payload, patterns)


def declared_ignore_overlaps(root: Path, sources, ignore_patterns):
    """Return the old declared file-set and files its ignore suppressed."""
    if not sources:
        return (), ()
    from daecore.admission.ignore_policy import _is_ignored, compile_pattern_layers
    from daecore.filesystem_walk import logical_relative_path
    from daecore.parsers import expand_paths

    rules = compile_pattern_layers(ignore_patterns) if ignore_patterns else []
    resolved_root = root.resolve()
    kept: list[str] = []
    overlaps: list[tuple[str, tuple[str, ...]]] = []
    for source in sources:
        try:
            files = expand_paths(
                source.path,
                source.path_glob,
                source.glob,
                source.recursive,
                resolved_root,
                exclude_globs=source.exclude_globs,
            )
        except (OSError, ValueError) as exc:
            raise ConfigError(
                f'{root}: legacy source {source.name!r} does not resolve ({exc})'
            ) from exc
        rels = sorted(
            logical_relative_path(path, resolved_root)
            for path in files
        )
        matched = tuple(rel for rel in rels if rules and _is_ignored(rel, rules))
        suppressed = set(matched)
        kept.extend(rel for rel in rels if rel not in suppressed)
        if matched:
            overlaps.append((source.name, matched))
    return tuple(sorted(kept)), tuple(overlaps)


def refuse_declared_ignore_widening(root: Path, sources, ignore_patterns) -> None:
    """Refuse an intake whose new semantics would silently add files."""
    _kept, overlaps = declared_ignore_overlaps(root, sources, ignore_patterns)
    if not overlaps:
        return
    shown = '; '.join(
        f'{name}: {", ".join(paths[:3])}'
        for name, paths in overlaps
    )
    raise ConfigError(
        'repository ignore patterns overlap declared sources: '
        f'{shown}; declared sources win after intake. Move these paths to '
        'source exclude_globs or remove the ignore rule, then re-run. '
        'Generic --yes cannot approve a corpus widening'
    )


__all__ = [
    'LegacyIgnoreInput',
    'declared_ignore_overlaps',
    'load_legacy_ignore',
    'refuse_declared_ignore_widening',
]
