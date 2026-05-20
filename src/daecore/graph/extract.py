"""Graph 1-hop expansion via configurable cross-reference patterns.

Builds an adjacency table mapping `chunk_id → destination source_path` for
every explicit reference pattern declared in `daecore.toml`'s `[graph]` block.
At query time, the searcher can opt in to expanding the candidate pool
with 1-hop neighbors before reranking.

Patterns are user-provided regex; this module is corpus-agnostic. Match
groups are not interpreted — the captured token is looked up in a registry
built from the corpus's own filenames + filename stems.

Two reference shapes:

  type = "code"    matches against filename stems / IDs (e.g. "IDR-007")
  type = "path"    matches against repo-relative file paths (e.g. "decisions/foo.md")
  type = "slug"    (deferred — fuzzy slug matching, not currently implemented)

The registry is built once per index from all source files; lookup is
case-insensitive.
"""
from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Registry construction (index time)
# ---------------------------------------------------------------------------


def _path_rel(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def _add_registry_entry(registry: dict[str, str], key: str, path_rel: str) -> None:
    if not key:
        return
    # Don't clobber a more-specific entry; first-write-wins per sorted iter.
    registry.setdefault(key.lower(), path_rel)


def build_reference_registry(
    repo_root: Path,
    indexed_files: list[Path],
) -> dict[str, str]:
    """Build {ref_key: source_path_relative_to_repo} from the corpus.

    Each file contributes multiple keys:
      - filename (e.g. "idr-007-foo.md")
      - filename stem (e.g. "idr-007-foo")
      - date-stripped slug if filename starts with `YYYY-MM-DD-` (stripped form)

    Lookup is case-insensitive. The registry is corpus-driven — daecore has
    no hardcoded knowledge of any specific naming convention.
    """
    registry: dict[str, str] = {}
    date_prefix_re = re.compile(r'^\d{4}-\d{2}-\d{2}-')

    for path in sorted(indexed_files):
        try:
            rel = _path_rel(path, repo_root)
        except ValueError:
            continue
        stem = path.stem
        _add_registry_entry(registry, f'{stem}.md', rel)
        _add_registry_entry(registry, stem, rel)

        slug_no_date = date_prefix_re.sub('', stem)
        if slug_no_date != stem:
            _add_registry_entry(registry, slug_no_date, rel)
            _add_registry_entry(registry, f'{slug_no_date}.md', rel)

    return registry


# ---------------------------------------------------------------------------
# Reference extraction (per chunk)
# ---------------------------------------------------------------------------


def compile_patterns(graph_config) -> list[tuple[str, re.Pattern]]:
    """Compile user-supplied regex patterns; skip any that fail to compile."""
    out: list[tuple[str, re.Pattern]] = []
    for p in graph_config.patterns:
        try:
            out.append((p.type, re.compile(p.regex, re.IGNORECASE)))
        except re.error:
            # Skip bad regex; user sees a startup warning elsewhere.
            continue
    return out


def extract_references(
    chunk_content: str,
    registry: dict[str, str],
    compiled_patterns: list[tuple[str, re.Pattern]],
) -> list[tuple[str, str, float]]:
    """Return list of (dst_source_path, ref_type, confidence).

    Deduplicated by (dst_source_path, ref_type).
    """
    out: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()

    if not chunk_content:
        return out

    for ref_type, pattern in compiled_patterns:
        for m in pattern.finditer(chunk_content):
            # Try the full match first; if any capture groups exist, stitch
            # them back together as a candidate key (handles regexes like
            # r"\b(IDR|ADR)-(\d{3,4})\b").
            candidates = [m.group(0).lower()]
            if m.groups():
                candidates.append('-'.join(g for g in m.groups() if g).lower())
                # Zero-padded numeric variant (idr-7 → idr-007).
                groups = m.groups()
                if len(groups) == 2 and groups[1] and groups[1].isdigit():
                    candidates.append(f'{groups[0].lower()}-{int(groups[1]):03d}')

            for _ref_type_path_form in (False, True):
                for c in candidates:
                    if ref_type == 'path':
                        # Path-style match: try as-is, then with the directory
                        # prefix stripped (e.g. "decisions/foo.md" → "foo.md").
                        if c in registry:
                            path = registry[c]
                            break
                        if '/' in c:
                            tail = c.rsplit('/', 1)[-1]
                            if tail in registry:
                                path = registry[tail]
                                break
                    else:
                        if c in registry:
                            path = registry[c]
                            break
                else:
                    continue
                key = (path, ref_type)
                if key not in seen:
                    out.append((path, ref_type, 1.0))
                    seen.add(key)
                break

    return out
