"""Source naming + collision resolution for `daecore init --auto`.

Source names map directly to MCP tool names (`recall_<name>`), so they
have a tight regex (`^[a-z][a-z0-9_]{0,31}$`) and must be unique within
a `daecore.toml`. This module derives names deterministically and
surfaces collisions for explicit user resolution — no silent prefix
magic.

Naming derivation (per LAUNCH_PLAN_V2.md §6.1):
  single_file source     →  filename without extension, snake_cased
                            (`docs/agents/logs/lessons.md` → `lessons`)
  directory_glob source  →  directory basename, snake_cased
                            (`docs/decisions/*.md` → `decisions`)
  catch_all source       →  fixed: `docs_general` if under docs/,
                            `top_level_md` if at repo root,
                            else `<basename>_general`

Collision policy (per spec):
  - Fail loudly; do NOT silently prefix.
  - Interactive: prompt user with 4 options
      1. Keep one as-is; rename the other(s) with parent-dir prefix
      2. Same as 1 but inverted (rename the one that was originally first)
      3. All collide-named sources get parent-dir prefix
      4. Cancel
  - --no-prompt: option 3 (parent-dir prefix across the board) —
    deterministic, surprises nobody, never blocks CI.

Sanitization: hyphens → underscores, strip leading digits, lowercase.
The chosen sanitized name is reported back to the caller via the
`renames` dict so the CLI can show `renamed 'how-to' → 'how_to'`.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # Avoid circular import at module-load time. __init__.py imports
    # naming.py and would deadlock if naming.py imported back.
    from daecore.auto_init import GroupedSource

# Source name regex — pinned to match config._SOURCE_NAME_RE.
# Updates here MUST be mirrored there.
_NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,31}$')
_NAME_MAX_LEN: int = 32


@dataclass(frozen=True)
class NamedSource:
    """GroupedSource + the resolved name. The TOML emitter consumes this."""
    name: str
    source: GroupedSource


def assign_names(
    sources: list[GroupedSource],
    *,
    no_prompt: bool = False,
    resolver: Callable[[str, list[tuple[int, GroupedSource, str]]], int] | None = None,
) -> tuple[list[NamedSource], dict[str, str], dict[str, str]]:
    """Assign collision-safe names to grouped sources.

    Returns
    -------
    named:
        Sources paired with final names, in the same order as input.
    renames:
        `{path → 'original_unsanitized → final_name'}` for sources whose
        derived name didn't pass the source-name regex (e.g. hyphens).
        The CLI shows these so the user knows their `docs/how-to.md` is
        served as `recall_how_to`, not `recall_how-to`.
    collisions_resolved:
        `{path → final_name}` for sources whose name collided with another
        source. CLI surfaces the resolution chosen.

    Resolver protocol (only used when collisions exist AND `no_prompt=False`):
        callable(name, candidates) → int (0..3)
        where `candidates` is `[(original_index, source, derived_name), ...]`
        and the int matches the option-number policy above. Default
        resolver uses `input()` against stderr; tests inject deterministic
        ones.
    """
    # Pass 1 — derive a candidate name per source + record sanitization.
    derived: list[str] = []
    renames: dict[str, str] = {}
    for src in sources:
        original = _derive_raw_name(src)
        sanitized = _sanitize(original)
        if sanitized != original:
            renames[src.path] = f'{original} → {sanitized}'
        derived.append(sanitized)

    # Pass 2 — group by collision; resolve collisions.
    name_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(derived):
        name_to_indices[name].append(i)

    final_names = list(derived)
    collisions_resolved: dict[str, str] = {}
    for name, indices in name_to_indices.items():
        if len(indices) <= 1:
            continue
        # Collision — apply policy.
        chosen_option = _resolve_collision(
            colliding_name=name,
            indices=indices,
            sources=sources,
            no_prompt=no_prompt,
            resolver=resolver,
        )
        if chosen_option == 4:
            # Cancel — caller handles by checking for the sentinel.
            raise CollisionCancelledError(
                f'user cancelled collision resolution for {name!r}'
            )
        # Apply the chosen option's renaming.
        new_names = _apply_collision_option(
            option=chosen_option,
            colliding_name=name,
            indices=indices,
            sources=sources,
        )
        for idx, new_name in zip(indices, new_names, strict=True):
            final_names[idx] = new_name
            if new_name != derived[idx]:
                collisions_resolved[sources[idx].path] = new_name

    # Pass 3 — final uniqueness sanity check. Any residual collision is
    # a bug; raise so the generated daecore.toml is not broken.
    if len(set(final_names)) != len(final_names):
        seen: dict[str, int] = {}
        for i, n in enumerate(final_names):
            if n in seen:
                raise ValueError(
                    f'unresolved name collision: {n!r} produced for both '
                    f'{sources[seen[n]].path!r} and {sources[i].path!r}'
                )
            seen[n] = i

    named = [NamedSource(name=n, source=s) for n, s in zip(final_names, sources, strict=True)]
    return named, renames, collisions_resolved


class CollisionCancelledError(RuntimeError):
    """User cancelled the collision-resolution prompt."""


def _derive_raw_name(src: GroupedSource) -> str:
    """Compute a name for `src` per the kind-specific rules."""
    path = Path(src.path)
    if src.kind == 'single_file':
        # `docs/agents/logs/lessons.md` → `lessons`
        return path.stem
    if src.kind == 'directory_glob':
        # `docs/decisions` → `decisions`
        # `docs/agents/audits` → `audits` (parent directory basename)
        return path.name if path.name else path.parent.name
    if src.kind == 'catch_all':
        if src.path == '.':
            return 'top_level_md'
        if path.parts and path.parts[0] == 'docs' and len(path.parts) == 1:
            return 'docs_general'
        # Multi-level catch-all (rare) — synthesize from basename.
        base = path.name or 'catch_all'
        return f'{base}_general'
    return path.name or 'unnamed'


def _sanitize(raw: str) -> str:
    """Coerce `raw` into the source-name regex.

    - hyphens / dots → underscores
    - whitespace / weird chars → underscores
    - lowercase
    - strip leading non-letters
    - truncate to 32 chars
    - empty after sanitize → `unnamed`
    """
    s = raw.lower()
    s = re.sub(r'[^a-z0-9_]+', '_', s)
    s = re.sub(r'^[^a-z]+', '', s)  # must start with [a-z]
    s = re.sub(r'_+', '_', s).strip('_')
    if not s:
        s = 'unnamed'
    if len(s) > _NAME_MAX_LEN:
        s = s[:_NAME_MAX_LEN].rstrip('_')
    if not _NAME_RE.match(s):
        # Defensive: if sanitization somehow still fails the regex (e.g.
        # all-digit input got fully stripped), fall back to `unnamed`.
        s = 'unnamed'
    return s


def _resolve_collision(
    *,
    colliding_name: str,
    indices: list[int],
    sources: list[GroupedSource],
    no_prompt: bool,
    resolver: Callable | None,
) -> int:
    """Decide which option (1-4) to apply for one collision."""
    if no_prompt:
        # Spec: --no-prompt defaults to option 3 (parent-dir prefix everywhere).
        return 3
    if resolver is not None:
        candidates = [(i, sources[i], colliding_name) for i in indices]
        return resolver(colliding_name, candidates)
    # Default interactive resolver — uses input() on stderr, matches the
    # rest of the CLI's prompt style.
    return _default_interactive_resolver(colliding_name, indices, sources)


def _default_interactive_resolver(
    name: str,
    indices: list[int],
    sources: list[GroupedSource],
) -> int:
    import sys
    print(
        '\ndaecore init --auto: name collision detected.\n',
        file=sys.stderr,
    )
    for i in indices:
        src = sources[i]
        print(
            f'  {name}  ←  {src.path}/  '
            f'({len(src.files)} files, parser={src.parser})',
            file=sys.stderr,
        )
    print('\nHow to resolve?', file=sys.stderr)
    if len(indices) == 2:
        first, second = indices
        first_prefix = _ancestor_prefix(sources[first].path, depth=1)
        second_prefix = _ancestor_prefix(sources[second].path, depth=1)
        print(
            f"  1. {sources[first].path}  → '{name}';  "
            f"{sources[second].path}  → '{second_prefix}_{name}'",
            file=sys.stderr,
        )
        print(
            f"  2. {sources[second].path}  → '{name}';  "
            f"{sources[first].path}  → '{first_prefix}_{name}'",
            file=sys.stderr,
        )
    print(
        "  3. All get parent-dir prefix (deterministic; default for --no-prompt)",
        file=sys.stderr,
    )
    print('  4. Cancel — let me edit daecore.toml manually', file=sys.stderr)
    try:
        raw = input('Choose [3]: ').strip() or '3'
    except EOFError:
        # Non-tty stdin (CI, tests, redirected). Fall back to the
        # deterministic option 3 — same as --no-prompt would have done.
        print(
            "  (no stdin available; defaulting to option 3 — parent-dir prefix)",
            file=sys.stderr,
        )
        return 3
    if raw not in {'1', '2', '3', '4'}:
        return 3
    return int(raw)


def _apply_collision_option(
    *,
    option: int,
    colliding_name: str,
    indices: list[int],
    sources: list[GroupedSource],
) -> list[str]:
    """Compute new names for the colliding indices given the chosen option."""
    if option == 1 and len(indices) == 2:
        # Keep the first as-is, prefix the second with a unique ancestor.
        first, second = indices
        return [
            colliding_name,
            f'{_ancestor_prefix(sources[second].path, depth=1)}_{colliding_name}',
        ]
    if option == 2 and len(indices) == 2:
        # Inverted — keep the second as-is.
        first, second = indices
        return [
            f'{_ancestor_prefix(sources[first].path, depth=1)}_{colliding_name}',
            colliding_name,
        ]
    # Option 3: progressive disambiguation. Start with parent-dir prefix.
    # If two collide-paths share the same parent-dir name, walk up one
    # level at a time joining ancestor names with `_` until every entry
    # is unique. Defensively capped at depth 6 to match WALK_DEPTH_CAP.
    paths = [sources[i].path for i in indices]
    return _disambiguate_with_ancestors(paths, colliding_name)


def _disambiguate_with_ancestors(paths: list[str], name: str) -> list[str]:
    """Find the shallowest ancestor depth that makes all `paths` unique.

    For each path, the candidate is `<ancestor_path>_<name>`. Returns
    sanitized + truncated names. If even depth=6 doesn't disambiguate
    (paths share a common 6-deep prefix), append a numeric suffix as
    a last-resort guarantee.
    """
    for depth in range(1, 7):
        candidates = [
            _sanitize(f'{_ancestor_prefix(p, depth=depth)}_{name}')
            for p in paths
        ]
        if len(set(candidates)) == len(candidates):
            return candidates
    # Fallback — paths are pathological; append index suffix.
    base = _ancestor_prefix(paths[0], depth=1)
    return [_sanitize(f'{base}_{name}_{i}') for i, _ in enumerate(paths)]


def _ancestor_prefix(path_str: str, *, depth: int) -> str:
    """Join the last `depth` ancestor directory names with `_`.

    `.agent/skills/audit-docs/examples/good`, depth=1 → `examples`
    `.agent/skills/audit-docs/examples/good`, depth=2 → `audit_docs_examples`
    `.agent/skills/audit-docs/examples/good`, depth=3 → `skills_audit_docs_examples`

    Returns `root` when the path has no parents (single-component path).
    """
    p = Path(path_str)
    parents = list(p.parents)[:-1]  # drop the final '.'/'/'
    parents.reverse()
    # `parents` is now [closest_existing_root, ..., immediate_parent].
    if not parents:
        return 'root'
    immediate_parent = p.parent
    if immediate_parent == Path('.') or not immediate_parent.parts:
        return 'root'
    take = min(depth, len(immediate_parent.parts))
    selected = immediate_parent.parts[-take:]
    return '_'.join(_sanitize(part) for part in selected)
