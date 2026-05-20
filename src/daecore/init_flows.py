"""Interactive init flows for ``daecore init``.

Currently hosts one flow:

  - :func:`run_scaffold_flow` — fresh / sparse workspace; seed starter
    ``docs/*.md`` content + emit a minimal ``daecore.toml`` matching
    the user-selected categories.

Invoked from :mod:`daecore.cli` as the seed-mode fallback when
``daecore init --auto`` finds fewer markdown files than the threshold
(``daecore.auto_init.SEED_MODE_THRESHOLD``). A direct ``daecore init``
without ``--auto`` uses the deterministic template-selection path in
``cmd_init`` itself, not this module.

The flow is interactive by default; pass ``no_prompt=True`` for
deterministic behavior (defaults assumed, no stdin reads).
"""
from __future__ import annotations

from pathlib import Path


def run_scaffold_flow(
    target_dir: Path,
    *,
    no_prompt: bool,
    force: bool,
) -> int:
    """Seed starter docs + auto-parser daecore.toml in an empty/sparse repo.

    Walks the user through a category-selection prompt (or assumes
    defaults when ``no_prompt`` is set), writes the matching starter
    ``docs/*.md`` files, and emits a minimal ``daecore.toml`` with one
    ``[[sources]]`` block per category.

    Refuses to overwrite existing files unless ``force`` is set.

    Returns ``0`` on success; ``1`` is reserved for future error paths
    (currently the scaffold flow never returns non-zero).
    """
    from daecore.templates import (
        STARTER_CATEGORIES,
        read_starter,
    )
    print(
        "\nScaffold mode: this repo has few markdown files. "
        "Daecore will seed `docs/` with starter content matching the categories you pick."
    )
    default_categories = ['lessons', 'decisions', 'how-to']
    categories = _ask_multi_select(
        "\nWhich categories of knowledge do you want Daecore to remember?",
        list(STARTER_CATEGORIES),
        no_prompt,
        default_categories,
    )
    print(f"  selected: {categories}")

    docs_dir = target_dir / 'docs'
    docs_dir.mkdir(exist_ok=True)
    for cat in categories:
        target = docs_dir / f'{cat}.md'
        if target.exists() and not force:
            print(f"  skipped docs/{cat}.md  (already exists; --force to overwrite)")
            continue
        target.write_text(read_starter(cat), encoding='utf-8')
        print(f"  wrote   docs/{cat}.md")

    toml_path = target_dir / 'daecore.toml'
    if toml_path.exists() and not force:
        print(
            "  skipped daecore.toml  (already exists; --force to overwrite)"
        )
    else:
        toml_path.write_text(
            _scaffold_daecore_toml_for_starters(categories), encoding='utf-8',
        )
        print("  wrote   daecore.toml")

    print("\nNext:")
    print("  1. Open docs/*.md and replace the placeholder entries with real content.")
    print("  2. `daecore setup`     — pre-download embedder + reranker (~150 MB).")
    print("  3. `daecore refresh`   — index the seeded content.")
    print("  4. `daecore search 'your query'` once you've added real entries.")
    print(
        "  5. Skip LoRA training for now — your corpus is below the ~100-chunk floor "
        "for meaningful fine-tuning."
    )
    print()
    # Late import keeps the MCP-wire snippet a CLI-presentation concern
    # without forcing a module-level coupling from init_flows → cli.
    from daecore.cli import _MCP_JSON_SNIPPET
    print("To wire into an MCP host, add this to .mcp.json:")
    for line in _MCP_JSON_SNIPPET.splitlines():
        print(f"  {line}")
    return 0


def _ask_multi_select(
    prompt: str,
    options: list[str],
    no_prompt: bool,
    default: list[str],
) -> list[str]:
    """Comma-separated multi-select. Returns a non-empty subset of options."""
    if no_prompt:
        return list(default)
    print(prompt)
    for i, opt in enumerate(options, start=1):
        marker = '*' if opt in default else ' '
        print(f"  {i}.{marker} {opt}")
    print("  (* = default selection)")
    raw = input(
        "Pick by number (comma-separated, e.g. 1,2,5) or name. Empty = default: "
    ).strip()
    if not raw:
        return list(default)
    chosen: list[str] = []
    for tok in (t.strip() for t in raw.split(',')):
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(options):
                chosen.append(options[idx])
        elif tok in options:
            chosen.append(tok)
    # de-dupe preserving order
    seen: set[str] = set()
    out = []
    for c in chosen:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out or list(default)


def _scaffold_daecore_toml_for_starters(categories: list[str]) -> str:
    """Generate a minimal daecore.toml for scaffold mode given chosen starter categories."""
    from daecore.templates import STARTER_SOURCE_CONFIG
    lines: list[str] = [
        "# daecore.toml — scaffold-mode init.",
        "# Each [[sources]] block points at a starter doc seeded by `daecore init --auto`.",
        "# parser = \"auto\" lets Daecore detect each file's shape; pin a parser only for advanced overrides.",
        "# Replace placeholder content in docs/ with your real notes as they accumulate.",
        "",
        "schema_version = 1",
        "",
        "[fusion]",
        'mode = "rrf"',
        "alpha = 0.6",
        "",
    ]
    for cat in categories:
        cfg = STARTER_SOURCE_CONFIG[cat]
        # Source name must match _SOURCE_NAME_RE (a-z0-9_, lowercase).
        # 'how-to' has a hyphen — sanitize.
        name = cat.replace('-', '_')
        lines.append("[[sources]]")
        lines.append(f'name = "{name}"')
        lines.append(f'path = "docs/{cat}.md"')
        lines.append(f'parser = "{cfg["parser"]}"')
        if 'parser_options' in cfg:
            lines.append("[sources.parser_options]")
            for k, v in cfg['parser_options'].items():
                if isinstance(v, list):
                    rendered = '[' + ', '.join(f'"{x}"' for x in v) + ']'
                    lines.append(f'{k} = {rendered}')
                else:
                    lines.append(f'{k} = "{v}"')
        lines.append("")
    lines.append("[graph]")
    lines.append("enabled = false")
    lines.append("")
    return '\n'.join(lines)
