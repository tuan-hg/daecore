"""daecore CLI — entry point for the `daecore` console script.

Subcommands:
  init      Scaffold daecore.toml from a built-in template.
  refresh   Re-index source files (incremental via content-hash cache).
  search    Ad-hoc query against the index (dense or hybrid).
  stats     Index health: chunk count, model, last-indexed time, source breakdown.
  setup     Pre-download embedder + reranker models.
  train     Fine-tune a LoRA against a golden set (requires [training] extras).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Windows cp1252 default stdout chokes on ≤, →, em-dash. Make stdout/err utf-8.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, OSError):
    pass


def _load_config(args):
    from daecore.config import load_config
    return load_config(getattr(args, 'config', None))


def _query_variant_pairs(model, query_text: str, query_embedding) -> list[tuple[str, object]]:
    from daecore.retrieval import query_variant_pairs

    return query_variant_pairs(model, query_text, query_embedding)


# Snippet window + sentence-boundary truncation. 500 chars gives the
# user enough context to judge relevance without dumping a wall of text
# per hit. Cutting at a sentence boundary near the limit keeps the tail
# readable instead of slicing mid-word.
_SNIPPET_WINDOW = 500
_SNIPPET_BOUNDARY_LOOKBACK = 120  # search this far back from cap for a boundary


def _truncate_at_sentence_boundary(text: str, max_chars: int = _SNIPPET_WINDOW) -> str:
    text = (text or '').strip()
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    # Prefer a paragraph break, then sentence-ending punctuation, then a space.
    cut_window = head[max(0, max_chars - _SNIPPET_BOUNDARY_LOOKBACK):]
    offset = max_chars - len(cut_window)
    for boundary in ('\n\n', '. ', '! ', '? ', '\n'):
        idx = cut_window.rfind(boundary)
        if idx >= 0:
            return (head[:offset + idx + len(boundary)]).rstrip() + ' …'
    # Fallback: last whitespace before the cap.
    idx = head.rfind(' ')
    if idx > 0:
        return head[:idx].rstrip() + ' …'
    return head + '…'


def _format_search_hit(r: dict) -> str:
    """Render one CLI search result with a date + score + section header.

    Shows both `title` and `section_path` when they're distinct so the
    user can locate the chunk inside the file. Snippet uses sentence-
    boundary truncation at 500 chars.
    """
    score = r.get('score')
    score_str = f"{score:.3f}" if isinstance(score, int | float) else "bm25  "
    date = r.get('date') or '          '  # 10-char placeholder so columns align
    source = r.get('source', '?')
    title = r.get('title') or ''
    section = r.get('section_path') or ''
    if title and section and title != section:
        label = f"{title} — {section}"
    else:
        label = title or section or '?'
    snippet = _truncate_at_sentence_boundary(r.get('text') or '')
    return (
        f"\n[{score_str}] {date} ({source}) {label}\n"
        f"  {r.get('source_path', '?')}\n"
        f"  {snippet}"
    )


def cmd_refresh(args):
    from daecore.indexer import build_index
    config = _load_config(args)
    print(f"daecore refresh: index={config.index_path}", file=sys.stderr)
    t0 = time.perf_counter()
    result = build_index(config)
    elapsed = time.perf_counter() - t0
    chunk_count = result.get('chunk_count', 0)
    print(
        f"  chunks: {chunk_count} "
        f"(cached={result.get('cached', 0)}, embedded={result.get('embedded', 0)}) "
        f"in {elapsed:.1f}s"
    )
    # Indexed zero chunks usually means a stale path or wrong glob.
    # Surfacing the per-source paths the indexer actually expanded helps
    # the user spot a typo without hunting through daecore.toml.
    if chunk_count == 0:
        print(
            "\n  (no chunks indexed — common causes:)\n"
            "    - source path doesn't exist or is empty\n"
            "    - `glob` pattern excludes every file (try `glob = \"*.md\"` for a directory walk)\n"
            "    - `recursive = false` skips nested files\n"
            "  configured sources:",
            file=sys.stderr,
        )
        for s in config.sources:
            target = s.path or s.path_glob or '?'
            print(
                f"    [[sources]] name={s.name!r} path={target!r} "
                f"glob={s.glob!r} recursive={s.recursive}",
                file=sys.stderr,
            )
    return 0


def cmd_search(args):
    import os as _os

    from daecore import storage
    from daecore.indexer import _index_is_stale, build_index, make_embedder, query_path_providers
    from daecore.searcher import SemanticSearcher

    config = _load_config(args)
    db_path = config.index_path
    if not db_path.exists():
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return 1

    # Staleness check: source mtimes or config-hash drift since the last
    # build. Without this the CLI happily searches an out-of-date or
    # cross-config index. The MCP server has the same check; keeping
    # CLI in parity prevents the two surfaces from diverging silently.
    if _index_is_stale(config):
        if _os.environ.get('DAECORE_AUTO_REFRESH_ON_STALE') == '1':
            print(
                "daecore: index is stale; auto-refreshing "
                "(DAECORE_AUTO_REFRESH_ON_STALE=1).",
                file=sys.stderr,
            )
            build_index(config)
        else:
            print(
                "WARNING: index is stale (sources changed or config "
                "drifted since last build). Search results may be "
                "out-of-date or wrong. Run `daecore refresh` to rebuild, "
                "or set DAECORE_AUTO_REFRESH_ON_STALE=1 to auto-refresh "
                "on every CLI search.",
                file=sys.stderr,
            )

    try:
        searcher = SemanticSearcher(
            str(db_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except storage.SchemaMismatchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    try:
        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )
        q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + args.query]))[0]

        if args.pipeline == 'dense':
            results = searcher.search(
                q_emb, source_filter=args.source, threshold=args.threshold,
                max_results=args.top_k,
            )
        else:
            results = searcher.hybrid_search(
                args.query, q_emb, source_filter=args.source,
                top_k=args.top_k, top_n=max(args.top_k * 4, 20),
                dense_threshold=args.threshold,
                fusion=config.fusion.mode, alpha=config.fusion.alpha,
                query_variants=_query_variant_pairs(model, args.query, q_emb),
            )

        if not results:
            # The default 0.30 threshold is the most common reason a
            # query returns nothing; suggest the relaxation up front so
            # the user doesn't have to read the help to diagnose.
            print("(no matches above threshold)")
            print(
                "  hint: try `--threshold 0.20` to relax the cut, "
                "or `--pipeline dense` to skip the BM25-fusion floor"
            )
            return 0

        for r in results:
            print(_format_search_hit(r))
        return 0
    finally:
        searcher.close()


def cmd_stats(args):
    from daecore import storage
    from daecore.strategy import describe_strategy, select_index_strategy

    config = _load_config(args)
    db_path = config.index_path
    if not db_path.exists():
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return 1

    conn = storage.open_db(str(db_path))
    try:
        n = storage.get_chunk_count(conn)
        model = storage.get_meta(conn, 'embedder_model')
        dim = storage.get_meta(conn, 'embedder_dim')
        schema_version = storage.get_meta(conn, 'schema_version')
        indexed_at = storage.get_meta(conn, 'indexed_at')

        print(f"chunks: {n}")
        print(f"embedder: {model} (dim={dim})")
        # Show the resolved (config-or-env) reranker, not just the env
        # default — otherwise a daecore.toml override won't be visible here.
        print(f"reranker: {config.reranker_model}")
        print(f"schema_version: {schema_version}")
        if indexed_at:
            ago = time.time() - float(indexed_at)
            human = (
                f"{int(ago)}s ago" if ago < 60 else
                f"{int(ago/60)}m ago" if ago < 3600 else
                f"{int(ago/3600)}h ago" if ago < 86400 else
                f"{int(ago/86400)}d ago"
            )
            print(f"indexed_at: {human}")

        rows = conn.execute(
            "SELECT source, COUNT(*) as n FROM chunks GROUP BY source ORDER BY n DESC"
        ).fetchall()
        print("\nby source:")
        for r in rows:
            print(f"  {r['source']:>16s}: {r['n']}")

        # Zero chunks but the index file exists — the user ran refresh
        # but every source resolved to an empty set. Same hint as
        # cmd_refresh, surfaced here for users who hit `stats` first.
        if n == 0:
            print(
                "\n(0 chunks indexed — your `[[sources]]` paths probably don't match anything.\n"
                " run `daecore refresh` to see the resolved paths and globs.)"
            )

        strategy = select_index_strategy(n)
        print(f"\nstrategy: {strategy}")
        print(f"  {describe_strategy(strategy)}")
        return 0
    finally:
        conn.close()


def cmd_warm(args):
    # Pre-download the resolved (config-or-env) models, not the env-time
    # defaults — otherwise users with a TOML LoRA config would download
    # bge-base unnecessarily and never download their LoRA.
    from daecore import storage
    config = _load_config(args)
    embedder = config.embedder_model
    reranker = config.reranker_model
    # `cmd_setup` runs the same allow-list check that `make_embedder` /
    # `make_reranker` enforce at runtime. Without it, a user with
    # `DAECORE_EMBED_MODEL=evil/typosquat` would download a malicious
    # model at setup time before the runtime guard had a chance to fire.
    try:
        storage._check_model_allowed(
            embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
        )
        storage._check_model_allowed(
            reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"Pre-downloading embedder: {embedder}", file=sys.stderr)
    try:
        if embedder.startswith('daecore/'):
            from daecore.lora_embedder import LoraOnnxEmbedder
            LoraOnnxEmbedder()
        else:
            from fastembed import TextEmbedding
            TextEmbedding(embedder)
    except Exception as e:
        print(f"  embedder download failed: {e}", file=sys.stderr)
        return 1
    print(f"Pre-downloading reranker: {reranker}", file=sys.stderr)
    try:
        if reranker.startswith('daecore/'):
            from daecore.lora_reranker import make_reranker
            make_reranker(model_id=reranker)
        else:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            TextCrossEncoder(reranker)
    except Exception as e:
        print(f"  reranker download failed: {e}", file=sys.stderr)
        return 1
    print("Models cached. First daecore query should now be fast.")
    return 0


_MCP_JSON_SNIPPET = '''\
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}'''


# Heuristic for sparse-workspace detection. Counting markdown
# files in candidate dirs separates "fresh repo, nothing to index yet"
# from "team has months of accumulated content."
_AI_PERSONA_THRESHOLD = 5
_AI_CANDIDATE_DIRS = ('docs', '.agent', 'ADR')
_AI_CANDIDATE_FILES = ('README.md', 'CHANGELOG.md', 'CONTRIBUTING.md')


def _count_markdown_files(repo_root: Path) -> tuple[int, list[str]]:
    """Return (count, sample-of-up-to-10-paths) for the persona heuristic."""
    paths: list[Path] = []
    for cd in _AI_CANDIDATE_DIRS:
        d = repo_root / cd
        if d.is_dir():
            paths.extend(p for p in d.rglob('*.md') if p.is_file())
    for cf in _AI_CANDIDATE_FILES:
        f = repo_root / cf
        if f.is_file():
            paths.append(f)
    sample = [str(p.relative_to(repo_root)).replace('\\', '/') for p in paths[:10]]
    return len(paths), sample


def _ask_yes_no(prompt: str, default: bool, no_prompt: bool) -> bool:
    if no_prompt:
        return default
    suffix = '[Y/n]' if default else '[y/N]'
    raw = input(f"{prompt} {suffix} ").strip().lower()
    if not raw:
        return default
    return raw in ('y', 'yes')


def _ask_multi_select(prompt: str, options: list[str], no_prompt: bool, default: list[str]) -> list[str]:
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


def _run_scaffold_flow(target_dir: Path, args) -> int:
    """Empty/sparse workspace — seed starter docs + auto-parser daecore.toml."""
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
        args.no_prompt,
        default_categories,
    )
    print(f"  selected: {categories}")

    docs_dir = target_dir / 'docs'
    docs_dir.mkdir(exist_ok=True)
    for cat in categories:
        target = docs_dir / f'{cat}.md'
        if target.exists() and not args.force:
            print(f"  skipped docs/{cat}.md  (already exists; --force to overwrite)")
            continue
        target.write_text(read_starter(cat), encoding='utf-8')
        print(f"  wrote   docs/{cat}.md")

    toml_path = target_dir / 'daecore.toml'
    if toml_path.exists() and not args.force:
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
    print("To wire into an MCP host, add this to .mcp.json:")
    for line in _MCP_JSON_SNIPPET.splitlines():
        print(f"  {line}")
    return 0


def _run_adopt_flow(target_dir: Path, args, count: int, sample: list[str]) -> int:
    """Existing workspace — pick a broad source layout; parser=auto handles file shape."""
    from daecore.templates import (
        TEMPLATE_NAMES,
        read_golden_set_example,
        read_template,
    )
    print(
        f"\nAdopt mode: detected {count} markdown files (sample: "
        f"{', '.join(sample[:5]) or '(none)'}). Daecore will index the existing docs."
    )

    # Single critical question for adopt: which source layout best matches?
    print("\nWhich source layout best matches your repo?")
    for i, name in enumerate(TEMPLATE_NAMES, start=1):
        print(f"  {i}. {name}")
    if args.no_prompt:
        chosen = TEMPLATE_NAMES[0]  # default
    else:
        raw = input("Choose (number or name) [1]: ").strip() or '1'
        if raw.isdigit() and 1 <= int(raw) <= len(TEMPLATE_NAMES):
            chosen = TEMPLATE_NAMES[int(raw) - 1]
        elif raw in TEMPLATE_NAMES:
            chosen = raw
        else:
            print(f"ERROR: unknown template {raw!r}", file=sys.stderr)
            return 1
    print(f"  selected: {chosen}")

    toml_path = target_dir / 'daecore.toml'
    if toml_path.exists() and not args.force:
        print(f"\nERROR: {toml_path} exists. Re-run with --force to overwrite.", file=sys.stderr)
        return 1
    toml_path.write_text(read_template(chosen), encoding='utf-8')
    print(f"  wrote   daecore.toml  (template: {chosen})")

    if not args.no_golden:
        eval_dir = target_dir / 'eval'
        eval_dir.mkdir(exist_ok=True)
        golden_path = eval_dir / 'golden_set.example.jsonl'
        if golden_path.exists() and not args.force:
            print("  skipped eval/golden_set.example.jsonl  (already exists)")
        else:
            golden_path.write_text(read_golden_set_example(chosen), encoding='utf-8')
            print("  wrote   eval/golden_set.example.jsonl")

    print("\nNext:")
    print("  1. Open daecore.toml and adjust source paths to match your repo if needed.")
    print("  2. `daecore setup`     — pre-download the default embedder + reranker.")
    print("  3. `daecore refresh`   — build the index. Watch for `chunks: 0` warnings.")
    print("  4. `daecore search 'your query'`  — sanity-check retrieval.")
    print(
        "  5. Once you have ~100+ chunks indexed: copy the example golden set to "
        "`eval/golden_set.jsonl`, fill in real questions, then run `daecore train` "
        "(~8 min on a consumer GPU)."
    )
    print()
    print("To wire into an MCP host, add this to .mcp.json:")
    for line in _MCP_JSON_SNIPPET.splitlines():
        print(f"  {line}")
    return 0


def _run_auto_flow(target_dir: Path, args) -> int:
    """`daecore init --auto`: real content-aware auto-detect.

    Pipeline lives in `daecore.auto_init.run_auto_init`. This helper handles
    the IO concerns: report rendering, file-existence checks, --preview
    dry-run, and the seed-mode fallback for sparse repos.
    """
    from daecore.auto_init import run_auto_init
    from daecore.auto_init.naming import CollisionCancelledError

    preview = bool(getattr(args, 'preview', False))
    no_prompt = bool(getattr(args, 'no_prompt', False))
    force = bool(getattr(args, 'force', False))

    try:
        result = run_auto_init(
            target_dir,
            preview=preview,
            no_prompt=no_prompt,
            force=force,
        )
    except CollisionCancelledError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        print(
            "Edit the names manually or re-run with --no-prompt for "
            "deterministic resolution.",
            file=sys.stderr,
        )
        return 1

    # Sparse repo — fall through to the scaffold flow rather than emit a
    # near-empty daecore.toml.
    if result.seed_mode_triggered:
        print(
            f"daecore init --auto (target: {target_dir})\n"
            f"  detected {len(result.candidates)} markdown file(s) — too sparse for auto-detect.\n"
            f"  falling through to seed mode.",
            file=sys.stderr,
        )
        return _run_scaffold_flow(target_dir, args)

    # Always print the discovery report — the spec is "no silent magic."
    print(result.report_text)

    if preview:
        print()
        print('=== preview: would write daecore.toml ===')
        print(result.toml_text)
        print('=== end preview (no files written) ===')
        return 0

    toml_target = target_dir / 'daecore.toml'
    if toml_target.exists() and not force:
        print(
            f"\nERROR: {toml_target} already exists. "
            f"Re-run with --force to overwrite, or `--preview` to dry-run.",
            file=sys.stderr,
        )
        return 1
    try:
        toml_target.write_text(result.toml_text, encoding='utf-8')
    except OSError as e:
        print(f"\nERROR: failed to write {toml_target}: {e}", file=sys.stderr)
        return 1
    print(f"\n  wrote {toml_target.relative_to(target_dir)}")

    print()
    print("To wire into an MCP host, add this to .mcp.json:")
    for line in _MCP_JSON_SNIPPET.splitlines():
        print(f"  {line}")
    return 0


def cmd_setup(args):
    """Delegate to `daecore.setup.cli` so the host-wiring CLI lives in its own module.

    Slices `sys.argv` rather than relying on argparse REMAINDER because
    REMAINDER lets unknown flags leak back to the parent parser.
    """
    from daecore.setup.cli import main as setup_main
    try:
        idx = sys.argv.index('setup')
    except ValueError:
        argv = []
    else:
        argv = list(sys.argv[idx + 1:])
        if argv and argv[0] == '--':
            argv = argv[1:]
    return setup_main(argv)


def cmd_install(args):
    """Delegate to `daecore.install` — one-shot bootstrap of the whole flow."""
    from daecore.install import main as install_main
    try:
        idx = sys.argv.index('install')
    except ValueError:
        argv = []
    else:
        argv = list(sys.argv[idx + 1:])
        if argv and argv[0] == '--':
            argv = argv[1:]
    return install_main(argv)


def cmd_uninstall(args):
    """Remove Daecore-owned setup artifacts; preserve memory store by default.

    See `daecore.uninstall` for the full contract (D9, D11 — 2026-05-14).
    Memory store stays untouched unless `--purge-memory` is passed.
    Consumer chain dispatchers and `daecore.toml` are never touched.
    """
    from daecore.uninstall import (
        apply_uninstall,
        build_uninstall_plan,
        purge_memory_dir,
    )

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'all')
    dry_run = bool(getattr(args, 'dry_run', False))
    purge_memory = bool(getattr(args, 'purge_memory', False))
    skip_confirm = bool(getattr(args, 'yes', False))

    items = build_uninstall_plan(project_root, scope=scope)

    # Confirmation gate — required for any non-dry-run with --purge-memory
    # OR when stdin is a TTY without --yes. Uninstall of the install
    # surface alone is generally low-risk because it's reversible by
    # re-running `daecore install`; purge-memory is irreversible.
    if not dry_run and not skip_confirm:
        prompt = (
            'daecore uninstall will remove the Daecore-owned setup surface '
            f'(scope={scope}). '
        )
        if purge_memory:
            prompt += (
                'AND `--purge-memory` will delete `~/.daecore/` (memory store, '
                'queries log, adoption ledger, eval candidates). This is '
                'irreversible. '
            )
        else:
            prompt += '(Memory store at `~/.daecore/` will be preserved.) '
        prompt += 'Proceed? [y/N] '
        try:
            answer = input(prompt)
        except EOFError:
            answer = ''
        if answer.strip().lower() not in ('y', 'yes'):
            print('Aborted.')
            return 1

    reports = apply_uninstall(items, dry_run=dry_run)
    if purge_memory:
        status, detail = purge_memory_dir(dry_run=dry_run)
        # Tack on as a synthetic report so the summary covers it.
        from daecore.uninstall import UninstallItem as _UI, UninstallReport as _UR
        synthetic = _UI(
            target_path=Path.home() / '.daecore',
            kind='purge-memory-dir',
            rationale='Daecore runtime data directory',
        )
        reports.append(_UR(item=synthetic, status=status, detail=detail))

    # Render report.
    label = 'daecore uninstall (dry-run)' if dry_run else 'daecore uninstall'
    print(label)
    counts = {'removed': 0, 'noop': 0, 'skip': 0, 'error': 0}
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        relpath = r.item.target_path
        print(f'  [{r.status:7s}] {relpath}  — {r.detail or r.item.rationale}')
    print()
    summary = (
        f'summary: removed={counts["removed"]} noop={counts["noop"]} '
        f'skip={counts["skip"]} error={counts["error"]}'
    )
    print(summary)
    if not dry_run and counts['error'] == 0:
        if purge_memory:
            print('Daecore uninstalled. Run `daecore install` to re-bootstrap.')
        else:
            print(
                'Daecore uninstalled (memory store preserved). '
                'Run `daecore install` to re-bootstrap with prior memory state.'
            )
    return 1 if counts['error'] else 0


def _render_lifecycle_results(label: str, results) -> int:
    """Pretty-print SentinelResult rows; return exit code."""
    if not results:
        print(f'{label}: no scope applied (project scope skipped because no project root was supplied)')
        return 0
    print(label)
    errors = 0
    for r in results:
        print(f'  [{r.status:18s}] {r.scope:8s} {r.target_path}  — {r.detail}')
        if r.status == 'error':
            errors += 1
    return 1 if errors else 0


def cmd_disable(args):
    """Toggle Daecore hook + MCP activity OFF without removing files.

    D8=A — durable sentinel file at `~/.daecore/disabled` (user scope) or
    `<project>/.daecore/disabled` (project scope). Memory store untouched.
    Reverse with `daecore enable`.
    """
    from daecore.lifecycle import disable as lifecycle_disable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))
    reason = getattr(args, 'reason', None)

    results = lifecycle_disable(
        scope=scope,
        project_root=project_root,
        reason=reason,
        dry_run=dry_run,
    )
    label = 'daecore disable (dry-run)' if dry_run else 'daecore disable'
    return _render_lifecycle_results(label, results)


def cmd_enable(args):
    """Re-enable Daecore hooks + MCP server by removing the disable sentinel.

    Inverse of `daecore disable`. Idempotent on already-enabled scopes.
    """
    from daecore.lifecycle import enable as lifecycle_enable

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'user')
    dry_run = bool(getattr(args, 'dry_run', False))

    results = lifecycle_enable(
        scope=scope,
        project_root=project_root,
        dry_run=dry_run,
    )
    label = 'daecore enable (dry-run)' if dry_run else 'daecore enable'
    return _render_lifecycle_results(label, results)


def cmd_version(args):
    """Print the daecore version + last N hot-swap upgrades.

    Reads upgrade events from ``~/.daecore/daemon_events.jsonl`` so the
    operator can see which side-by-side venvs landed and when, without
    chasing pipx logs.  Doctor stays silent on healthy upgrades; this
    surface is the explicit "what happened recently" view.
    """
    from daecore.daemon.auto_update import read_upgrade_history

    print(f'daecore {_daecore_version()}')
    limit = int(getattr(args, 'limit', 5) or 5)
    history = read_upgrade_history(limit=limit)
    if not history:
        print('  no auto-update events recorded')
        return 0
    print('  recent upgrades (newest first):')
    for record in history:
        ts = record.get('timestamp', '?')
        ver = record.get('target_version', '?')
        print(f'    {ts}  →  {ver}')
    return 0


def cmd_update(args):
    """Toggle auto-update on or off by writing ``[update].auto`` to daecore.toml.

    `--disable` writes ``auto = false``; `--enable` writes ``auto = true``.
    The env var ``DAECORE_AUTO_UPDATE`` always wins over this config value
    so an operator can temporarily disable mid-session without rewriting
    the file.
    """
    from daecore.daemon.update_config import set_auto_update

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    if getattr(args, 'enable', False):
        enabled = True
    elif getattr(args, 'disable', False):
        enabled = False
    else:
        print('ERROR: daecore update requires --enable or --disable', file=sys.stderr)
        return 2
    changed_path = set_auto_update(project_root=project_root, enabled=enabled)
    state = 'enabled' if enabled else 'disabled'
    print(f'daecore update: auto-update {state} ({changed_path})')
    return 0


def cmd_status(args):
    """Report per-scope enabled/disabled state + memory-store presence.

    Read-only.  `--live` switches to an htop-style refresh-every-1s view
    of the daemon's operational surface (version, uptime, heartbeat,
    last upgrade, scope mode) sourced from on-disk artifacts.  Plain
    `daecore status` keeps the lifecycle disabled/enabled view; `--json`
    emits the same shape machine-readably.
    """
    if getattr(args, 'live', False):
        from daecore.doctor.live_status import run_live
        refresh_sec = float(getattr(args, 'refresh', 1.0) or 1.0)
        return run_live(refresh_sec=refresh_sec)

    from daecore.lifecycle import status as lifecycle_status

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    report = lifecycle_status(project_root=project_root)

    if getattr(args, 'json', False):
        import json as _json
        payload = {
            'user': {
                'disabled': report.user_disabled,
                'sentinel_path': str(report.user_sentinel),
            },
            'project': {
                'disabled': report.project_disabled,
                'sentinel_path': str(report.project_sentinel) if report.project_sentinel else None,
                'project_root': str(project_root),
            },
            'daecore_home': str(report.daecore_home),
            'memory_store_present': report.memory_store_present,
            'notes': report.notes,
        }
        print(_json.dumps(payload, indent=2))
        return 0

    print('daecore status')
    print(f'  daecore_home:           {report.daecore_home}')
    print(f'  memory_store_present: {report.memory_store_present}')
    user_label = 'DISABLED' if report.user_disabled else 'enabled'
    print(f'  user scope:           {user_label}  ({report.user_sentinel})')
    if report.project_sentinel is not None:
        project_label = 'DISABLED' if report.project_disabled else 'enabled'
        print(f'  project scope:        {project_label}  ({report.project_sentinel})')
    for note in report.notes:
        print(f'  note: {note}')
    return 0


def cmd_init(args):
    """Scaffold `daecore.toml` + (optionally) a golden-set seed.

    With `--auto`: real auto-detect — file-walking, parser inference per
    file, source grouping, self-documenting TOML output. Falls back to
    seed mode when the repo has fewer than 5 markdown files.

    `--ai` is a deprecated alias for `--auto`; will be removed in v0.3.

    Without `--auto`: deterministic template-selection flow. Refuses to
    overwrite an existing daecore.toml unless `--force` is set.

    `--preview` runs the full auto-detect pipeline and prints the report
    + the would-be-written TOML, without touching any file. Useful for
    iterating on a generated config before committing.
    """
    from daecore.templates import (
        TEMPLATE_NAMES,
        list_templates,
        read_golden_set_example,
        read_template,
    )

    target_dir = Path(args.dir).resolve() if args.dir else Path.cwd().resolve()
    if not target_dir.is_dir():
        print(f"ERROR: {target_dir} is not a directory", file=sys.stderr)
        return 1

    # `--ai` is the deprecated name for `--auto`. Accept both, surface a
    # one-line deprecation warning when the user passes the old flag so
    # the change is visible during the deprecation cycle (one release).
    use_auto = getattr(args, 'auto', False) or getattr(args, 'ai', False)
    if getattr(args, 'ai', False) and not getattr(args, 'auto', False):
        print(
            "WARNING: `--ai` is deprecated; use `--auto` (same behavior). "
            "Will be removed in v0.3.",
            file=sys.stderr,
        )

    if use_auto:
        return _run_auto_flow(target_dir, args)

    # Resolve template name FIRST so a typo'd `--template` surfaces before
    # the existing-toml check (otherwise the user re-runs with --force,
    # only then learns the template name is wrong, then has to retry
    # again — extra friction for a mechanical mistake).
    template = args.template
    if template is None and args.no_prompt:
        template = 'default'
    if template is None:
        print("Available templates:")
        for i, name in enumerate(TEMPLATE_NAMES, start=1):
            print(f"  {i}. {name}")
        choice = input("Choose template (number or name) [1]: ").strip() or '1'
        if choice.isdigit():
            idx = int(choice) - 1
            if not (0 <= idx < len(TEMPLATE_NAMES)):
                print(f"ERROR: choice {choice} out of range", file=sys.stderr)
                return 1
            template = TEMPLATE_NAMES[idx]
        else:
            template = choice
    if template not in TEMPLATE_NAMES:
        print(
            f"ERROR: unknown template {template!r}. Available: {list_templates()}",
            file=sys.stderr,
        )
        return 1

    toml_target = target_dir / 'daecore.toml'
    if toml_target.exists() and not args.force:
        print(
            f"ERROR: {toml_target} already exists. "
            f"Re-run with --force to overwrite, or edit the file directly.",
            file=sys.stderr,
        )
        return 1

    # Write daecore.toml.
    try:
        toml_target.write_text(read_template(template), encoding='utf-8')
    except OSError as e:
        print(f"ERROR: failed to write {toml_target}: {e}", file=sys.stderr)
        return 1
    print(f"  wrote {toml_target.relative_to(target_dir)}  (template: {template})")

    # Write the matching golden-set example unless skipped.
    if not args.no_golden:
        eval_dir = target_dir / 'eval'
        eval_dir.mkdir(exist_ok=True)
        golden_target = eval_dir / 'golden_set.example.jsonl'
        if golden_target.exists() and not args.force:
            print(
                f"  skipped {golden_target.relative_to(target_dir)} "
                f"(already exists; use --force to overwrite)"
            )
        else:
            try:
                golden_target.write_text(
                    read_golden_set_example(template), encoding='utf-8',
                )
            except OSError as e:
                print(
                    f"  WARN: failed to write {golden_target}: {e}",
                    file=sys.stderr,
                )
            else:
                print(f"  wrote {golden_target.relative_to(target_dir)}")

    # Wire-up snippet for Claude Code / any MCP host.
    print()
    print("Next steps:")
    print(f"  1. Adjust {toml_target.name} so source paths match your repo.")
    print("  2. `daecore setup`     — pre-download the default embedder + reranker.")
    print("  3. `daecore refresh`   — build the index.")
    print("  4. `daecore search 'your query'` to sanity-check retrieval.")
    print()
    print("To wire into an MCP host, add this to .mcp.json:")
    for line in _MCP_JSON_SNIPPET.splitlines():
        print(f"  {line}")
    return 0


def _resolve_idle_timeout(argparse_default: int) -> int:
    """Resolve idle-timeout with env > daecore.toml [daemon] > argparse default.

    Precedence (highest to lowest):
      1. DAECORE_IDLE_TIMEOUT_SEC environment variable
      2. [daemon].idle_timeout_sec in daecore.toml
      3. argparse default (28800 = 8h)
    Value 0 disables idle shutdown regardless of source.
    """
    import os as _os
    env_val = _os.environ.get('DAECORE_IDLE_TIMEOUT_SEC')
    if env_val is not None:
        try:
            return int(env_val)
        except ValueError:
            print(
                f"WARN: DAECORE_IDLE_TIMEOUT_SEC={env_val!r} is not an integer; "
                f"falling back to daecore.toml / argparse default.",
                file=sys.stderr,
            )
    try:
        cfg = _load_config(None)
        if cfg.daemon.idle_timeout_sec is not None:
            return cfg.daemon.idle_timeout_sec
    except Exception:
        pass
    return argparse_default


def _preflight_embed_warmup() -> None:
    """Fire a synthetic embed call to amortize ONNX InferenceSession init.

    Deferred import of daecore.server keeps this helper patchable from
    tests without forcing server module-level code to run at import time.
    Best-effort: any exception logs a single warning and returns.
    """
    try:
        from daecore.server import _embed as _server_embed
        _server_embed("warmup")
    except Exception as exc:
        print(
            f"daecore daemon: pre-flight embedder warmup skipped ({exc})",
            file=sys.stderr,
        )


def cmd_serve(args):
    """`daecore serve` — run the MCP server as a singleton HTTP daemon.

    Localhost-bind is enforced unless `--allow-remote` is explicit:
    the daemon has no auth/CSRF and exposes the full write surface
    (`remember`, conflict tools), so a non-loopback bind on an
    untrusted network leaks durable agent memory.

    Idle shutdown: self-exits after `--idle-timeout-sec` with no
    in-flight requests so the host doesn't hold an idle ONNX model.
    The auto-spawn launcher resurrects on the next client call.

    Transport is `streamable-http`; clients reach the same MCP tool
    surface via `http://<host>:<port>/mcp` (see FastMCP settings
    `streamable_http_path`).
    """
    import json as _json
    import os as _os
    import socket as _socket
    import time as _time

    host = args.host
    port = args.port
    idle_timeout = _resolve_idle_timeout(args.idle_timeout_sec)

    pidfile = Path(args.pidfile).expanduser() if args.pidfile else _default_pidfile_path()

    # Singleton guard — must run before the bind probe so that a pre-existing
    # daemon owning the port produces a clean exit rather than an OSError.
    rc = _check_singleton(host, port, pidfile)
    if rc is not None:
        return rc

    if host not in ('127.0.0.1', 'localhost', '::1'):
        if not getattr(args, 'allow_remote', False):
            print(
                f"ERROR: refusing to bind Daecore daemon outside localhost ({host}). "
                f"The daemon has no auth/CSRF and exposes the full memory + write "
                f"surface. Pass --allow-remote only on a trusted dev network.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        print(
            f"WARNING: binding outside localhost ({host}). Daecore daemon is "
            f"single-user; auth and CSRF are intentionally absent.",
            file=sys.stderr,
        )

    # Fail-fast bind check — otherwise FastMCP can swallow OSError deep
    # in uvicorn and leave a stale pidfile pointing at a dead daemon.
    probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
    probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
    try:
        probe.bind((host, port))
    except OSError as e:
        print(
            f"ERROR: cannot bind {host}:{port} — {e}. "
            f"Another Daecore daemon may already be running; "
            f"check the pidfile and use `taskkill /PID <pid>` to stop it.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    finally:
        probe.close()

    print(
        f"daecore daemon: pid={_os.getpid()} bind=http://{host}:{port}/mcp "
        f"idle_timeout={idle_timeout}s pidfile={pidfile}",
        file=sys.stderr,
    )

    # Embedder warmup runs on a background thread so it cannot block the
    # bind-and-pidfile readiness path. The launcher's TCP+pidfile probe
    # has a fixed budget; a cold ONNX model load (especially first-run
    # download) can exceed it and would otherwise fail auto-start hard.
    # First real recall may briefly wait on the model lock if warmup
    # hasn't finished — acceptable; orphan-proc accumulation from a
    # failed launcher is the worse outcome.
    import threading as _warmup_threading
    _warmup_threading.Thread(
        target=_preflight_embed_warmup,
        name='daecore-warmup',
        daemon=True,
    ).start()

    # Idle-shutdown watcher — wakes every 60s, calls `os._exit(0)` when
    # `(now - last_request_at) > idle_timeout` AND no in-flight requests.
    # The server module exposes `_last_request_at` + `_active_request_count`
    # for this purpose (added in the same commit as `run_http`).
    if idle_timeout > 0:
        _start_idle_watcher(idle_timeout, pidfile)

    # Heartbeat thread — writes wall-clock timestamp every 60s so downstream
    # tooling can compute offline duration without querying the daemon.
    last_seen_path = _default_last_seen_path()
    last_seen_path.parent.mkdir(parents=True, exist_ok=True)
    _start_heartbeat(last_seen_path)

    # Pidfile is written inside a startup thread that polls until the port is
    # actually bound. This ensures the launcher never reads a pidfile pointing
    # at a daemon that hasn't finished booting — the ownership check in
    # `_daemon_alive_and_trusted` only succeeds after the port is live.
    pidfile_data = {
        'pid': _os.getpid(),
        'host': host,
        'port': port,
        'started_at': _time.time(),
        'idle_timeout_sec': idle_timeout,
        'version': _daecore_version(),
        'python_executable': sys.executable,
        'config': _os.environ.get('DAECORE_CONFIG'),
    }

    def _write_pidfile_after_bind():
        import time as _t
        import socket as _sock
        deadline = _t.monotonic() + 30.0
        while _t.monotonic() < deadline:
            try:
                with _sock.create_connection((host, port), timeout=1.0):
                    break
            except OSError:
                _t.sleep(0.1)
        pidfile.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Write-then-rename for atomicity — a launcher reading the
            # pidfile mid-write must never see a partial JSON document.
            tmp = pidfile.with_suffix('.tmp')
            tmp.write_text(_json.dumps(pidfile_data, indent=2))
            tmp.replace(pidfile)
        except OSError as e:
            print(f"WARN: cannot write pidfile {pidfile}: {e}", file=sys.stderr)

    import threading as _threading
    _threading.Thread(
        target=_write_pidfile_after_bind,
        name='daecore-pidfile-writer',
        daemon=True,
    ).start()

    try:
        from daecore.server import run_http
        run_http(host=host, port=port)
    finally:
        try:
            pidfile.unlink(missing_ok=True)
        except OSError:
            pass


def _default_pidfile_path():
    """Default daemon pidfile: $DAECORE_HOME/daemon.pid or ~/.daecore/daemon.pid.

    Co-locates with the queries.jsonl / memory store written by the
    server, so a `cat ~/.daecore/daemon.pid` doctor check just works.
    """
    import os as _os
    home = _os.environ.get('DAECORE_HOME')
    if home:
        return Path(home).expanduser() / 'daemon.pid'
    return Path.home() / '.daecore' / 'daemon.pid'


def _default_last_seen_path():
    """Heartbeat file: $DAECORE_HOME/daemon.last_seen or ~/.daecore/daemon.last_seen."""
    import os as _os
    home = _os.environ.get('DAECORE_HOME')
    if home:
        return Path(home).expanduser() / 'daemon.last_seen'
    return Path.home() / '.daecore' / 'daemon.last_seen'


def _check_singleton(host: str, port: int, pidfile: Path) -> 'int | None':
    """Check whether a daemon is already running on host:port.

    Reads the pidfile and validates the running daemon's ownership.
    Returns an exit code to short-circuit `cmd_serve`, or None to continue.

    Exit codes:
      0 — daemon already running with matching interpreter + config; nothing to do.
      2 — pidfile claims a different interpreter or config; manual intervention needed.
      None — no valid daemon found; proceed with clean start.
    """
    import json as _json
    import os as _os
    import socket as _socket

    try:
        data = _json.loads(pidfile.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None  # absent or corrupt — clean start

    try:
        pid = int(data['pid'])
        claimed_host = str(data['host'])
        claimed_port = int(data['port'])
    except (KeyError, TypeError, ValueError):
        return None  # unreadable shape — treat as stale

    # Check process liveness
    alive = False
    if pid > 0:
        if _os.name == 'nt':
            import ctypes as _ctypes
            handle = _ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if handle:
                _ctypes.windll.kernel32.CloseHandle(handle)
                alive = True
        else:
            try:
                _os.kill(pid, 0)
                alive = True
            except OSError:
                pass

    if not alive:
        return None  # stale pidfile — clean start

    # Check interpreter match
    claimed_python = data.get('python_executable')
    if claimed_python:
        try:
            same_env = Path(claimed_python).expanduser().resolve() == Path(sys.executable).expanduser().resolve()
            if not same_env and _os.name == 'nt':
                # pythonw.exe vs python.exe in same dir counts as same env
                cp = Path(claimed_python).expanduser()
                lp = Path(sys.executable).expanduser()
                python_bins = {'python.exe', 'pythonw.exe'}
                if cp.name.lower() in python_bins and lp.name.lower() in python_bins:
                    try:
                        same_env = cp.resolve().parent == lp.resolve().parent
                    except OSError:
                        same_env = cp.parent == lp.parent
        except OSError:
            same_env = False
    else:
        same_env = True  # no executable recorded — treat as match

    # Check config match
    claimed_config = data.get('config')
    expected_config = _os.environ.get('DAECORE_CONFIG')
    if expected_config and claimed_config:
        try:
            config_match = (
                Path(claimed_config).expanduser().resolve()
                == Path(expected_config).expanduser().resolve()
            )
        except OSError:
            config_match = str(claimed_config) == str(expected_config)
    else:
        config_match = True  # one or both absent — no conflict to declare

    if not same_env or not config_match:
        print(
            f"daecore daemon: pidfile claims a different interpreter / config — "
            f"refusing to start; manually clear {pidfile} to override.",
            file=sys.stderr,
        )
        return 2

    # Check TCP liveness — is the daemon actually serving?
    tcp_alive = False
    try:
        with _socket.create_connection((claimed_host, claimed_port), timeout=2.0):
            tcp_alive = True
    except OSError:
        pass

    if tcp_alive and claimed_host == host and claimed_port == port:
        print(
            f"daecore daemon: already running at {claimed_host}:{claimed_port} "
            f"(pid {pid}) — exiting.",
        )
        return 0

    # Pidfile present but TCP dead — stale; proceed
    return None


def _start_heartbeat(last_seen_path: Path, cadence_sec: int = 60, stop_event=None) -> None:
    """Spawn a daemon thread that writes wall-clock time to last_seen_path every cadence_sec.

    The file contains a single float (seconds since epoch) written atomically
    via rename. Downstream tooling computes offline duration as
    `time.time() - float(last_seen_path.read_text())`.
    """
    import threading as _threading
    import time as _time

    def _beat():
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            try:
                tmp = last_seen_path.with_suffix('.tmp')
                tmp.write_text(str(_time.time()), encoding='utf-8')
                tmp.replace(last_seen_path)
            except OSError:
                pass
            for _ in range(cadence_sec * 10):
                if stop_event is not None and stop_event.is_set():
                    return
                _time.sleep(0.1)

    t = _threading.Thread(target=_beat, name='daecore-heartbeat', daemon=True)
    t.start()


def _daecore_version():
    """Best-effort version string for pidfile diagnostics."""
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return 'unknown'


def _start_idle_watcher(idle_timeout_sec, pidfile):
    """Spawn the daemon idle-shutdown watcher thread.

    Reads `daecore.server._last_request_at` / `_active_request_count`
    every 60s; calls `os._exit(0)` when idle past the timeout AND no
    in-flight requests remain. `os._exit` bypasses `try/finally`, so
    the watcher unlinks the pidfile itself — a stale pidfile would
    fool the launcher's TCP probe into proxying to a dead port.
    """
    import os as _os
    import threading as _threading
    import time as _time
    from daecore import server as _server

    def _watch():
        _time.sleep(max(60, idle_timeout_sec // 6))
        while True:
            now = _time.monotonic()
            last = getattr(_server, '_last_request_at', None) or 0.0
            active = getattr(_server, '_active_request_count', 0)
            idle_for = now - last if last else now
            if idle_for >= idle_timeout_sec and active == 0:
                print(
                    f"daecore daemon: idle {idle_for:.0f}s > {idle_timeout_sec}s, exiting "
                    f"(launcher will respawn on next client call).",
                    file=sys.stderr,
                )
                try:
                    pidfile.unlink(missing_ok=True)
                except OSError:
                    pass
                _os._exit(0)
            _time.sleep(60)

    t = _threading.Thread(target=_watch, name='daecore-idle-watcher', daemon=True)
    t.start()


def cmd_ui(args):
    """`daecore ui` — open Daecore Cortex (localhost workbench) in the browser.

    Serves the FastAPI backend on `127.0.0.1:7423` and (when a frontend
    bundle is present at `src/daecore/ui/static/dist/`) opens it in the
    user's default browser.

    Localhost-bind enforced unless `--allow-remote` is explicit. The UI
    was not designed for multi-user use.
    """
    host = args.host
    port = args.port
    if host != '127.0.0.1' and host != 'localhost':
        if not getattr(args, 'allow_remote', False):
            print(
                f"ERROR: refusing to bind Daecore Cortex outside localhost ({host}). "
                f"The UI has no auth or CSRF protection. Pass --allow-remote "
                f"only on a trusted network.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        print(
            f"WARNING: binding outside localhost ({host}) is not supported. "
            f"Daecore Cortex is single-user; auth and CSRF are intentionally absent.",
            file=sys.stderr,
        )

    if args.demo:
        try:
            _seed_demo_queries(args)
        except OSError as e:
            print(f"WARN: demo seed failed: {e}", file=sys.stderr)

    try:
        import uvicorn  # noqa: F401  — fail fast if [ui] extras missing

        from daecore.ui import create_app
    except ImportError:
        print(
            "ERROR: `daecore ui` requires the [ui] extras.\n"
            "  pip install 'daecore[ui]'",
            file=sys.stderr,
        )
        return 1

    # `--dev` spawns Vite alongside the backend so HMR + API come up in
    # one command. Browser opens to Vite (`:5173`), which proxies /api
    # and /events to uvicorn (`:7423`). Both processes share lifetime —
    # Ctrl+C takes the whole tree down via _kill_process_tree.
    vite_proc = None
    if args.dev:
        vite_proc = _spawn_vite_dev_server()
        if vite_proc is None:
            return 1
        if not _wait_for_port('127.0.0.1', 5173, timeout=20.0):
            print(
                "WARN: Vite didn't bind :5173 within 20s. The backend will still "
                "start; check the pnpm output above for errors.",
                file=sys.stderr,
            )

    # Detect frontend bundle BEFORE opening the browser so a missing
    # bundle doesn't dump the user on the 503 SPA_BUNDLE_MISSING page.
    # `cmd_ui` resolves through src/daecore/cli.py → src/daecore/ui/static/dist.
    # In --dev mode the bundle is irrelevant — Vite serves from source.
    static_dist = Path(__file__).resolve().parent / 'ui' / 'static' / 'dist'
    bundle_present = (static_dist / 'index.html').is_file()
    if not bundle_present and not args.dev:
        print(
            "WARNING: Daecore Cortex frontend bundle is missing.\n"
            f"  Expected: {static_dist}\n"
            "  This wheel was built without the SPA bundle, OR you're\n"
            "  running from a dev checkout that hasn't run `pnpm build`.\n"
            "  The API at /api/* will still serve; the dashboard will not.\n"
            "  Fix one of:\n"
            "    pip install --upgrade daecore\n"
            "    pnpm --prefix src/daecore/ui-source install && pnpm --prefix src/daecore/ui-source build\n"
            "    daecore ui --dev   (HMR; spawns Vite alongside the backend)",
            file=sys.stderr,
        )
        # Don't open the browser to a 503 page — uvicorn still runs the
        # API for any agent/tool that calls /api/* directly.
        args.no_open = True

    app = create_app()
    if args.dev:
        print(
            f"daecore ui --dev: backend on http://{host}:{port}/, "
            "Vite on http://127.0.0.1:5173/ (proxies /api → backend)",
            file=sys.stderr,
        )
    else:
        print(f"daecore ui: serving Cortex on http://{host}:{port}/", file=sys.stderr)
    if not args.no_open:
        import webbrowser
        if args.dev:
            # Defer the open until uvicorn has bound :7423 too. Otherwise
            # Vite serves index.html instantly and the first /api hop
            # fails before uvicorn comes up — a noisy cold start.
            import threading
            def _open_when_ready():
                if _wait_for_port('127.0.0.1', port, timeout=10.0):
                    try:
                        webbrowser.open('http://127.0.0.1:5173/')
                    except Exception:  # noqa: BLE001 — best-effort
                        pass
            threading.Thread(target=_open_when_ready, daemon=True).start()
        else:
            try:
                webbrowser.open(f'http://{host}:{port}/')
            except Exception:  # noqa: BLE001 — `webbrowser` is best-effort
                pass

    import uvicorn
    try:
        uvicorn.run(app, host=host, port=port, log_level='warning')
    finally:
        # uvicorn catches SIGINT and exits cleanly, so finally fires on
        # Ctrl+C. atexit alone is unreliable across platforms here.
        if vite_proc is not None:
            _kill_process_tree(vite_proc)
    return 0


def _spawn_vite_dev_server():
    """Start `pnpm dev` in a new process group so we can take the
    whole tree (pnpm shim → node → Vite) down on backend exit.

    Returns the Popen handle, or None if dev mode is unavailable
    (no ui-source/, no pnpm on PATH) — the caller has already printed
    the reason and should exit non-zero.
    """
    import shutil
    import subprocess

    ui_source = Path(__file__).resolve().parent / 'ui-source'
    if not (ui_source / 'package.json').is_file():
        print(
            "ERROR: `--dev` requires the frontend source tree at\n"
            f"  {ui_source}\n"
            "This wheel was built without ui-source/. Run `--dev` from a\n"
            "checkout of tools/daecore/, or drop --dev and use the packaged\n"
            "bundle.",
            file=sys.stderr,
        )
        return None

    pnpm = shutil.which('pnpm')
    if pnpm is None:
        print(
            "ERROR: `--dev` needs `pnpm` on PATH. Install Node.js + pnpm,\n"
            "or run `pnpm dev` and `daecore ui` in separate terminals.",
            file=sys.stderr,
        )
        return None

    # New process group on both platforms — Vite is a grandchild of the
    # pnpm shim; killing the shim alone strands node/Vite on :5173 and
    # the next `--dev` run fails strict-port. Group kill fixes that.
    kwargs = {'cwd': str(ui_source)}
    if sys.platform == 'win32':
        kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs['start_new_session'] = True

    print(f"daecore ui --dev: spawning `pnpm dev` in {ui_source}", file=sys.stderr)
    return subprocess.Popen([pnpm, 'dev'], **kwargs)


def _kill_process_tree(proc) -> None:
    """Take down the pnpm/node/Vite tree on backend shutdown. Falls
    through escalating signals (CTRL_BREAK / SIGTERM → terminate → kill)
    so a hung Vite can't keep :5173 bound after we exit.
    """
    import os
    import signal as _sig
    import subprocess

    if proc.poll() is not None:
        return
    try:
        if sys.platform == 'win32':
            proc.send_signal(_sig.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, _sig.SIGTERM)
        try:
            proc.wait(timeout=4)
            return
        except subprocess.TimeoutExpired:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    """Poll a TCP port until it accepts a connection, or timeout.

    Resolves via getaddrinfo so a hostname like 'localhost' is probed
    against every address family the OS returns (v4 and v6). On Windows
    Vite's default `localhost` binds to ::1 only — an AF_INET-only probe
    falsely times out even when the server is up.

    Used to (a) confirm Vite is up before warning the user, and (b)
    delay the browser open until uvicorn has also bound, so the first
    /api proxy hop doesn't 502 on cold start.
    """
    import socket
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return False
        for family, socktype, proto, _canon, sockaddr in infos:
            with socket.socket(family, socktype, proto) as s:
                s.settimeout(0.5)
                try:
                    s.connect(sockaddr)
                    return True
                except OSError:
                    pass
        time.sleep(0.25)
    return False


def _seed_demo_queries(args) -> None:
    """Synthesize a screenshot-grade queries.jsonl for `daecore ui --demo`.

    Resolves chunk_ids against the live index, varies tools and timestamps
    over the last 7 days, mixes cache_hit/duration_ms, and includes one
    `prepare_context` row to exercise the file-path renderer (UI_DESIGN
    §14a). Refuses to run without an index — empty rows degrade the demo.

    Determinism: random.Random(0xDEAD_BEEF) so successive runs produce
    the same output, useful for reproducible screenshots.
    """
    import json
    import random
    from datetime import UTC, datetime, timedelta

    from daecore import query_log
    from daecore.storage import open_db

    config = _load_config(args)
    if not config.index_path.exists():
        print(
            f"WARN: demo seed skipped — no index at {config.index_path}.\n"
            "  Run `daecore refresh` first, then re-launch with --demo.",
            file=sys.stderr,
        )
        return

    rng = random.Random(0xDEAD_BEEF)
    conn = open_db(config.index_path)
    try:
        # Deterministic id-order so the rng's chunk picks are stable
        # across runs; SQLite's RANDOM() is not seedable, so source-side
        # randomness would break screenshot reproducibility.
        rows = conn.execute(
            'SELECT id, source, source_path, section_path FROM chunks '
            'ORDER BY id LIMIT 40'
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        print('WARN: demo seed skipped — index has zero chunks.', file=sys.stderr)
        return

    chunks = [
        {
            'id': r[0],
            'source': r[1] or '?',
            'source_path': r[2] or '',
            'section_path': r[3],
        }
        for r in rows
    ]

    # Tool/query templates. `prepare_context` is intentionally one of the
    # tools so the Queries panel renders its file-path discriminator.
    markdown_context_sample = next(
        (
            c['source_path']
            for c in chunks
            if c['source_path'].replace('\\', '/').endswith('.md')
        ),
        'api/src/payments/stripe.ts',
    )
    samples: list[tuple[str, str]] = [
        ('recall_lessons', 'stripe webhook signature verification'),
        ('recall_lessons', 'idempotency key collision under retries'),
        ('recall_lessons', 'jwt token rotation grace window'),
        ('recall_errors', 'payment failure recovery'),
        ('recall_errors', 'database deadlock under high contention'),
        ('recall_decisions', 'rail switch deadline'),
        ('recall_decisions', 'sqlite vs postgres for embeddings'),
        ('recall_research', 'late chunking for retrieval quality'),
        ('recall_handoffs', 'compliance migration phase 2 status'),
        ('prepare_context', 'api/src/payments/stripe.ts'),
        ('prepare_context', markdown_context_sample),
    ]

    log = query_log.log_path()
    log.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    written = 0
    with open(log, 'a', encoding='utf-8') as f:
        for i in range(30):
            tool, q = rng.choice(samples)
            # Spread over last 7 days, weighted toward recent so the
            # 7d Coverage heatmap has a realistic taper.
            hours_back = rng.choices(
                [rng.uniform(0, 6), rng.uniform(6, 48), rng.uniform(48, 168)],
                weights=[5, 3, 2],
            )[0]
            ts_dt = now - timedelta(hours=hours_back)
            iso_ts = (
                ts_dt.strftime('%Y-%m-%dT%H:%M:%S.')
                + f'{ts_dt.microsecond // 1000:03d}Z'
            )
            entry_id = (
                f'q-{ts_dt.strftime("%Y-%m-%dT%H%M%S-%f")}-demo{i}'
            )
            n_results = rng.randint(2, 5)
            picked = rng.sample(chunks, min(n_results, len(chunks)))
            entry_chunks = []
            for rank, c in enumerate(picked):
                score = round(rng.uniform(0.55, 0.95) - rank * 0.05, 4)
                entry_chunks.append(
                    {
                        'chunk_id': c['id'],
                        'source': c['source'],
                        'source_path': c['source_path'],
                        'section_path': c['section_path'],
                        'score': score,
                        'score_layers': {'final': score},
                    }
                )
            entry = {
                'id': entry_id,
                'ts': iso_ts,
                'tool': tool,
                'query': q,
                'chunk_count': len(entry_chunks),
                'duration_ms': rng.choice([18, 31, 42, 67, 89, 124, 203]),
                'cache_hit': rng.random() < 0.25,
                'chunks': entry_chunks,
            }
            f.write(json.dumps(entry, ensure_ascii=False, separators=(',', ':')))
            f.write('\n')
            written += 1
    print(
        f'daecore ui --demo: seeded {written} synthetic queries from {len(chunks)} chunks → {log}',
        file=sys.stderr,
    )


def _doctor_check_python() -> tuple[str, str, str]:
    import sys as _s
    v = _s.version_info
    if (v.major, v.minor) < (3, 12):
        return ('python', 'FAIL', f'{v.major}.{v.minor} — daecore requires Python ≥ 3.12')
    return ('python', 'OK', f'{v.major}.{v.minor}.{v.micro}')


def _doctor_check_sqlite_vec() -> tuple[str, str, str]:
    try:
        import sqlite_vec  # noqa: F401
    except ImportError as e:
        return ('sqlite-vec', 'FAIL', f'import failed ({e}); reinstall daecore')
    return ('sqlite-vec', 'OK', 'importable')


def _doctor_check_embedder_cache(config) -> tuple[str, str, str]:
    """Best-effort: check if the configured embedder is locally cached."""
    name = config.embedder_model
    # `daecore/...` is a local LoRA bundle — check the ONNX dir env or default.
    if name.startswith('daecore/'):
        import os as _os
        bundle_dir = _os.environ.get('DAECORE_LORA_ONNX_DIR')
        if not bundle_dir:
            try:
                from daecore.lora_embedder import DEFAULT_ONNX_DIR
                bundle_dir = str(DEFAULT_ONNX_DIR)
            except Exception:
                return ('embedder', 'WARN', f'{name} (LoRA path unresolvable; set DAECORE_LORA_ONNX_DIR)')
        bundle_path = Path(bundle_dir)
        if not bundle_path.exists():
            return ('embedder', 'FAIL', f'{name} bundle missing at {bundle_path}')
        return ('embedder', 'OK', f'{name} bundle at {bundle_path}')
    # Hugging Face / fastembed model — heuristic on the HF cache.
    import os as _os
    hf_home = _os.environ.get('HF_HOME') or _os.environ.get('HUGGINGFACE_HUB_CACHE')
    if hf_home:
        cache_path = Path(hf_home).expanduser()
    else:
        cache_path = Path.home() / '.cache' / 'huggingface'
    # fastembed and sentence-transformers normalize the slashes differently;
    # accept either dir shape as a hit.
    name_norm = name.replace('/', _os.sep)
    candidates = [
        cache_path / 'hub' / f'models--{name.replace("/", "--")}',
        cache_path / 'fastembed_cache' / name_norm,
        cache_path / name_norm,
    ]
    for c in candidates:
        if c.exists():
            return ('embedder', 'OK', f'{name} cached at {c}')
    return (
        'embedder', 'WARN',
        f'{name} not found in {cache_path} — run `daecore setup` to pre-download',
    )


def _doctor_check_reranker_cache(config) -> tuple[str, str, str]:
    name = config.reranker_model
    if name.startswith('daecore/'):
        import os as _os
        bundle_dir = _os.environ.get('DAECORE_LORA_RERANKER_DIR')
        if not bundle_dir:
            return ('reranker', 'WARN', f'{name} (set DAECORE_LORA_RERANKER_DIR)')
        if not Path(bundle_dir).exists():
            return ('reranker', 'FAIL', f'{name} bundle missing at {bundle_dir}')
        return ('reranker', 'OK', f'{name} at {bundle_dir}')
    # Same heuristic as embedder.
    import os as _os
    hf_home = _os.environ.get('HF_HOME') or _os.environ.get('HUGGINGFACE_HUB_CACHE')
    cache_path = Path(hf_home).expanduser() if hf_home else Path.home() / '.cache' / 'huggingface'
    candidate = cache_path / 'hub' / f'models--{name.replace("/", "--")}'
    if candidate.exists():
        return ('reranker', 'OK', f'{name} cached')
    return (
        'reranker', 'WARN',
        f'{name} not found in HF cache — run `daecore setup`',
    )


def _doctor_check_index(config) -> tuple[str, str, str]:
    p = Path(config.index_path)
    if not p.exists():
        return ('index', 'WARN', f'{p} does not exist — run `daecore refresh` to build it')
    try:
        size_mb = p.stat().st_size / (1024 * 1024)
    except OSError as e:
        return ('index', 'FAIL', f'cannot stat {p}: {e}')
    return ('index', 'OK', f'{p} ({size_mb:.1f} MB)')


def _doctor_check_schema(config) -> tuple[str, str, str]:
    from daecore import storage
    p = Path(config.index_path)
    if not p.exists():
        return ('schema', 'SKIP', 'no index yet')
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return ('schema', 'FAIL', f'open_db failed: {e}')
    try:
        try:
            stored_version = storage.get_meta(conn, 'schema_version')
        except Exception as e:
            return ('schema', 'FAIL', f'meta read failed: {e}')
        chunks = storage.get_chunk_count(conn)
        # Fail-closed: if daecore.storage stops exposing SCHEMA_VERSION as a
        # module-level constant the check has nothing to compare against.
        # Default-to-stored would silently always pass; surface the bug.
        if not hasattr(storage, 'SCHEMA_VERSION'):
            return (
                'schema', 'FAIL',
                'daecore.storage missing SCHEMA_VERSION — package corruption?',
            )
        expected = str(storage.SCHEMA_VERSION)
        if stored_version is None:
            return ('schema', 'FAIL', 'no schema_version recorded — corrupt index')
        if stored_version != expected:
            return (
                'schema', 'FAIL',
                f'index schema_version={stored_version}, package expects {expected} '
                f'— run `daecore refresh` to rebuild',
            )
        return ('schema', 'OK', f'v{stored_version} ({chunks} chunks)')
    finally:
        conn.close()


def _doctor_check_config(config) -> tuple[str, str, str]:
    if config.config_path is None:
        return ('config', 'WARN', 'no daecore.toml found — using package default')
    n_sources = len(config.sources)
    return ('config', 'OK', f'{config.config_path} ({n_sources} source[s])')


def _doctor_check_env_shadow(config) -> tuple[str, str, str]:
    """Surface any env-var that's overriding the toml-declared model."""
    import os as _os
    shadows = []
    env_embed = _os.environ.get('DAECORE_EMBED_MODEL')
    env_rerank = _os.environ.get('DAECORE_RERANKER')
    if env_embed:
        shadows.append(f'DAECORE_EMBED_MODEL={env_embed}')
    if env_rerank:
        shadows.append(f'DAECORE_RERANKER={env_rerank}')
    if not shadows:
        return ('env-shadow', 'OK', 'no env-vars overriding toml')
    return ('env-shadow', 'WARN', '; '.join(shadows) + ' (env overrides toml)')


def _doctor_check_gpu() -> tuple[str, str, str]:
    """Heuristic GPU-provider detection — informational, never fails."""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except ImportError:
        return ('gpu', 'WARN', 'onnxruntime not importable')
    accel = [p for p in providers if p != 'CPUExecutionProvider']
    if accel:
        return ('gpu', 'OK', f'available: {accel}')
    return ('gpu', 'WARN', 'CPU-only (install daecore[gpu-directml] or [gpu-cuda] for cold-build speedup)')


def _doctor_check_source_quality(config) -> tuple[str, str, str]:
    """Per-source post-refresh quality audit (Tier 1 supplement).

    For every `[[sources]]` block in `daecore.toml`, surface anomalies that
    suggest the parser misfired or the auto-detect picked the wrong arm:

      - chunk_count == 0          → FAIL  (parser produced no output)
      - >80% chunks <50 chars     → WARN  (parser fragmenting or stub content)
      - chunk_count == 1          → WARN  (parser collapsed everything; likely shape mismatch)

    Skipped silently when the config has no `[[sources]]` (default-template
    install) or when the index doesn't exist yet (`daecore refresh` not run).
    """
    p = Path(config.index_path)
    if not p.exists():
        return ('source-quality', 'SKIP', 'no index')
    if not config.sources:
        return ('source-quality', 'SKIP', 'no [[sources]] in config')

    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return ('source-quality', 'FAIL', f'open_db failed: {e}')

    try:
        cur = conn.cursor()
        try:
            rows = cur.execute(
                "SELECT source, COUNT(*) AS n, "
                "SUM(CASE WHEN length(content) < 50 THEN 1 ELSE 0 END) AS short_n "
                "FROM chunks GROUP BY source"
            ).fetchall()
        except Exception as e:
            return ('source-quality', 'FAIL', f'query failed: {e}')
        per_source = {row[0]: (row[1], row[2] or 0) for row in rows}

        zero_chunks: list[str] = []
        short_dominant: list[str] = []
        single_chunk: list[str] = []
        for src in config.sources:
            n, short_n = per_source.get(src.name, (0, 0))
            if n == 0:
                zero_chunks.append(src.name)
                continue
            if n == 1:
                single_chunk.append(src.name)
                continue
            if short_n / n > 0.80:
                short_dominant.append(f'{src.name} ({100 * short_n // n}% short)')

        problems: list[str] = []
        if zero_chunks:
            problems.append(f"{len(zero_chunks)} zero-chunk: {', '.join(zero_chunks)}")
        if single_chunk:
            problems.append(f"{len(single_chunk)} single-chunk: {', '.join(single_chunk)}")
        if short_dominant:
            problems.append(f"{len(short_dominant)} short-dominant: {', '.join(short_dominant)}")

        if zero_chunks:
            return ('source-quality', 'FAIL', '; '.join(problems))
        if problems:
            return ('source-quality', 'WARN', '; '.join(problems))
        return (
            'source-quality', 'OK',
            f'{len(config.sources)} source(s) producing chunks',
        )
    finally:
        conn.close()


def _doctor_check_live_reindex(config) -> tuple[str, str, str]:
    """Live reindex needs `watchdog`; warn loudly if enabled-but-missing.

    Without this, `[live_reindex] enabled = true` silently degrades to
    "no auto-refresh" with only a stderr line at daecore-mcp boot. The
    user might not see that line until they wonder why edits aren't
    picked up.
    """
    if not config.live_reindex.enabled:
        return ('live-reindex', 'OK', 'disabled in [live_reindex]')
    try:
        import watchdog  # noqa: F401
    except ImportError:
        return (
            'live-reindex',
            'WARN',
            '[live_reindex].enabled=true but `watchdog` not installed; '
            'install with `pip install daecore[live]`',
        )
    return ('live-reindex', 'OK', f'watchdog ready (debounce {config.live_reindex.debounce_ms}ms)')


def _doctor_check_overlapping_sources(config) -> tuple[str, str, str]:
    """Warn when two `[[sources]]` blocks resolve to overlapping files.

    Live-reindex uses first-match semantics on overlapping globs (the
    cheaper `delta_update_for_file` path); full `refresh_archive`
    walks all sources and dedupes by chunk_id. The two paths diverge
    on overlap, so flagging it lets the user fix the config before
    drift surfaces as missing chunks. README documents the contract
    in the live-reindex section.
    """
    from daecore.parsers import expand_paths

    file_sets: list[tuple[str, set[Path]]] = []
    for source in config.sources:
        try:
            paths = {
                p.resolve()
                for p in expand_paths(
                    source.path,
                    source.path_glob,
                    source.glob,
                    source.recursive,
                    config.repo_root,
                    exclude_globs=source.exclude_globs,
                )
                if p.is_file()
            }
        except OSError:
            continue
        file_sets.append((source.name, paths))

    overlaps: list[str] = []
    for i, (name_a, set_a) in enumerate(file_sets):
        for name_b, set_b in file_sets[i + 1:]:
            shared = set_a & set_b
            if shared:
                # Show one example file so the user can grep their
                # config for the offending entry.
                example = next(iter(shared))
                overlaps.append(f'{name_a} ↔ {name_b} ({example.name})')

    if not overlaps:
        return ('source-globs', 'OK', f'{len(file_sets)} source(s); no overlaps')
    return (
        'source-globs',
        'WARN',
        'overlapping sources (first-match on live-reindex): ' + '; '.join(overlaps[:3]),
    )


def _doctor_check_sample_query(config) -> tuple[str, str, str]:
    """Run one tiny query to confirm the searcher pipeline is wired."""
    p = Path(config.index_path)
    if not p.exists():
        return ('sample-query', 'SKIP', 'no index')
    from daecore import storage
    try:
        conn = storage.open_db(str(p))
        try:
            chunks = storage.get_chunk_count(conn)
        finally:
            conn.close()
    except Exception as e:
        return ('sample-query', 'FAIL', f'pre-query check failed: {e}')
    if chunks == 0:
        return ('sample-query', 'SKIP', 'index empty')
    # Skip the actual embedding+search to keep doctor fast (<1s typical).
    # `doctor` only needs to confirm the wiring is plausible; full
    # search rehearsal lives in `daecore search`.
    return ('sample-query', 'OK', f'{chunks} chunks ready')


def _doctor_jsonl_summary(path: Path, count_fields: tuple[str, ...] = ()) -> dict:
    summary = {
        'path': str(path),
        'exists': path.exists(),
        'valid_lines': 0,
        'invalid_lines': 0,
        'read_error': None,
        'field_counts': {field: {} for field in count_fields},
    }
    if not path.exists():
        return summary

    try:
        with path.open('r', encoding='utf-8') as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    summary['invalid_lines'] += 1
                    continue
                if not isinstance(obj, dict):
                    summary['invalid_lines'] += 1
                    continue
                summary['valid_lines'] += 1
                for field in count_fields:
                    value = str(obj.get(field) or 'unknown')
                    counts = summary['field_counts'][field]
                    counts[value] = counts.get(value, 0) + 1
    except OSError as exc:
        summary['read_error'] = f'{type(exc).__name__}: {exc}'
    return summary


def _doctor_memory_stats(config) -> dict:
    stats = {
        'status': 'OK',
        'path': None,
        'exists': False,
        'records': 0,
        'active_records': 0,
        'events': 0,
        'edges': 0,
        'states': {},
        'tiers': {},
        'files': {},
        'issues': [],
    }
    try:
        from daecore.memory import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 — doctor should report, not crash.
        stats['status'] = 'FAIL'
        stats['issues'].append(f'memory store unavailable: {type(exc).__name__}: {exc}')
        return stats

    stats['path'] = str(store.memory_dir)
    stats['exists'] = store.memory_dir.exists()

    files = {
        'records': _doctor_jsonl_summary(store.records_path, ('state', 'tier')),
        'events': _doctor_jsonl_summary(store.events_path),
        'edges': _doctor_jsonl_summary(store.edges_path),
    }
    stats['files'] = files
    stats['records'] = files['records']['valid_lines']
    stats['events'] = files['events']['valid_lines']
    stats['edges'] = files['edges']['valid_lines']
    stats['states'] = dict(sorted(files['records']['field_counts']['state'].items()))
    stats['tiers'] = dict(sorted(files['records']['field_counts']['tier'].items()))
    stats['active_records'] = stats['states'].get('active', 0)

    for label, file_stats in files.items():
        read_error = file_stats.get('read_error')
        if read_error:
            stats['issues'].append(f'{label}.jsonl read failed: {read_error}')
        invalid = file_stats.get('invalid_lines', 0)
        if invalid:
            stats['issues'].append(f'{label}.jsonl has {invalid} invalid JSONL line(s)')

    if any('read failed' in issue for issue in stats['issues']):
        stats['status'] = 'FAIL'
    elif stats['issues']:
        stats['status'] = 'WARN'
    return stats


def _format_count_map(counts: dict) -> str:
    if not counts:
        return 'none'
    return ', '.join(f'{key}={value}' for key, value in sorted(counts.items()))


def _doctor_check_memory_store_from_stats(stats: dict) -> tuple[str, str, str]:
    path = stats.get('path') or 'unavailable'
    msg = (
        f"{path} ({stats['records']} records, {stats['active_records']} active; "
        f"{stats['events']} events; {stats['edges']} edges; "
        f"states: {_format_count_map(stats['states'])}; "
        f"tiers: {_format_count_map(stats['tiers'])})"
    )
    issues = stats.get('issues') or []
    if issues:
        msg += '; ' + '; '.join(str(issue) for issue in issues)
    return ('memory-store', str(stats['status']), msg)


def _doctor_check_memory_store(config) -> tuple[str, str, str]:
    return _doctor_check_memory_store_from_stats(_doctor_memory_stats(config))


# ---------------------------------------------------------------------
# Setup-layer doctor checks (read-only)
# ---------------------------------------------------------------------
#
# These four checks surface drift between the canonical Daecore setup
# templates and what's actually installed on the consumer's machine.
# They are READ-ONLY in this phase — remediation hooks land in
# `daecore doctor --fix` (Phase 2b). Each returns the standard
# `(name, status, message)` tuple consumed by `cmd_doctor`.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested (and a
#          `--fix` will be available in Phase 2b)
#   FAIL — drift detected AND state is operationally broken (e.g.,
#          memory store from a newer Daecore version that this runtime
#          cannot read)
#   SKIP — check is not applicable (e.g., memory store absent)


_HOOK_TARGETS = (
    ('session', 'session-daecore-first-banner.js'),
    ('prompt', 'prompt-daecore-intent-hint.js'),
    ('stop', 'stop-daecore-write-nudge.js'),
    ('pre', 'pre-daecore-subagent-reminder.js'),
)


def _doctor_check_setup_split_scope(project_root: Path) -> tuple[str, str, str]:
    """WARN when a chain dispatcher references daecore hooks that live user-scope.

    A project's `.claude/hooks/chains/*` dispatcher references hook
    files by name. If the user installed daecore user-scope (default)
    AND a dispatcher entry still names a project-scope daecore hook,
    the dispatcher won't find it — "everything says installed, nothing
    fires." Detect that exact mismatch (not merely the directory layout)
    so the WARN clears once the operator scrubs stale dispatcher refs.
    """
    user_hooks_dir = Path.home() / '.claude' / 'hooks'
    user_hooks_present = any(
        (user_hooks_dir / sub / name).exists()
        for sub, name in _HOOK_TARGETS
    )
    project_chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not (user_hooks_present and project_chains_dir.is_dir()):
        return ('setup-split-scope', 'OK', 'no scope mismatch detected')

    # Hook stems without `.js` so the search matches both `'../sub/name'`
    # and `'../sub/name.js'` dispatcher import patterns.  Map stem → sub so
    # the predicate can verify the dispatcher reference would actually fail
    # to resolve (project-scope hook file absent) before flagging — a
    # dispatcher reference with a working project-scope file in place is a
    # dual-install, not a split-scope mismatch.
    hook_stem_to_sub = {
        name.removesuffix('.js'): sub for sub, name in _HOOK_TARGETS
    }
    stale_targets: list[str] = []
    try:
        dispatcher_files = sorted(project_chains_dir.glob('*.js'))
    except OSError:
        dispatcher_files = []
    for dispatcher in dispatcher_files:
        try:
            text = dispatcher.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for stem, sub in hook_stem_to_sub.items():
            if stem not in text:
                continue
            project_hook = project_root / '.claude' / 'hooks' / sub / f'{stem}.js'
            if project_hook.exists():
                continue  # dispatcher reference resolves at project-scope
            stale_targets.append(f'{dispatcher.name} -> {stem}')
            break  # one stale reference per dispatcher is enough to flag

    if stale_targets:
        sample = ', '.join(stale_targets[:3])
        return (
            'setup-split-scope', 'WARN',
            f'user-scope daecore hooks at {user_hooks_dir} but project chain '
            f'dispatcher still references project-scope paths ({sample}). '
            f'Re-run `daecore setup --upgrade --migrate` to scrub stale '
            f'refs, or `daecore setup --scope project` to keep hooks '
            f'project-scope so the dispatcher reaches them.',
        )
    return ('setup-split-scope', 'OK', 'no scope mismatch detected')


def _doctor_check_setup_sentinel_orphans(project_root: Path) -> tuple[str, str, str]:
    """WARN per Daecore-owned target file that lacks the `_daecore_owned` sentinel.

    A sentinel-missing file at an install target path is the load-bearing
    failure mode that caused the 2026-05-14 adoption-ledger silent-fail
    (pre-ledger Stop hook lacked the sentinel, so the install engine had
    no way to detect it needed upgrading). Scan both user-scope and
    project-scope install targets across pre- and post-rename naming.
    """
    bases = [
        Path.home() / '.claude' / 'hooks',
        project_root / '.claude' / 'hooks',
    ]
    orphans: list[Path] = []
    for base in bases:
        for sub, name in _HOOK_TARGETS:
            target = base / sub / name
            if not target.exists():
                continue
            try:
                text = target.read_text(encoding='utf-8')
            except OSError:
                continue
            if '_daecore_owned:' not in text:
                orphans.append(target)
    if not orphans:
        return ('setup-sentinel-orphans', 'OK', 'no orphan hook files')
    rel = ', '.join(str(p) for p in orphans[:3])
    suffix = f' (+{len(orphans) - 3} more)' if len(orphans) > 3 else ''
    return (
        'setup-sentinel-orphans', 'WARN',
        f'{len(orphans)} hook file(s) lack `_daecore_owned` sentinel: '
        f'{rel}{suffix}. Back up + delete, then re-run `daecore setup` '
        f'(Phase 2b `--fix` will automate this).',
    )


def _doctor_check_setup_ledger_writer() -> tuple[str, str, str]:
    """Surface the 2026-05-12 adoption-ledger silent-fail class.

    States:
        OK     — `~/.daecore/adoption-ledger.jsonl` exists and has entries.
        WARN   — Stop hook installed but lacks `appendLedger` (pre-2026-
                 05-12 version); ledger writes will silently no-op.
        WARN   — Stop hook code is current but ledger file empty/missing
                 (no Stop boundary fired yet, or hook chain not wired).
        SKIP   — No Stop hook installed at any known target path.
    """
    ledger = Path.home() / '.daecore' / 'adoption-ledger.jsonl'
    stop_hook = Path.home() / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
    if not stop_hook.exists():
        stop_hook = None  # type: ignore[assignment]
    if stop_hook is None:
        return ('setup-ledger-writer', 'SKIP', 'no user-scope Stop hook installed')
    try:
        hook_src = stop_hook.read_text(encoding='utf-8')
    except OSError as exc:
        return ('setup-ledger-writer', 'WARN', f'could not read {stop_hook}: {exc}')
    has_writer = 'appendLedger' in hook_src or 'adoption-ledger.jsonl' in hook_src
    if not has_writer:
        return (
            'setup-ledger-writer', 'WARN',
            f'{stop_hook} lacks ledger-writing code (pre-2026-05-12 install). '
            f'Re-run `daecore setup --upgrade` to refresh.',
        )
    if not ledger.exists():
        return (
            'setup-ledger-writer', 'WARN',
            f'Stop hook is current but {ledger} has not been created. '
            f'The hook fires on Stop boundaries — confirm the hook chain '
            f'dispatcher is wired and fire one Claude Code Stop event.',
        )
    try:
        line_count = sum(1 for _ in ledger.open(encoding='utf-8'))
    except OSError as exc:
        return ('setup-ledger-writer', 'WARN', f'could not read {ledger}: {exc}')
    if line_count == 0:
        return (
            'setup-ledger-writer', 'WARN',
            f'{ledger} exists but is empty.',
        )
    return ('setup-ledger-writer', 'OK', f'{ledger} ({line_count} entries)')


def _doctor_check_setup_schema_version(config) -> tuple[str, str, str]:
    """FAIL if the memory store is from a newer Daecore than this runtime supports.

    Read-only counterpart to D12's install-time auto-detect. The actual
    refusal-to-install happens in `daecore install`; this check surfaces
    the same drift in `daecore doctor` output so a user who notices the
    install error can confirm it via `doctor`.
    """
    try:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION
    except ImportError as exc:
        return (
            'setup-schema-version', 'FAIL',
            f'cannot import MEMORY_SCHEMA_VERSION: {exc}',
        )
    records_path = Path.home() / '.daecore' / 'memory' / 'records.jsonl'
    if not records_path.exists():
        return ('setup-schema-version', 'SKIP', 'no memory store on disk')
    try:
        with records_path.open(encoding='utf-8') as fh:
            first_line = fh.readline().strip()
    except OSError as exc:
        return ('setup-schema-version', 'WARN', f'could not read {records_path}: {exc}')
    if not first_line:
        return ('setup-schema-version', 'SKIP', 'memory store empty')
    try:
        record = json.loads(first_line)
    except json.JSONDecodeError as exc:
        return (
            'setup-schema-version', 'WARN',
            f'first record at {records_path} is not valid JSON: {exc}',
        )
    found_version = record.get('schema_version')
    if found_version is None:
        return (
            'setup-schema-version', 'WARN',
            f'no schema_version field in first record at {records_path} '
            f'(pre-2026-05-09 store; auto-migration will fill on next write)',
        )
    try:
        found_int = int(found_version)
    except (TypeError, ValueError):
        return (
            'setup-schema-version', 'WARN',
            f'schema_version {found_version!r} is not an integer',
        )
    if found_int > MEMORY_SCHEMA_VERSION:
        return (
            'setup-schema-version', 'FAIL',
            f'memory store schema_version={found_int} is newer than this '
            f'runtime supports (max={MEMORY_SCHEMA_VERSION}). Upgrade '
            f'`daecore` to a version that supports this store, or remove '
            f'{records_path.parent} to reset.',
        )
    return (
        'setup-schema-version', 'OK',
        f'schema_version={found_int} (max supported={MEMORY_SCHEMA_VERSION})',
    )


def _doctor_event_log_errors(n_lines: int = 500) -> list[dict]:
    """Return error-level records from the three Daecore event logs.

    Returns the union of ``mcp_events.jsonl``, ``daemon_events.jsonl``,
    and ``reindex_events.jsonl`` filtered to ``level >= "error"``,
    ordered by file then by position within the tail window.
    """
    try:
        from daecore.observability.event_log import (
            _DAEMON_EVENTS,
            _MCP_EVENTS,
            _REINDEX_EVENTS,
            _daecore_home,
            tail_errors,
        )
    except ImportError:
        return []
    home = _daecore_home()
    results: list[dict] = []
    for fname in (_MCP_EVENTS, _DAEMON_EVENTS, _REINDEX_EVENTS):
        results.extend(tail_errors(home / fname, n_lines))
    return results


def _doctor_check_event_log_errors() -> tuple[str, str, str]:
    """Item 8 — healthy-silent event log error filter.

    Tails the three Daecore event logs.  When no error-level records
    exist, returns OK with a minimal message (healthy = silent: no
    error block printed).  When errors are found, surfaces each with
    its ``action_hint`` (if present) so the operator knows what to do.
    """
    errors = _doctor_event_log_errors()
    if not errors:
        return ('event-log-errors', 'OK', 'no errors in event logs')
    # Render a compact summary.
    lines = []
    for rec in errors[:10]:  # cap display at 10 to keep doctor readable
        kind = rec.get('kind', '?')
        ts = rec.get('timestamp', '?')
        hint = rec.get('action_hint', '')
        msg = f"[{ts}] {kind}"
        if hint:
            msg += f" — {hint}"
        lines.append(msg)
    total = len(errors)
    tail = f" (+{total - 10} more)" if total > 10 else ""
    return (
        'event-log-errors',
        'WARN',
        f"{total} error event(s){tail}: {'; '.join(lines[:3])}",
    )


def _scope_state_path() -> Path:
    """Path to the scope-mode state file used for first-transition gating."""
    home = Path(
        __import__('os').environ.get('DAECORE_HOME', str(Path.home() / '.daecore'))
    )
    return home / 'scope_state.json'


def _load_scope_state() -> dict:
    p = _scope_state_path()
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_scope_state(state: dict) -> None:
    p = _scope_state_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(state), encoding='utf-8')
    except OSError:
        pass


def _doctor_check_scope_default(config) -> tuple[str, str, str]:
    """Surface scope_default_auto_flipped_to_strict on first strict transition only.

    Fires INFO exactly once: when the current mode is strict + auto-detected
    AND the prior persisted mode was relaxed (or absent). Subsequent runs in
    steady-state strict return OK without noise.
    """
    scope = getattr(config, 'scope', None)
    if scope is None:
        return ('scope-default', 'SKIP', 'no scope config')
    mode = getattr(scope, 'mode', 'relaxed')
    auto = getattr(scope, '_auto_detected', False)

    state = _load_scope_state()
    prior_mode = state.get('mode')

    # Persist current mode for next run.
    _save_scope_state({'mode': mode})

    # Fire INFO only on the first relaxed → strict transition.
    if mode == 'strict' and auto and prior_mode == 'relaxed':
        return (
            'scope-default',
            'INFO',
            'scope_default_auto_flipped_to_strict: ≥2 project scopes detected. '
            'recall_* now filters to current project only. '
            'Override with [scope] mode = "relaxed" or "all" in daecore.toml.',
        )
    return ('scope-default', 'OK', f'scope.mode={mode} (auto_detected={auto})')


def _doctor_check_read_audit_rate(n_lines: int = 1000) -> tuple[str, str, str]:
    """Surface read_audit_rate_anomaly when any per-minute bucket exceeds 100 calls.

    Tails ``mcp_events.jsonl`` and counts ``read_audit`` events per minute over
    the trailing window.  Any bucket with more than 100 events triggers INFO.
    """
    try:
        from datetime import datetime, timezone
        from daecore.observability.event_log import _MCP_EVENTS, _daecore_home
    except ImportError:
        return ('read-audit-rate', 'SKIP', 'observability module not available')

    path = _daecore_home() / _MCP_EVENTS
    if not path.exists():
        return ('read-audit-rate', 'OK', 'no mcp_events.jsonl')

    buckets: dict[str, int] = {}
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as exc:
        return ('read-audit-rate', 'SKIP', f'could not read mcp_events.jsonl: {exc}')

    for line in lines[-n_lines:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get('kind') != 'read_audit':
            continue
        ts_str = obj.get('timestamp', '')
        try:
            dt = datetime.fromisoformat(ts_str)
            minute_key = dt.strftime('%Y-%m-%dT%H:%M')
        except (ValueError, TypeError):
            minute_key = 'unknown'
        buckets[minute_key] = buckets.get(minute_key, 0) + 1

    if not buckets:
        return ('read-audit-rate', 'OK', 'no read_audit events in tail window')

    max_per_min = max(buckets.values())
    if max_per_min > 100:
        return (
            'read-audit-rate',
            'INFO',
            f'read_audit_rate_anomaly: {max_per_min} read_audit calls in one minute '
            '(threshold=100). Possible agent loop or misconfigured recall.',
        )
    return ('read-audit-rate', 'OK', f'max read_audit rate: {max_per_min}/min')


def _doctor_check_scanner_flagged() -> tuple[str, str, str]:
    """Surface scanner state and per-source record counts.

    Three states:
      OK   — scanner imports, zero flagged, zero unavailable on disk
      WARN — scanner imports but flagged or unavailable counts > 0,
             OR scanner cannot be imported (current writes admit unscanned records)

    Key name 'scanner-flagged' is preserved for external consumer compatibility.
    """
    try:
        from daecore.security.scanner import get_flagged_count
        scanner_available = True
        quarantine_count = get_flagged_count()
    except ImportError:
        scanner_available = False
        quarantine_count = 0

    try:
        from daecore.install import _count_flagged_records, _count_unavailable_records
        remembered_flagged = _count_flagged_records()
        remembered_unavailable = _count_unavailable_records()
    except Exception:
        remembered_flagged = 0
        remembered_unavailable = 0

    if not scanner_available:
        return (
            'scanner-flagged',
            'WARN',
            'Scanner module unavailable — current writes admit records UNSCANNED. '
            'Install daecore with security extras (`pip install daecore[security]`). '
            f'{remembered_unavailable} historical unscanned record(s) on disk. '
            'Run `daecore install --check-records` to review.',
        )

    total = quarantine_count + remembered_flagged + remembered_unavailable
    if total == 0:
        return ('scanner-flagged', 'OK', 'no quarantine tombstones, no flagged or unscanned records')
    return (
        'scanner-flagged',
        'WARN',
        f'{quarantine_count} quarantine tombstone(s), '
        f'{remembered_flagged} flagged remembered record(s), '
        f'{remembered_unavailable} unscanned record(s). '
        'Review ~/.daecore/quarantine/ and run `daecore install --check-records`.',
    )


def _doctor_status_summary(checks: list[tuple[str, str, str]]) -> dict[str, int]:
    return {
        'ok': sum(1 for c in checks if c[1] == 'OK'),
        'warn': sum(1 for c in checks if c[1] == 'WARN'),
        'fail': sum(1 for c in checks if c[1] == 'FAIL'),
        'skip': sum(1 for c in checks if c[1] == 'SKIP'),
    }


def _doctor_report(checks: list[tuple[str, str, str]], memory_stats: dict) -> dict:
    summary = _doctor_status_summary(checks)
    if summary['fail']:
        status = 'fail'
    elif summary['warn']:
        status = 'warn'
    else:
        status = 'ok'
    return {
        'status': status,
        'summary': summary,
        'checks': [
            {'name': name, 'status': check_status, 'message': message}
            for name, check_status, message in checks
        ],
        'memory': memory_stats,
    }


def _safe_run_check(check_fn, *args) -> tuple[str, str, str]:
    """Run a doctor check, converting any unexpected exception into a FAIL.

    Without this wrapper a check that raises (typically a missing
    transitive dependency like `sqlite_vec` causing an ImportError on
    `from daecore import storage`) would propagate up out of the
    `checks` list comprehension and crash the entire `cmd_doctor`
    command — the exact opposite of what doctor is for. Surfacing
    the exception class + message keeps the rest of the report
    visible and actionable.
    """
    name = check_fn.__name__
    if name.startswith('_doctor_check_'):
        name = name[len('_doctor_check_'):]
    try:
        return check_fn(*args)
    except Exception as exc:  # noqa: BLE001 — broad by design
        return (name, 'FAIL', f'check crashed: {type(exc).__name__}: {exc}')


def _doctor_run_fix(
    *,
    checks: list[tuple[str, str, str]],
    memory_stats: dict,
    config,
    project_root: Path,
    yes: bool,
    dry_run: bool,
    emit_json: bool,
) -> int:
    """Drive the safety-tier remediation pass over ``checks``.

    Returns 0 when every fixable finding is resolved (or there were no
    fixable findings); 1 when at least one remediation failed or
    required a prompt the operator didn't pass with --yes.
    """
    from daecore.doctor.remediation import (
        RemediationContext,
        RemediationOutcome,
        classify,
        dispatch,
    )

    ctx = RemediationContext(
        project_root=project_root,
        yes=yes,
        dry_run=dry_run,
        config=config,
    )

    fix_rows: list[dict] = []
    any_unresolved = False
    for name, status, msg in checks:
        if status == 'OK':
            fix_rows.append({
                'name': name,
                'status': status,
                'tier': 'auto',
                'remediation': 'noop',
                'detail': '',
            })
            continue
        entry = classify(name)
        outcome: RemediationOutcome = dispatch(name, status, ctx=ctx)
        if outcome.status in ('error', 'prompt-required', 'skipped'):
            any_unresolved = True
        fix_rows.append({
            'name': name,
            'status': status,
            'tier': entry.tier.value,
            'remediation': outcome.status,
            'detail': outcome.detail,
        })

    if emit_json:
        print(json.dumps({
            'mode': 'fix',
            'dry_run': dry_run,
            'rows': fix_rows,
            'unresolved': any_unresolved,
        }, indent=2))
        return 1 if any_unresolved else 0

    print('daecore doctor --fix' + (' (dry-run)' if dry_run else ''))
    for row in fix_rows:
        marker = '  '
        if row['remediation'] == 'fixed':
            marker = '✓ '
        elif row['remediation'] in ('error', 'prompt-required'):
            marker = '! '
        elif row['remediation'] in ('skipped', 'sidecar'):
            marker = '~ '
        print(
            f"  {marker}[{row['status']:4s}] {row['name']:24s} "
            f"({row['tier']}) {row['remediation']}"
        )
        if row['detail']:
            print(f"      {row['detail']}")
    print()
    if any_unresolved:
        print('summary: some findings need operator action; re-run with --yes '
              'for PROMPT-tier items, or address UNFIXABLE rows manually.')
        return 1
    print('summary: all fixable findings resolved.')
    return 0


def cmd_doctor(args):
    """Run health checks on the install + workspace and surface anything broken.

    Exit code: 1 if any FAIL, 0 otherwise (WARN does not fail). Designed
    to be the first thing an AI agent runs after `daecore init` to validate
    the setup, and the first thing a human runs when retrieval feels off.
    """
    try:
        config = _load_config(args)
        config_check = _safe_run_check(_doctor_check_config, config)
    except Exception as e:
        if getattr(args, 'json', False):
            print(json.dumps({
                'status': 'fail',
                'summary': {'ok': 0, 'warn': 0, 'fail': 1, 'skip': 0},
                'checks': [
                    {'name': 'config', 'status': 'FAIL', 'message': str(e)},
                ],
                'memory': None,
            }, indent=2))
            return 1
        print(f"FAIL config: {e}")
        print("\nCould not load daecore.toml. Fix the config error before re-running.")
        return 1

    # Each check is wrapped in `_safe_run_check` so a single check
    # raising (e.g. a missing `sqlite_vec` causing the schema check's
    # transitive `from daecore import storage` to ImportError) surfaces
    # as a FAIL row rather than crashing the whole report.
    memory_stats = _doctor_memory_stats(config)
    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    checks = [
        _safe_run_check(_doctor_check_python),
        _safe_run_check(_doctor_check_sqlite_vec),
        config_check,
        _safe_run_check(_doctor_check_env_shadow, config),
        _safe_run_check(_doctor_check_embedder_cache, config),
        _safe_run_check(_doctor_check_reranker_cache, config),
        _safe_run_check(_doctor_check_gpu),
        _safe_run_check(_doctor_check_index, config),
        _safe_run_check(_doctor_check_schema, config),
        _safe_run_check(_doctor_check_source_quality, config),
        _safe_run_check(_doctor_check_live_reindex, config),
        _safe_run_check(_doctor_check_overlapping_sources, config),
        _safe_run_check(_doctor_check_sample_query, config),
        _doctor_check_memory_store_from_stats(memory_stats),
        # Setup-layer drift checks (Phase 2a step 3, 2026-05-14) — read-only;
        # `daecore doctor --fix` (Phase 2b) will turn the WARNs into actions.
        _safe_run_check(_doctor_check_setup_split_scope, project_root),
        _safe_run_check(_doctor_check_setup_sentinel_orphans, project_root),
        _safe_run_check(_doctor_check_setup_ledger_writer),
        _safe_run_check(_doctor_check_setup_schema_version, config),
        # Item 8 — event log error surface (healthy = silent)
        _safe_run_check(_doctor_check_event_log_errors),
        # Item 9 — scope default signal
        _safe_run_check(_doctor_check_scope_default, config),
        # Item 11 — injection scanner flagged records
        _safe_run_check(_doctor_check_scanner_flagged),
        # Item 12 — read audit rate anomaly
        _safe_run_check(_doctor_check_read_audit_rate),
    ]

    summary = _doctor_status_summary(checks)
    fails = summary['fail']
    warns = summary['warn']

    if getattr(args, 'fix', False):
        return _doctor_run_fix(
            checks=checks,
            memory_stats=memory_stats,
            config=config,
            project_root=project_root,
            yes=bool(getattr(args, 'yes', False)),
            dry_run=bool(getattr(args, 'dry_run', False)),
            emit_json=bool(getattr(args, 'json', False)),
        )

    if getattr(args, 'json', False):
        report = _doctor_report(checks, memory_stats)
        print(json.dumps(report, indent=2))
        return 1 if fails else 0

    print("daecore doctor")
    for name, status, msg in checks:
        print(f"  [{status:4s}] {name:14s} {msg}")
    print()
    if fails:
        print(f"summary: {fails} FAIL, {warns} WARN — fix FAIL items before continuing")
        return 1
    if warns:
        print(f"summary: {warns} WARN — non-blocking; address as needed")
    else:
        print("summary: all checks passed")
    return 0


def _classify_question_type(question: str) -> str:
    """Best-effort taxonomy assignment based on question phrasing."""
    q = question.lower().strip()
    if q.startswith(('why', 'rationale', 'reason')) or 'rationale' in q or 'decision' in q:
        return 'decision_rationale'
    if q.startswith(('how do', 'how to', 'how can', 'what steps', 'what is the procedure')):
        return 'how_to'
    if q.startswith(('what is', 'where ', 'when ', 'which ')):
        return 'fact_lookup'
    return 'pattern_recognition'


def _matches_substring_for(content: str) -> str:
    """Pick a stable phrase from the chunk that retrieval matching can grep on."""
    from daecore.retrieval import matches_substring_for

    return matches_substring_for(content)


def cmd_bootstrap_golden_set(args):
    """Walk H2 anchors from the index, ask user for surfacing questions.

    Output: `eval/golden_set.jsonl` (or `--output PATH`). Re-runs append by
    default; `--overwrite` replaces. Stops cleanly on Ctrl+C, saving entries
    collected so far.
    """
    import json as _json
    import random as _random

    from daecore import storage

    config = _load_config(args)
    db_path = Path(config.index_path)
    if not db_path.exists():
        print(
            "ERROR: no index. Run `daecore refresh` first to build the corpus "
            "this command samples from.",
            file=sys.stderr,
        )
        return 1

    output = Path(args.output) if args.output else (
        config.repo_root / 'eval' / 'golden_set.jsonl'
    )

    # Re-run handling.
    existing: list[dict] = []
    mode_msg = 'creating new golden set'
    if output.exists():
        action = args.action  # 'append' / 'overwrite' / None
        if action is None and not args.no_prompt:
            raw = input(
                f"{output} already exists. (a)ppend, (o)verwrite, (q)uit? [a]: "
            ).strip().lower() or 'a'
            if raw.startswith('q'):
                print("aborted.")
                return 0
            action = 'overwrite' if raw.startswith('o') else 'append'
        elif action is None:
            action = 'append'
        if action == 'append':
            with open(output, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            existing.append(_json.loads(line))
                        except _json.JSONDecodeError:
                            pass
            mode_msg = f'appending to existing {len(existing)} entries'
        else:
            mode_msg = 'overwriting existing file'

    # Sample H2-anchored chunks. Querying for `section_path LIKE '%##%'`
    # grabs both `## H2` and `# H1 / ## H2` shapes (markdown_section vs
    # markdown_h1_h2). Bullet parsers don't produce H2 paths so they
    # naturally drop out — bullets are usually too small to be standalone
    # golden-set targets anyway.
    conn = storage.open_db(str(db_path))
    try:
        rows = conn.execute(
            """
            SELECT rowid, source, source_path, section_path, content, title, date
            FROM chunks
            WHERE section_path IS NOT NULL
              AND section_path LIKE '%##%'
            """
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        print(
            "ERROR: no H2-anchored chunks in the index. The bootstrap flow "
            "needs section-style chunks (markdown_section / markdown_h1_h2 "
            "parsers). Bullet-only corpora aren't supported yet — add a "
            "section-shaped source to daecore.toml or skip this step.",
            file=sys.stderr,
        )
        return 1

    target = max(1, args.target)
    if target > len(rows):
        print(f"  note: requested --target={target} but only {len(rows)} H2 chunks exist; capping.")
        target = len(rows)

    # Distribute across sources: round-robin through source-buckets so a
    # single dominant source doesn't crowd out smaller ones.
    by_source: dict[str, list] = {}
    for r in rows:
        by_source.setdefault(r['source'], []).append(r)
    rng = _random.Random(args.seed)
    for src in by_source:
        rng.shuffle(by_source[src])
    sources = list(by_source.keys())
    picked: list = []
    while len(picked) < target and any(by_source.values()):
        for src in sources:
            if by_source[src] and len(picked) < target:
                picked.append(by_source[src].pop())

    # Determine starting id index from existing entries.
    def _next_id_index(entries: list[dict]) -> int:
        max_n = 0
        for e in entries:
            eid = e.get('id', '')
            if isinstance(eid, str) and len(eid) > 1:
                try:
                    max_n = max(max_n, int(''.join(c for c in eid if c.isdigit()) or '0'))
                except ValueError:
                    pass
        return max_n + 1

    next_idx = _next_id_index(existing)

    print(f"\nbootstrap-golden-set: {mode_msg}")
    print(
        f"  sampled {len(picked)} H2 chunk(s) across {len(sources)} source(s); "
        f"output -> {output}"
    )
    print("  Empty input skips a chunk. Ctrl+C saves what you've entered so far.\n")

    new_entries: list[dict] = []
    try:
        for i, r in enumerate(picked, start=1):
            section = r['section_path'] or '?'
            preview = (r['content'] or '')[:300].replace('\n', ' ')
            print(f"--- {i}/{len(picked)}  ({r['source']}) {section}")
            print(f"    {r['source_path']}")
            print(f"    {preview}{'...' if len(r['content'] or '') > 300 else ''}")
            try:
                question = input("    question (empty=skip): ").strip()
            except EOFError:
                question = ''
            if not question:
                continue
            entry = {
                'id': f'g{next_idx:03d}',
                'question': question,
                'expected': [{
                    'source_file': r['source_path'],
                    'heading_path': section,
                    'matches_substring': _matches_substring_for(r['content']),
                }],
                'type': _classify_question_type(question),
                'notes': '',
            }
            new_entries.append(entry)
            next_idx += 1
            print(f"    -> {entry['id']} (type: {entry['type']})\n")
    except KeyboardInterrupt:
        print("\n  interrupted — saving entries collected so far")

    output.parent.mkdir(parents=True, exist_ok=True)
    final_entries = existing + new_entries if mode_msg.startswith('appending') else new_entries
    with open(output, 'w', encoding='utf-8') as f:
        for e in final_entries:
            f.write(_json.dumps(e, ensure_ascii=False) + '\n')

    print(
        f"\nwrote {len(final_entries)} entries to {output} "
        f"(+{len(new_entries)} new this run)"
    )
    if len(final_entries) >= 100:
        print("  ready for `daecore train` — corpus passes the ~100-entry training floor.")
    elif len(final_entries) >= 20:
        print("  enough for `daecore eval` baseline; aim for ~100+ before LoRA training.")
    else:
        print("  add more entries (target ≥20) before relying on `daecore eval` numbers.")
    return 0


def cmd_train(args):
    """Fine-tune a corpus-specific embedder LoRA (wraps `daecore.training.lora`)."""
    config = _load_config(args)
    try:
        from daecore.training import train_embedder
        from daecore.training.lora import TrainConfig
    except ImportError as e:
        print(
            f"ERROR: training requires the [training] extras "
            f"(`pip install daecore[training]`). Missing: {e}",
            file=sys.stderr,
        )
        return 1

    # Default golden path: `<repo>/eval/golden_set.jsonl`. User-supplied
    # --golden always wins.
    if args.golden:
        golden = Path(args.golden)
    else:
        golden = config.repo_root / 'eval' / 'golden_set.jsonl'
    output = Path(args.output) if args.output else (
        config.repo_root / 'models' / f"{config.repo_root.name}-lora"
    )
    cfg = TrainConfig(
        golden_path=golden,
        output_dir=output,
        index_db=config.index_path,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        hard_negatives=args.hard_negatives,
        use_cuda=not args.no_cuda,
    )
    try:
        train_embedder(cfg)
        return 0
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def cmd_evaluate(args):
    """Run `daecore eval` against a golden set and emit results.json."""
    config = _load_config(args)
    try:
        from daecore import evaluation
    except ImportError as e:
        print(
            f"ERROR: `daecore eval` requires the [eval] extras "
            f"(`pip install daecore[eval]`). Missing: {e}",
            file=sys.stderr,
        )
        return 1
    return evaluation.cli_main(args, config)


def cmd_explain(args):
    """Explain why Daecore retrieved each result for a query."""
    from daecore.agentic import explain_query, render_explain_markdown

    config = _load_config(args)
    try:
        report = explain_query(
            config,
            args.query,
            source=args.source,
            top_k=args.top_k,
            threshold=args.threshold,
            pipeline=args.pipeline,
        )
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_explain_markdown(report))
    return 0 if not report.get('error') else 1


def cmd_maintain(args):
    """Agent-facing maintenance report with safe generated artifacts."""
    from daecore.agentic import (
        maintenance_report,
        render_maintenance_markdown,
        write_safe_artifacts,
    )

    config = _load_config(args)
    report = maintenance_report(
        config,
        query_limit=args.query_limit,
        candidate_stale_days=args.candidate_stale_days,
        candidate_min_keep_confidence=args.candidate_min_keep_confidence,
        candidate_hygiene_limit=args.candidate_hygiene_limit,
    )
    artifact_result = None
    if args.apply_safe:
        artifact_result = write_safe_artifacts(
            config,
            report,
            candidate_limit=args.candidate_limit,
        )
    clean_report = {k: v for k, v in report.items() if not k.startswith('_')}
    if artifact_result is not None:
        clean_report['safe_artifacts'] = artifact_result
    if args.format == 'json':
        print(json.dumps(clean_report, indent=2, sort_keys=True))
    else:
        print(render_maintenance_markdown(report))
        if artifact_result is not None:
            print("## Safe artifacts")
            for path in artifact_result['written']:
                print(f"- {path}")
    has_error = any(i.get('severity') == 'error' for i in report.get('issues', []))
    return 2 if has_error and args.fail_on_error else 0


def _memory_store(args):
    from daecore.memory import MemoryStore

    return MemoryStore(_load_config(args))


def _record_json(record) -> dict:
    return record.to_dict()


def cmd_remember(args):
    """Write or reinforce a generated Daecore memory record."""
    from daecore.memory import MemoryTier

    store = _memory_store(args)
    record = store.remember(
        args.content,
        tier=MemoryTier(args.tier),
        source=args.source,
        scope=args.scope,
        confidence=args.confidence,
        tags=args.tag or [],
    )
    if args.format == 'json':
        print(json.dumps(_record_json(record), indent=2, sort_keys=True))
    else:
        print(f"remembered {record.id} [{record.tier.value}] strength={record.strength:.3f}")
    return 0


def cmd_memory_search(args):
    """Search generated Daecore memory records."""
    from daecore.memory import MemoryTier, search_memory

    store = _memory_store(args)
    tier = MemoryTier(args.tier) if args.tier else None
    hits = search_memory(store, args.query, tier=tier, limit=args.limit)
    if args.format == 'json':
        print(json.dumps([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ], indent=2, sort_keys=True))
    else:
        for hit in hits:
            print(f"[{hit.score:.3f}] {hit.record.id} ({hit.record.tier.value}, {hit.record.state.value})")
            print(f"  {hit.record.content}")
            print(f"  reasons: {', '.join(hit.reasons)}")
    return 0


def cmd_brief(args):
    """Build an agent-facing memory brief and reinforce included memories."""
    from daecore.memory import MemoryEventType, search_memory

    store = _memory_store(args)
    hits = search_memory(store, args.query, limit=args.limit)
    ids = [hit.record.id for hit in hits]
    for hit in hits:
        store.activate(
            hit.record.id,
            MemoryEventType.BRIEF,
            reason='included in daecore brief',
            coactivated_ids=[i for i in ids if i != hit.record.id],
        )
    if args.format == 'json':
        print(json.dumps([
            {
                'id': hit.record.id,
                'score': hit.score,
                'reasons': hit.reasons,
                'record': hit.record.to_dict(),
            }
            for hit in hits
        ], indent=2, sort_keys=True))
    else:
        print(f"# Daecore memory brief: {args.query}\n")
        if not hits:
            print('No generated memory matched.')
        for hit in hits:
            print(f"## {hit.record.id}")
            print(f"- tier: `{hit.record.tier.value}`")
            print(f"- score: `{hit.score:.3f}`")
            print(f"- strength: `{hit.record.strength:.3f}`")
            print(f"- reasons: `{', '.join(hit.reasons)}`")
            print('')
            print(hit.record.content)
            print('')
    return 0


def cmd_memory_activate(args):
    """Reinforce or weaken one generated memory record."""
    from daecore.memory import MemoryEventType

    record = _memory_store(args).activate(
        args.id,
        MemoryEventType(args.event),
        reason=args.reason,
        coactivated_ids=args.coactivate or [],
    )
    print(json.dumps(record.to_dict(), indent=2, sort_keys=True))
    return 0


def cmd_memory_decay(args):
    """Apply or preview adaptive memory decay."""
    from daecore.memory import apply_decay

    report = apply_decay(_memory_store(args), apply=args.apply)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def cmd_memory_resolve(args):
    """Resolve generated-memory conflicts automatically."""
    from daecore.memory import resolve_conflicts

    decisions = resolve_conflicts(_memory_store(args), apply=args.apply)
    print(json.dumps([d.to_dict() for d in decisions], indent=2, sort_keys=True))
    return 0


def cmd_memory_conflicts(args):
    """Emit generated-memory conflict packets for agent reasoning."""
    from daecore.memory import build_conflict_packets

    packets = build_conflict_packets(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(packets, indent=2, sort_keys=True))
        return 0
    if not packets:
        print('No generated-memory conflicts found.')
        return 0
    for packet in packets:
        print(f"## {packet['conflict_id']}")
        print(f"- suggested_action: {packet['suggested_action']}")
        print(f"- suggested_winner_id: {packet['suggested_winner_id']}")
        print(f"- suggested_loser_id: {packet['suggested_loser_id']}")
        print(f"- confidence: {packet['suggested_confidence']:.3f}")
        print('- records:')
        for record in packet['records']:
            print(f"  - {record['id']} [{record['tier']}/{record['state']}]: {record['content']}")
        print('')
    return 0


def cmd_memory_apply_resolution(args):
    """Apply a primary-agent conflict-resolution decision JSON file."""
    from daecore.memory import apply_agent_resolution

    decision = json.loads(Path(args.decision).read_text(encoding='utf-8'))
    result = apply_agent_resolution(
        _memory_store(args),
        decision,
        min_confidence=args.min_confidence,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def cmd_memory_synthesize(args):
    """Create coactivation synthesis candidates from repeated memory use."""
    from daecore.memory import synthesize_coactivations

    records = synthesize_coactivations(
        _memory_store(args),
        threshold=args.threshold,
        apply=args.apply,
    )
    payload = [
        r.to_dict() if hasattr(r, 'to_dict') else r
        for r in records
    ]
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def cmd_memory_budget(args):
    """Report generated-memory active caps, bytes, and archive candidates."""
    from daecore.memory import memory_budget_report

    report = memory_budget_report(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print('# Memory budget')
    print(f"- total_records: {report['total_records']}")
    print(f"- active_records: {report['active_records']}")
    print(f"- total_edges: {report['total_edges']}")
    print(f"- total_bytes: {report['total_bytes']}")
    for tier, detail in report['tiers'].items():
        print(
            f"- {tier}: active={detail['active_count']}/{detail['active_cap']} "
            f"over={detail['over_active_cap']} bytes={detail['bytes']}"
        )
    return 0


def cmd_memory_graph(args):
    """Report durable generated-memory coactivation edges and clusters."""
    from daecore.memory import memory_graph_report

    report = memory_graph_report(_memory_store(args))
    if args.format == 'json':
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print('# Memory graph')
    print(f"- edge_count: {report['edge_count']}")
    for cluster in report['clusters']:
        print(f"- cluster size={cluster['size']} records={', '.join(cluster['record_ids'])}")
    return 0


def cmd_memory_compact(args):
    """Plan or apply safe generated-memory compaction."""
    from daecore.memory import memory_compaction_plan

    plan = memory_compaction_plan(_memory_store(args), apply=args.apply)
    if args.format == 'json':
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    print('# Memory compaction')
    print(f"- applied: {plan['applied']}")
    print(f"- synthesis_candidates: {len(plan['synthesis_candidates'])}")
    print(f"- archive_candidates: {len(plan['archive_candidates'])}")
    print(f"- archived_ids: {len(plan['archived_ids'])}")
    return 0


def cmd_memory_eval(args):
    """Evaluate generated-memory retrieval against a JSONL golden set."""
    from daecore.memory import evaluate_memory_cases, load_memory_golden_set

    cases = load_memory_golden_set(Path(args.golden))
    context_only = [
        case.get('id') or case.get('query')
        for case in cases
        if not (
            case.get('expected_ids')
            or case.get('expected_contains')
            or case.get('forbidden_ids')
            or case.get('forbidden_contains')
        )
    ]
    if context_only:
        print(
            "ERROR: daecore memory eval only accepts generated-memory "
            "expected/forbidden cases. Use `daecore memory eval-context` "
            f"for context-composition cases: {', '.join(map(str, context_only))}",
            file=sys.stderr,
        )
        return 1
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    result = evaluate_memory_cases(_memory_store(args), cases, gates=gates)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get('passed') else 1


def cmd_memory_eval_context(args):
    """Evaluate saved prepare_agent_context JSON bundles against context cases."""
    from daecore.context_composer import evaluate_context_bundle_cases
    from daecore.memory import load_memory_golden_set

    cases = load_memory_golden_set(Path(args.golden))
    payload = json.loads(Path(args.bundle).read_text(encoding='utf-8'))
    if isinstance(payload, dict) and 'sections' in payload:
        case_id = args.case_id or (cases[0]['id'] if cases else payload.get('query'))
        bundles: dict[str, dict] | list[dict] = {str(case_id): payload}
    elif isinstance(payload, dict) and 'bundles' in payload:
        bundles = payload['bundles']
    elif isinstance(payload, list):
        bundles = payload
    else:
        bundles = payload
    result = evaluate_context_bundle_cases(cases, bundles)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get('passed') else 1


def _capture_context_source_results(
    searcher,
    config,
    source,
    query: str,
    q_emb,
    *,
    max_per_source: int,
    threshold: float,
    query_variants,
) -> list[dict]:
    from daecore.agentic import attach_evidence
    from daecore.reconstitution import reconstitute_errors_entries

    inner_top_k = (
        max(max_per_source * 3, max_per_source + 10)
        if source.reconstitute
        else max_per_source
    )
    raw = searcher.hybrid_search(
        query,
        q_emb,
        source_filter=source.name,
        top_k=inner_top_k,
        top_n=max(inner_top_k, 20),
        dense_threshold=threshold,
        fusion=config.fusion.mode,
        alpha=config.fusion.alpha,
        query_variants=query_variants,
    )
    if source.reconstitute:
        raw = reconstitute_errors_entries(raw)
    return attach_evidence(
        raw[:max_per_source],
        config,
        pipeline='hybrid_rerank',
    )


def cmd_memory_capture_context(args):
    """Capture live prepare_agent_context-equivalent bundles for context eval."""
    import os as _os

    from daecore import storage
    from daecore.context_composer import capture_context_bundles_for_cases
    from daecore.indexer import _index_is_stale, build_index, make_embedder, query_path_providers
    from daecore.memory import MemoryStore, load_memory_golden_set
    from daecore.searcher import SemanticSearcher

    config = _load_config(args)
    if not config.index_path.exists():
        print("ERROR: no index. Run `daecore refresh` first.", file=sys.stderr)
        return 1
    if _index_is_stale(config):
        if _os.environ.get('DAECORE_AUTO_REFRESH_ON_STALE') == '1':
            print(
                "daecore memory capture-context: index is stale; auto-refreshing "
                "(DAECORE_AUTO_REFRESH_ON_STALE=1).",
                file=sys.stderr,
            )
            build_index(config)
        else:
            print(
                "WARNING: index is stale; captured context metrics may not reflect current sources. "
                "Run `daecore refresh` first, or set DAECORE_AUTO_REFRESH_ON_STALE=1.",
                file=sys.stderr,
            )
    cases = load_memory_golden_set(Path(args.golden))
    try:
        searcher = SemanticSearcher(
            str(config.index_path),
            embedder_model=config.embedder_model,
            reranker_model=config.reranker_model,
        )
    except storage.SchemaMismatchError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    try:
        model = make_embedder(
            providers=query_path_providers(),
            model_id=config.embedder_model,
        )

        def corpus_retriever(query: str):
            q_emb = list(model.embed([storage.EMBED_QUERY_PREFIX + query]))[0]
            query_variants = _query_variant_pairs(model, query, q_emb)
            results: list[dict] = []
            for source in config.sources:
                results.extend(_capture_context_source_results(
                    searcher,
                    config,
                    source,
                    query,
                    q_emb,
                    max_per_source=args.max_per_source,
                    threshold=args.threshold,
                    query_variants=query_variants,
                ))
            return results

        payload = capture_context_bundles_for_cases(
            cases,
            corpus_retriever=corpus_retriever,
            memory_store=MemoryStore(config),
            max_corpus=args.max_per_source * max(1, len(config.sources)),
            max_memory=args.max_memory,
            include_candidates=args.include_candidates,
        )
    finally:
        searcher.close()
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
        print(f'daecore memory capture-context: wrote {output}')
    else:
        print(text, end='')
    return 0


def cmd_memory_bootstrap_golden(args):
    """Derive a starter generated-memory golden set from the local memory store."""
    from daecore.memory import build_memory_golden_cases, write_memory_golden_set

    config = _load_config(args)
    output = Path(args.output) if args.output else config.repo_root / 'eval' / 'memory_golden.jsonl'
    cases = build_memory_golden_cases(_memory_store(args), target_per_type=args.target_per_type)
    if not cases:
        print('ERROR: no generated-memory records available for memory golden-set bootstrap', file=sys.stderr)
        return 1
    try:
        write_memory_golden_set(output, cases, overwrite=args.force)
    except FileExistsError as e:
        print(f'ERROR: {e}. Re-run with --force to overwrite.', file=sys.stderr)
        return 1
    if args.format == 'json':
        print(json.dumps({'output': str(output), 'case_count': len(cases), 'cases': cases}, indent=2, sort_keys=True))
    else:
        print(f'daecore memory bootstrap-golden: wrote {len(cases)} case(s) to {output}')
    return 0


def cmd_memory_baseline(args):
    """Run and optionally save a generated-memory pre-training baseline report."""
    from daecore.memory import build_memory_eval_baseline, load_memory_golden_set

    golden_path = Path(args.golden)
    cases = load_memory_golden_set(golden_path)
    gates = {
        'min_recall_at_k': args.min_recall_at_k,
        'max_forbidden_hit_rate': args.max_forbidden_hit_rate,
        'max_stale_hit_rate': args.max_stale_hit_rate,
        'max_overload_hit_rate': args.max_overload_hit_rate,
        'max_candidate_hit_rate': args.max_candidate_hit_rate,
    }
    baseline = build_memory_eval_baseline(
        _memory_store(args),
        cases,
        golden_path=golden_path,
        gates=gates,
        min_training_examples=args.min_training_examples,
    )
    text = json.dumps(baseline, indent=2, sort_keys=True) + '\n'
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding='utf-8')
        print(f'daecore memory baseline: wrote {output}')
    else:
        print(text, end='')
    return 1 if args.strict and not baseline['eval']['passed'] else 0


def cmd_memory_export_training(args):
    """Export memory lifecycle signals for later retriever/reranker tuning."""
    from daecore.memory import build_training_dataset, build_training_examples

    store = _memory_store(args)
    if args.dataset:
        dataset = build_training_dataset(
            store,
            split_seed=args.split_seed,
            validation_fraction=args.validation_fraction,
            holdout_fraction=args.holdout_fraction,
        )
        text = json.dumps(dataset, indent=2, sort_keys=True) + '\n'
    else:
        examples = build_training_examples(store)
        text = ''.join(json.dumps(example, sort_keys=True) + '\n' for example in examples)
    if args.output:
        Path(args.output).write_text(text, encoding='utf-8')
    else:
        print(text, end='')
    return 0


def cmd_memory(args):
    return args.memory_func(args)


def cmd_pull(args):
    """Fetch + verify a LoRA bundle from a GitHub Release.

    Trust chain: TLS to github.com authenticates the manifest URL,
    SHA256 entries inside the manifest authenticate every file in the
    archive. Any mismatch saves the partial pull to a `.rejected/`
    sibling and refuses to write into the install path.
    """
    from daecore import lora_bundle as lb
    cache_root = Path(args.cache) if getattr(args, 'cache', None) else None
    try:
        dest = lb.pull_bundle(args.ref, cache_root=cache_root, force=args.force)
    except (lb.BundlePullError, lb.BundleVerificationError, lb.BundleManifestError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"\nbundle: {dest}\nto use:\n"
          f"  export DAECORE_EMBED_MODEL=daecore/{dest.name}\n"
          f"  export DAECORE_LORA_ONNX_DIR={dest}\n"
          f"  daecore refresh   # re-indexes against the pulled embedder",
          file=sys.stderr)
    return 0


def cmd_publish(args):
    """Publisher-only: write `manifest.json` into a bundle dir, gated on lift.

    Refuses to write when the held-out recall@10 lift over the base
    model is below the threshold (default 3pp). The `--upload-tag` flag
    is intentionally NOT a network upload — call `gh release upload`
    yourself after this command succeeds. Keeping the upload step out
    of this command means CI can publish without granting `gh` write
    scope to daecore's process.
    """
    from daecore import lora_bundle as lb
    bundle_dir = Path(args.bundle_dir)
    if not bundle_dir.is_dir():
        print(f"ERROR: bundle dir not found: {bundle_dir}", file=sys.stderr)
        return 1

    try:
        lora = json.loads(args.lora) if args.lora else None
        training = json.loads(args.training) if args.training else None
        corpus = json.loads(args.corpus) if args.corpus else None
    except json.JSONDecodeError as e:
        print(f"ERROR: --lora / --training / --corpus must be JSON: {e}", file=sys.stderr)
        return 1

    try:
        manifest, _ = lb.publish_bundle(
            bundle_dir=bundle_dir,
            name=args.name,
            base_model=args.base_model,
            embed_dim=args.embed_dim,
            this_eval_json=Path(args.eval_json),
            base_eval_json=Path(args.base_eval_json),
            lift_gate_pp=args.lift_gate,
            lift_gate_k=args.lift_gate_k,
            lora=lora,
            training=training,
            corpus=corpus,
            golden_path=Path(args.golden) if args.golden else None,
        )
    except (lb.BundleLiftGateError, lb.BundleVerificationError,
            lb.BundleManifestError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"\ndaecore publish: wrote manifest for {manifest.name}\n"
          f"  bundle: {bundle_dir}\n"
          f"  recall@{manifest.eval.get('k')}: "
          f"{manifest.eval.get('this_lora_recall')} "
          f"(base {manifest.eval.get('base_model_recall')}, "
          f"+{manifest.eval.get('delta_pp')}pp)\n"
          f"\nNext: package + upload assets, e.g.\n"
          f"  tar -czf {manifest.name.split('/')[-1]}.tar.gz -C {bundle_dir.parent} {bundle_dir.name}\n"
          f"  gh release upload <tag> {manifest.name.split('/')[-1]}.tar.gz "
          f"{bundle_dir}/manifest.json --repo <owner>/<repo>",
          file=sys.stderr)
    return 0


def main():
    # `setup` and `install` own their own argparse surface (in
    # `daecore.setup.cli` and `daecore.install`). Short-circuit before the
    # top-level parser so their flags can't be eaten as unknown args.
    if len(sys.argv) >= 2 and sys.argv[1] == 'setup':
        return cmd_setup(None)
    if len(sys.argv) >= 2 and sys.argv[1] == 'install':
        return cmd_install(None)
    parser = argparse.ArgumentParser(prog='daecore')
    # `--version` reads through the same path as `daecore.__version__`
    # (importlib.metadata when installed, _version.py fallback otherwise),
    # so what `daecore --version` prints matches what `pip show daecore`
    # reports — no second source of truth.
    from . import __version__ as _pkg_version
    parser.add_argument(
        '--version', action='version', version=f'daecore {_pkg_version}',
    )
    parser.add_argument('--config', help='Path to daecore.toml (default: ./daecore.toml)')
    sub = parser.add_subparsers(dest='cmd', required=True)

    init_p = sub.add_parser(
        'init',
        help='Scaffold daecore.toml — use --auto for content-aware detection',
    )
    init_p.add_argument(
        '--template',
        help='Template name (default: prompts; with --no-prompt picks "default")',
    )
    init_p.add_argument(
        '--dir',
        help='Target directory (default: cwd)',
    )
    init_p.add_argument(
        '--force', action='store_true',
        help='Overwrite existing daecore.toml / golden_set.example.jsonl',
    )
    init_p.add_argument(
        '--no-golden', action='store_true',
        help='Skip writing eval/golden_set.example.jsonl',
    )
    init_p.add_argument(
        '--no-prompt', action='store_true',
        help='Non-interactive: accept all defaults (suitable for AI-agent invocation)',
    )
    init_p.add_argument(
        '--auto', action='store_true',
        help='Content-aware auto-detect: walk repo, infer parsers per file, '
             'group into sources, emit annotated daecore.toml',
    )
    init_p.add_argument(
        '--preview', action='store_true',
        help='Dry-run: print the would-be-written daecore.toml and exit (no file writes). '
             'Only meaningful with --auto.',
    )
    init_p.add_argument(
        '--ai', action='store_true',
        help='Deprecated alias for --auto (will be removed in v0.3)',
    )
    init_p.add_argument(
        '--mode', choices=['scaffold', 'adopt'],
        help='Force sparse scaffold mode or existing-repo adopt mode',
    )

    sub.add_parser('refresh', help='Re-index source files')
    sub.add_parser('stats', help='Index health and strategy advice')
    sub.add_parser(
        'warm',
        help='Warm the local cache with the embedder + reranker model bundles',
    )
    sub.add_parser(
        'setup',
        help='Wire Daecore into agent hosts (Claude Code, Codex, Cursor, Copilot, AGENTS.md)',
        add_help=False,
    )
    sub.add_parser(
        'install',
        help='One-shot bootstrap (init + warm + setup + refresh + doctor)',
        add_help=False,
    )
    uninstall_p = sub.add_parser(
        'uninstall',
        help=(
            'Remove Daecore-owned setup artifacts. Memory store is preserved '
            'by default; use --purge-memory to wipe `~/.daecore/`. daecore.toml '
            'is never touched.'
        ),
    )
    uninstall_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='all',
        help='Which install scope(s) to remove from (default: all).',
    )
    uninstall_p.add_argument(
        '--purge-memory',
        action='store_true',
        help='Also remove `~/.daecore/` (memory store, queries log, ledger). Destructive.',
    )
    uninstall_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would be removed without touching disk.',
    )
    uninstall_p.add_argument(
        '--yes',
        action='store_true',
        help='Skip the confirmation prompt (CI-friendly).',
    )
    uninstall_p.add_argument(
        '--project-root',
        help='Project root (defaults to CWD).',
    )
    disable_p = sub.add_parser(
        'disable',
        help=(
            'Disable Daecore hooks + MCP server via a sentinel file. '
            'Reversible (`daecore enable`). Memory store untouched.'
        ),
    )
    disable_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='user',
        help='Which scope to disable (default: user — silences across every project).',
    )
    disable_p.add_argument(
        '--project-root',
        help='Project root for project-scope sentinel (defaults to CWD).',
    )
    disable_p.add_argument(
        '--reason',
        help='Optional reason recorded in the sentinel file (for status output).',
    )
    disable_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would happen without touching disk.',
    )

    version_p = sub.add_parser(
        'version',
        help='Print daecore version and recent hot-swap upgrade history.',
    )
    version_p.add_argument(
        '--limit',
        type=int,
        default=5,
        help='Maximum upgrade entries to show (default: 5).',
    )

    update_p = sub.add_parser(
        'update',
        help='Toggle auto-update by writing [update].auto in daecore.toml.',
    )
    update_p_group = update_p.add_mutually_exclusive_group(required=True)
    update_p_group.add_argument(
        '--enable',
        action='store_true',
        help='Enable auto-update.',
    )
    update_p_group.add_argument(
        '--disable',
        action='store_true',
        help='Disable auto-update.',
    )
    update_p.add_argument(
        '--project-root',
        help='Project root holding daecore.toml (defaults to CWD).',
    )

    enable_p = sub.add_parser(
        'enable',
        help='Re-enable Daecore hooks + MCP server (inverse of `daecore disable`).',
    )
    enable_p.add_argument(
        '--scope',
        choices=('user', 'project', 'all'),
        default='user',
        help='Which scope to enable (default: user).',
    )
    enable_p.add_argument(
        '--project-root',
        help='Project root for project-scope sentinel (defaults to CWD).',
    )
    enable_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what would happen without touching disk.',
    )

    status_p = sub.add_parser(
        'status',
        help='Report Daecore enabled/disabled state per scope + memory-store presence.',
    )
    status_p.add_argument(
        '--project-root',
        help='Project root for project-scope reporting (defaults to CWD).',
    )
    status_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable status report.',
    )
    status_p.add_argument(
        '--live',
        action='store_true',
        help=(
            'htop-style refresh-every-1s view of the daemon\'s operational '
            'surface (version, uptime, in-flight, drain state, last upgrade). '
            'Reads /health when the daemon is alive; falls back to on-disk '
            'snapshots when it is down.'
        ),
    )
    status_p.add_argument(
        '--refresh',
        type=float,
        default=1.0,
        help='Refresh interval in seconds for --live (default: 1.0).',
    )

    doctor_p = sub.add_parser(
        'doctor',
        help='Run health checks on the daecore install, workspace, and memory store',
    )
    doctor_p.add_argument(
        '--json',
        action='store_true',
        help='Emit a machine-readable doctor report',
    )
    doctor_p.add_argument(
        '--fix',
        action='store_true',
        help=(
            'Remediate fixable findings using the safety-tier matrix '
            '(auto / prompt / interactive). AUTO tier runs without '
            'confirmation; PROMPT tier requires --yes; INTERACTIVE tier '
            'writes a .new sidecar and refuses to overwrite CUSTOMIZED files.'
        ),
    )
    doctor_p.add_argument(
        '--yes',
        action='store_true',
        help='Confirm PROMPT-tier remediations (e.g. re-download HF caches).',
    )
    doctor_p.add_argument(
        '--dry-run',
        action='store_true',
        help='Report what --fix would do without touching disk.',
    )
    doctor_p.add_argument(
        '--project-root',
        help='Project root for setup-layer remediations (defaults to CWD).',
    )

    serve_p = sub.add_parser(
        'serve',
        help=(
            'Run the Daecore MCP server as a long-lived HTTP daemon on localhost. '
            'Multiple MCP-aware clients (Claude Code, Codex, Cursor, …) can then share '
            'one warm model load and one index instead of paying per-spawn cold-start.'
        ),
    )
    serve_p.add_argument(
        '--host', default='127.0.0.1',
        help=(
            'Bind host (default: 127.0.0.1). Daecore daemon is localhost-only by '
            'design; binding to a non-loopback interface would expose the memory '
            'store to the network. Use --allow-remote to override (unsafe).'
        ),
    )
    serve_p.add_argument(
        '--port', type=int, default=7424,
        help='Bind port (default: 7424; 1024 + 0x1A30 = "daecore" mnemonic).',
    )
    serve_p.add_argument(
        '--idle-timeout-sec', type=int, default=28800,
        help=(
            'Self-exit after this many seconds with no client requests. '
            'Set to 0 to disable. Default: 28800s = 8h. The auto-spawn '
            'launcher re-starts the daemon on the next client call, so '
            'idle shutdown is invisible to clients. '
            'Override precedence (highest to lowest): '
            'DAECORE_IDLE_TIMEOUT_SEC env > [daemon].idle_timeout_sec '
            'in daecore.toml > this flag.'
        ),
    )
    serve_p.add_argument(
        '--pidfile',
        help=(
            'Override pidfile location (default: $DAECORE_HOME/daemon.pid '
            'or ~/.daecore/daemon.pid). The pidfile records {pid, host, port, '
            'started_at, python_executable, config} so launchers can probe + '
            'verify before spawning.'
        ),
    )
    serve_p.add_argument(
        '--allow-remote', action='store_true',
        help=(
            'Allow --host outside localhost; unsafe — daemon has no auth/CSRF '
            'and exposes the full memory store + write surface. Use only on '
            'trusted dev networks for cross-machine experimentation.'
        ),
    )

    ui_p = sub.add_parser('ui', help='Open Daecore Cortex (localhost workbench) in the browser')
    ui_p.add_argument('--host', default='127.0.0.1', help='Bind host (default: 127.0.0.1)')
    ui_p.add_argument(
        '--allow-remote',
        action='store_true',
        help='Allow --host outside localhost; unsafe on untrusted networks because Cortex has no auth/CSRF',
    )
    ui_p.add_argument('--port', type=int, default=7423, help='Bind port (default: 7423)')
    ui_p.add_argument(
        '--demo',
        action='store_true',
        help=(
            'Seed a screenshot-grade queries.jsonl with 30 entries '
            'spread over 7d (deterministic; index required). '
            'For animation GIFs run live recalls instead.'
        ),
    )
    ui_p.add_argument('--no-open', action='store_true', help="Don't auto-open the browser")
    ui_p.add_argument(
        '--dev',
        action='store_true',
        help=(
            'Spawn the Vite frontend dev server (HMR) alongside the '
            'backend; both processes share lifetime — Ctrl+C kills the '
            'whole tree. Requires pnpm + a checkout of ui-source/. '
            'Browser opens to http://127.0.0.1:5173/ (proxies /api to backend).'
        ),
    )

    bgs_p = sub.add_parser(
        'bootstrap-golden-set',
        help='Interactive: pick H2 chunks from the index, ask user for surfacing questions',
    )
    bgs_p.add_argument('--target', type=int, default=30, help='Number of entries to bootstrap (default: 30)')
    bgs_p.add_argument('--output', help='Output JSONL path (default: ./eval/golden_set.jsonl)')
    bgs_p.add_argument(
        '--action', choices=['append', 'overwrite'],
        help='When the output exists: append (default) or overwrite. Else interactive prompt.',
    )
    bgs_p.add_argument('--seed', type=int, default=0, help='Sample-shuffle seed for reproducibility')
    bgs_p.add_argument(
        '--no-prompt', action='store_true',
        help='Non-interactive: assume append on existing file (otherwise asks).',
    )

    search_p = sub.add_parser('search', help='Ad-hoc retrieval query')
    search_p.add_argument('query')
    search_p.add_argument('--source', help='Restrict to one source by name')
    search_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    search_p.add_argument('--top-k', type=int, default=5)
    search_p.add_argument('--threshold', type=float, default=0.30)

    explain_p = sub.add_parser(
        'explain',
        help='Show retrieval provenance and evidence contract for a query',
    )
    explain_p.add_argument('query')
    explain_p.add_argument('--source', help='Restrict to one source by name')
    explain_p.add_argument('--pipeline', choices=['dense', 'hybrid'], default='hybrid')
    explain_p.add_argument('--top-k', type=int, default=5)
    explain_p.add_argument('--threshold', type=float, default=0.30)
    explain_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    remember_p = sub.add_parser(
        'remember',
        help='Write or reinforce generated working/short/long memory',
    )
    remember_p.add_argument('content')
    remember_p.add_argument('--tier', choices=['working', 'short', 'long'], default='short')
    remember_p.add_argument('--source', default='agent')
    remember_p.add_argument('--scope')
    remember_p.add_argument('--tag', action='append', default=[])
    remember_p.add_argument('--confidence', type=float, default=0.70)
    remember_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    brief_p = sub.add_parser(
        'brief',
        help='Build an agent memory brief and reinforce included memories',
    )
    brief_p.add_argument('query')
    brief_p.add_argument('--limit', type=int, default=8)
    brief_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')

    memory_p = sub.add_parser(
        'memory',
        help='Manage generated adaptive memory records',
    )
    memory_sub = memory_p.add_subparsers(dest='memory_cmd', required=True)

    memory_search_p = memory_sub.add_parser('search', help='Search generated memory')
    memory_search_p.add_argument('query')
    memory_search_p.add_argument('--tier', choices=['working', 'short', 'long'])
    memory_search_p.add_argument('--limit', type=int, default=10)
    memory_search_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_search_p.set_defaults(memory_func=cmd_memory_search)

    memory_activate_p = memory_sub.add_parser('activate', help='Reinforce or weaken memory')
    memory_activate_p.add_argument('id')
    memory_activate_p.add_argument(
        '--event',
        choices=['recalled', 'brief', 'used', 'validated', 'contradicted'],
        default='used',
    )
    memory_activate_p.add_argument('--reason')
    memory_activate_p.add_argument('--coactivate', action='append', default=[])
    memory_activate_p.set_defaults(memory_func=cmd_memory_activate)

    memory_decay_p = memory_sub.add_parser('decay', help='Preview or apply adaptive forgetting')
    memory_decay_p.add_argument('--apply', action='store_true')
    memory_decay_p.set_defaults(memory_func=cmd_memory_decay)

    memory_resolve_p = memory_sub.add_parser(
        'resolve-conflicts',
        help='Auto-resolve generated-memory conflicts',
    )
    memory_resolve_p.add_argument('--apply', action='store_true')
    memory_resolve_p.set_defaults(memory_func=cmd_memory_resolve)

    memory_conflicts_p = memory_sub.add_parser(
        'conflicts',
        help='Emit generated-memory conflict packets for primary-agent reasoning',
    )
    memory_conflicts_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_conflicts_p.set_defaults(memory_func=cmd_memory_conflicts)

    memory_apply_resolution_p = memory_sub.add_parser(
        'apply-resolution',
        help='Apply a primary-agent conflict-resolution decision JSON file',
    )
    memory_apply_resolution_p.add_argument('--decision', required=True, help='Path to decision JSON')
    memory_apply_resolution_p.add_argument('--min-confidence', type=float, default=0.70)
    memory_apply_resolution_p.set_defaults(memory_func=cmd_memory_apply_resolution)

    memory_synth_p = memory_sub.add_parser('synthesize', help='Create coactivation synthesis candidates')
    memory_synth_p.add_argument('--threshold', type=int, default=2)
    memory_synth_p.add_argument('--apply', action='store_true')
    memory_synth_p.set_defaults(memory_func=cmd_memory_synthesize)

    memory_budget_p = memory_sub.add_parser('budget', help='Report memory size and active cap pressure')
    memory_budget_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_budget_p.set_defaults(memory_func=cmd_memory_budget)

    memory_graph_p = memory_sub.add_parser('graph', help='Report durable coactivation edges and clusters')
    memory_graph_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_graph_p.set_defaults(memory_func=cmd_memory_graph)

    memory_compact_p = memory_sub.add_parser('compact', help='Dry-run or apply generated-memory compaction')
    memory_compact_p.add_argument('--apply', action='store_true')
    memory_compact_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_compact_p.set_defaults(memory_func=cmd_memory_compact)

    memory_bootstrap_p = memory_sub.add_parser(
        'bootstrap-golden',
        help='Derive a starter generated-memory golden set from current memories',
    )
    memory_bootstrap_p.add_argument('--output', help='Output JSONL path (default: ./eval/memory_golden.jsonl)')
    memory_bootstrap_p.add_argument('--target-per-type', type=int, default=12)
    memory_bootstrap_p.add_argument('--force', action='store_true', help='Overwrite an existing output file')
    memory_bootstrap_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    memory_bootstrap_p.set_defaults(memory_func=cmd_memory_bootstrap_golden)

    memory_eval_p = memory_sub.add_parser('eval', help='Evaluate generated-memory retrieval')
    memory_eval_p.add_argument('--golden', required=True, help='Path to memory golden JSONL')
    memory_eval_p.add_argument('--min-recall-at-k', type=float, default=1.0)
    memory_eval_p.add_argument('--max-forbidden-hit-rate', type=float, default=0.0)
    memory_eval_p.add_argument('--max-stale-hit-rate', type=float, default=0.0)
    memory_eval_p.add_argument('--max-overload-hit-rate', type=float)
    memory_eval_p.add_argument('--max-candidate-hit-rate', type=float)
    memory_eval_p.set_defaults(memory_func=cmd_memory_eval)

    memory_eval_context_p = memory_sub.add_parser(
        'eval-context',
        help='Evaluate saved prepare_agent_context JSON bundles against context-composition cases',
    )
    memory_eval_context_p.add_argument('--golden', required=True, help='Path to memory/context golden JSONL')
    memory_eval_context_p.add_argument('--bundle', required=True, help='Path to prepare_agent_context JSON output')
    memory_eval_context_p.add_argument('--case-id', help='Case id for a single bundle JSON file')
    memory_eval_context_p.set_defaults(memory_func=cmd_memory_eval_context)

    memory_capture_context_p = memory_sub.add_parser(
        'capture-context',
        help='Capture live prepare_agent_context JSON bundles for context-composition eval',
    )
    memory_capture_context_p.add_argument('--golden', required=True, help='Path to memory/context golden JSONL')
    memory_capture_context_p.add_argument('--output', help='Write captured bundle payload to this path')
    memory_capture_context_p.add_argument('--max-per-source', type=int, default=4)
    memory_capture_context_p.add_argument('--max-memory', type=int, default=6)
    memory_capture_context_p.add_argument('--threshold', type=float, default=0.20)
    memory_capture_context_p.add_argument('--include-candidates', action='store_true')
    memory_capture_context_p.set_defaults(memory_func=cmd_memory_capture_context)

    memory_baseline_p = memory_sub.add_parser(
        'baseline',
        help='Write a pre-training generated-memory eval baseline report',
    )
    memory_baseline_p.add_argument('--golden', required=True, help='Path to memory golden JSONL')
    memory_baseline_p.add_argument('--output', help='Write baseline JSON to this path instead of stdout')
    memory_baseline_p.add_argument('--strict', action='store_true', help='Exit non-zero when eval gates fail')
    memory_baseline_p.add_argument('--min-training-examples', type=int, default=20)
    memory_baseline_p.add_argument('--min-recall-at-k', type=float, default=1.0)
    memory_baseline_p.add_argument('--max-forbidden-hit-rate', type=float, default=0.0)
    memory_baseline_p.add_argument('--max-stale-hit-rate', type=float, default=0.0)
    memory_baseline_p.add_argument('--max-overload-hit-rate', type=float)
    memory_baseline_p.add_argument('--max-candidate-hit-rate', type=float)
    memory_baseline_p.set_defaults(memory_func=cmd_memory_baseline)

    memory_train_p = memory_sub.add_parser(
        'export-training',
        help='Export memory lifecycle labels for future retriever/reranker tuning',
    )
    memory_train_p.add_argument('--output', help='Write output to this path instead of stdout')
    memory_train_p.add_argument('--dataset', action='store_true', help='Write a JSON dataset with manifest and splits')
    memory_train_p.add_argument('--split-seed', type=int, default=0)
    memory_train_p.add_argument('--validation-fraction', type=float, default=0.20)
    memory_train_p.add_argument('--holdout-fraction', type=float, default=0.20)
    memory_train_p.set_defaults(memory_func=cmd_memory_export_training)

    maintain_p = sub.add_parser(
        'maintain',
        help='Agent-facing memory maintenance report; safe writes require --apply-safe',
    )
    maintain_p.add_argument('--format', choices=['markdown', 'json'], default='markdown')
    maintain_p.add_argument(
        '--apply-safe',
        action='store_true',
        help='Write generated maintenance artifacts only; never edits source docs',
    )
    maintain_p.add_argument(
        '--candidate-limit',
        type=int,
        default=20,
        help='Max golden-set candidates to append when --apply-safe is used',
    )
    maintain_p.add_argument(
        '--query-limit',
        type=int,
        default=500,
        help='Recent query-log entries to inspect for usage-driven maintenance',
    )
    maintain_p.add_argument(
        '--candidate-stale-days',
        type=int,
        default=30,
        help='Expire candidate rows older than this when confidence is low',
    )
    maintain_p.add_argument(
        '--candidate-min-keep-confidence',
        type=float,
        default=0.5,
        help='Keep repeated candidates at or above this confidence',
    )
    maintain_p.add_argument(
        '--candidate-hygiene-limit',
        type=int,
        default=5000,
        help='Max eval-candidate rows to inspect for hygiene',
    )
    maintain_p.add_argument(
        '--fail-on-error',
        action='store_true',
        help='Exit 2 when report contains error-severity issues',
    )

    train_p = sub.add_parser(
        'train',
        help='Fine-tune an embedder LoRA against your golden set (~8 min on a consumer GPU)',
    )
    train_p.add_argument('--golden', help='Path to golden_set.jsonl (default: ./eval/golden_set.jsonl)')
    train_p.add_argument('--output', help='Output ONNX bundle dir (default: ./models/<repo>-lora)')
    train_p.add_argument('--base-model', default='BAAI/bge-base-en-v1.5')
    train_p.add_argument('--epochs', type=int, default=5)
    train_p.add_argument('--batch-size', type=int, default=32)
    train_p.add_argument('--lr', type=float, default=2e-4)
    train_p.add_argument('--lora-r', type=int, default=16)
    train_p.add_argument('--lora-alpha', type=int, default=32)
    train_p.add_argument('--lora-dropout', type=float, default=0.1)
    train_p.add_argument('--hard-negatives', type=int, default=7)
    train_p.add_argument('--no-cuda', action='store_true', help='Force CPU even if GPU is available')

    eval_p = sub.add_parser(
        'eval',
        help='Score retrieval quality against a golden set (recall@k, MRR, nDCG, bootstrap CIs)',
    )
    eval_p.add_argument(
        '--golden', required=True,
        help='Path to golden_set.jsonl (see docs/building-a-golden-set.md)',
    )
    eval_p.add_argument(
        '--output',
        help='Write results to this path (default: stdout)',
    )
    eval_p.add_argument(
        '--pipeline',
        choices=['dense', 'hybrid', 'hybrid_rerank'],
        default='hybrid_rerank',
        help='Retrieval pipeline (default: hybrid_rerank for eval comparison; runtime recall defaults to hybrid unless DAECORE_RERANK_MODE is set)',
    )
    eval_p.add_argument(
        '--k', default='5,10',
        help='Comma-separated k values for recall/hit/MRR/nDCG/covers_all (default: 5,10)',
    )
    eval_p.add_argument(
        '--bootstrap-iters', type=int, default=10000,
        help='Bootstrap resample count (default: 10000)',
    )
    eval_p.add_argument(
        '--seed', type=int, default=0,
        help='Bootstrap RNG seed (default: 0; use the same seed for byte-identical CI bounds)',
    )
    eval_p.add_argument(
        '--format', choices=['json', 'markdown'], default='json',
        help='Output format (default: json — schema_version=1, additive going forward)',
    )
    eval_p.add_argument(
        '--unresolved',
        choices=['skip', 'fail'],
        default='fail',
        help=(
            'How to score expected substrings that do not resolve in the index: '
            'fail counts them as misses (the honest measurement — included in '
            'recall denominator); skip omits those entries from metrics. '
            '(default: fail)'
        ),
    )

    pull_p = sub.add_parser(
        'pull',
        help='Fetch + verify a LoRA bundle from a GitHub Release',
    )
    pull_p.add_argument(
        'ref',
        help='Bundle reference: <namespace>/<name>[@<tag>] (tag defaults to "latest")',
    )
    pull_p.add_argument(
        '--cache',
        help='Cache root (default: $DAECORE_BUNDLE_CACHE or ~/.cache/daecore/bundles)',
    )
    pull_p.add_argument(
        '--force', action='store_true',
        help='Re-download even if an installed copy already verifies',
    )

    publish_p = sub.add_parser(
        'publish',
        help='Publisher-only: stamp manifest.json into a bundle dir, gated on lift',
    )
    publish_p.add_argument(
        'bundle_dir',
        help='Path to the directory containing model.onnx + tokenizer files',
    )
    publish_p.add_argument(
        '--name', required=True,
        help='Bundle id (<namespace>/<name>; e.g. tuan-hg/bge-base-eng-v1)',
    )
    publish_p.add_argument(
        '--base-model', required=True,
        help='Base model id the LoRA was fine-tuned against (e.g. BAAI/bge-base-en-v1.5)',
    )
    publish_p.add_argument(
        '--embed-dim', type=int, required=True,
        help='Output embedding dimension (e.g. 768 for bge-base)',
    )
    publish_p.add_argument(
        '--eval-json', required=True,
        help='Path to daecore eval JSON for THIS LoRA (held-out split)',
    )
    publish_p.add_argument(
        '--base-eval-json', required=True,
        help='Path to daecore eval JSON for the base model (same golden set, same split)',
    )
    publish_p.add_argument(
        '--lift-gate', type=float, default=3.0,
        help='Refuse to publish if recall@k lift over base is below this many percentage points (default: 3.0)',
    )
    publish_p.add_argument(
        '--lift-gate-k', type=int, default=10,
        help='k for the lift-gate metric (default: 10)',
    )
    publish_p.add_argument(
        '--golden',
        help='Path to the golden_set.jsonl used in training (hashed for reproducibility)',
    )
    publish_p.add_argument(
        '--lora',
        help='LoRA hyperparam JSON (e.g. \'{"r":16,"alpha":32,"dropout":0.1,"epochs":5}\')',
    )
    publish_p.add_argument(
        '--training',
        help='Training metadata JSON (e.g. \'{"queries":187,"triples":1309,"hard_negatives_per_query":7}\')',
    )
    publish_p.add_argument(
        '--corpus',
        help='Corpus provenance JSON (e.g. \'{"url":"https://...","sha256":"...","license":"Apache-2.0"}\')',
    )

    args = parser.parse_args()
    handler = {
        'init': cmd_init,
        'refresh': cmd_refresh,
        'search': cmd_search,
        'stats': cmd_stats,
        'warm': cmd_warm,
        'setup': cmd_setup,
        'install': cmd_install,
        'uninstall': cmd_uninstall,
        'disable': cmd_disable,
        'enable': cmd_enable,
        'version': cmd_version,
        'update': cmd_update,
        'status': cmd_status,
        'doctor': cmd_doctor,
        'serve': cmd_serve,
        'ui': cmd_ui,
        'bootstrap-golden-set': cmd_bootstrap_golden_set,
        'train': cmd_train,
        'eval': cmd_evaluate,
        'explain': cmd_explain,
        'remember': cmd_remember,
        'brief': cmd_brief,
        'memory': cmd_memory,
        'maintain': cmd_maintain,
        'pull': cmd_pull,
        'publish': cmd_publish,
    }[args.cmd]
    sys.exit(handler(args))


if __name__ == '__main__':
    main()
