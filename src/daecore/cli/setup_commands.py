"""Setup, install, uninstall, and init CLI commands."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.setup.canonical_paths import load_canonical_source_paths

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
_CANONICAL_SOURCE_PATHS = load_canonical_source_paths()
_AI_CANDIDATE_DIRS = _CANONICAL_SOURCE_PATHS.candidate_dirs
_AI_CANDIDATE_FILES = _CANONICAL_SOURCE_PATHS.candidate_files


def _count_markdown_files(repo_root: Path) -> tuple[int, list[str]]:
    """Return (count, sample-of-up-to-10-paths) for the persona heuristic."""
    paths: set[Path] = set()
    for cd in _AI_CANDIDATE_DIRS:
        d = repo_root / cd
        if d.is_dir():
            for path in d.rglob('*'):
                if not path.is_file():
                    continue
                rel = path.relative_to(repo_root).as_posix()
                if _CANONICAL_SOURCE_PATHS.allows(rel):
                    paths.add(path)
    for cf in _AI_CANDIDATE_FILES:
        f = repo_root / cf
        if f.is_file() and _CANONICAL_SOURCE_PATHS.allows(cf):
            paths.add(f)
    ordered = sorted(paths, key=lambda p: p.relative_to(repo_root).as_posix())
    sample = [p.relative_to(repo_root).as_posix() for p in ordered[:10]]
    return len(ordered), sample


def _ask_yes_no(prompt: str, default: bool, no_prompt: bool) -> bool:
    if no_prompt:
        return default
    suffix = '[Y/n]' if default else '[y/N]'
    raw = input(f"{prompt} {suffix} ").strip().lower()
    if not raw:
        return default
    return raw in ('y', 'yes')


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
        from daecore.setup.init_flows import run_scaffold_flow
        return run_scaffold_flow(
            target_dir,
            no_prompt=bool(getattr(args, 'no_prompt', False)),
            force=bool(getattr(args, 'force', False)),
        )

    # Always print the discovery report; inferred changes must be visible.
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


def _delegated_subcommand_from_argv(argv: list[str]) -> tuple[str, str | None] | None:
    """Return delegated setup/install command and global config, if present.

    `setup` and `install` own their parser surfaces. The top-level CLI still
    accepts `--config`, so `daecore --config X setup ...` must forward X to the
    delegated parser instead of letting the empty top-level subparser reject the
    setup/install-specific flags.
    """
    config_path: str | None = None
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in {'setup', 'install'}:
            return token, config_path
        if token == '--config':
            if i + 1 >= len(argv):
                return None
            config_path = argv[i + 1]
            i += 2
            continue
        if token.startswith('--config='):
            config_path = token.split('=', 1)[1]
            i += 1
            continue
        if token.startswith('-'):
            return None
        return None
    return None


def _delegated_argv(subcommand: str, args) -> list[str]:
    """Build argv for a delegated parser, preserving top-level --config."""
    try:
        idx = sys.argv.index(subcommand)
    except ValueError:
        argv = []
    else:
        argv = list(sys.argv[idx + 1:])
        if argv and argv[0] == '--':
            argv = argv[1:]
    config_path = getattr(args, 'config', None) if args is not None else None
    has_subcommand_config = (
        '--config' in argv
        or any(part.startswith('--config=') for part in argv)
    )
    if config_path and not has_subcommand_config:
        argv = ['--config', str(config_path), *argv]
    return argv


def cmd_setup(args):
    """Delegate to `daecore.setup.cli` so the host-wiring CLI lives in its own module."""
    from daecore.setup.cli import main as setup_main
    return setup_main(_delegated_argv('setup', args))


def cmd_install(args):
    """Delegate to `daecore.setup.install` — one-shot bootstrap of the whole flow."""
    from daecore.setup.install import main as install_main
    return install_main(_delegated_argv('install', args))


def cmd_uninstall(args):
    """Remove Daecore-owned setup artifacts; preserve memory store by default.

    See `daecore.setup.uninstall` for the full sentinel-preserving uninstall contract.
    Memory store stays untouched unless `--purge-memory` is passed.
    Consumer chain dispatchers and `daecore.toml` are never touched.
    """
    from daecore.setup.uninstall import (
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
        from daecore.paths import home as _daecore_home
        from daecore.setup.uninstall import UninstallItem as _UI
        from daecore.setup.uninstall import UninstallReport as _UR
        synthetic = _UI(
            target_path=_daecore_home(),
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
