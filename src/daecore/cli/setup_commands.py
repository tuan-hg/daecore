"""Setup, install, and uninstall CLI commands.

Daecore no longer emits a `daecore.toml`: indexing is driven by pure convention
discovery (the corpus-admission cascade) and the workspace registry. A
`daecore.toml` is an OPTIONAL power-user override -- still read first by the
indexer when present, never written by install. The user-facing `init` verb and
its autodetect-scaffold helpers were removed accordingly.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term

_MCP_JSON_SNIPPET = '''\
{
  "mcpServers": {
    "daecore": {
      "command": "daecore-mcp"
    }
  }
}'''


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


_UNINSTALL_STATUS = {
    'removed': 'ok',
    'noop': 'info',
    'skip': 'skip',
    'error': 'fail',
}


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
            term.summary('aborted', ok=False, stream=sys.stdout)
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
    subtitle = 'dry-run' if dry_run else None
    term.header('daecore uninstall', subtitle, stream=sys.stdout)
    counts = {'removed': 0, 'noop': 0, 'skip': 0, 'error': 0}
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        status = _UNINSTALL_STATUS.get(r.status, 'info')
        term.step(
            status, f'{r.status}  {r.item.target_path}',
            detail=(r.detail or r.item.rationale), stream=sys.stdout,
        )
    counts_detail = (
        f'removed={counts["removed"]} noop={counts["noop"]} '
        f'skip={counts["skip"]} error={counts["error"]}'
    )
    term.summary(counts_detail, ok=(counts['error'] == 0), stream=sys.stdout)
    if not dry_run and counts['error'] == 0:
        if purge_memory:
            note = 'Daecore uninstalled. Run `daecore install` to re-bootstrap.'
        else:
            note = (
                'Daecore uninstalled (memory store preserved). '
                'Run `daecore install` to re-bootstrap with prior memory state.'
            )
        print(term.style('  ' + note, 'dim', stream=sys.stdout))
    return 1 if counts['error'] else 0
