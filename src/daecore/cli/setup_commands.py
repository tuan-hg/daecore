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
    'warn': 'warn',
    'error': 'fail',
}

_RUNTIME_STATE_LABEL = {
    'removed': 'removed',
    'noop': 'already absent',
    'warn': 'partially removed -- see warning above',
}


def _remove_runtime_root(runtime_root: Path, *, dry_run: bool):
    """Remove `~/.daecore/runtime/` -- every side-by-side venv plus the
    `current`/`current.rollback` pointers.

    On Windows the CURRENTLY-RUNNING process may itself be executing out of
    a runtime venv (`daecore uninstall` invoked via `runtime/current` rather
    than the pipx seed venv); the busy interpreter file cannot be unlinked
    while this process holds it open. Removal is best-effort and never
    raises for that case -- whatever survives is reported back as a `warn`
    status with a hint to finish via `pipx uninstall daecore`, so the rest
    of uninstall still completes instead of crashing.
    """
    from daecore.setup.uninstall import UninstallItem, UninstallReport

    item = UninstallItem(
        target_path=runtime_root,
        kind='remove-runtime-root',
        rationale='Side-by-side runtime venvs (daecore-<version>/, current, current.rollback)',
    )
    if not runtime_root.exists():
        return UninstallReport(item=item, status='noop', detail=f'{runtime_root} absent')
    if dry_run:
        return UninstallReport(
            item=item, status='removed', detail=f'dry-run: would remove {runtime_root}',
        )
    from daecore.daemon.auto_update import _safe_remove_tree
    _safe_remove_tree(runtime_root)
    if not runtime_root.exists():
        return UninstallReport(item=item, status='removed', detail=f'removed {runtime_root}')
    return UninstallReport(
        item=item, status='warn',
        detail=(
            f'{runtime_root} partially removed -- a runtime venv is still in use '
            '(likely the one this process is running from). Run `pipx uninstall '
            'daecore` to finish removing the seed venv, then delete any remaining '
            '`daecore-*` folders under it by hand if needed.'
        ),
    )


def cmd_uninstall(args):
    """Remove Daecore-owned setup artifacts and the side-by-side runtime;
    preserve memory by default.

    See `daecore.setup.uninstall` for the sentinel-preserving host-wiring
    contract. Beyond host wiring, uninstall also stops the running daemon
    (so it releases any handle it holds inside the runtime tree) and removes
    `~/.daecore/runtime/` -- the side-by-side venvs plus the `current`/
    `current.rollback` pointers. The encrypted memory store, the index, and
    the rest of `~/.daecore/` survive by default, so a later `daecore
    install` resumes from prior state. `--purge` is the destructive
    full-wipe opt-in: it additionally deletes the whole `~/.daecore/` home
    after a typed confirmation, unless `--yes` is passed. `daecore.toml` and
    consumer chain dispatchers are never touched.
    """
    from daecore.cli import exit_codes
    from daecore.cli.update_commands import _stop_daemon
    from daecore.daemon import auto_update
    from daecore.paths import home as daecore_home
    from daecore.setup.uninstall import (
        UninstallItem,
        UninstallReport,
        apply_uninstall,
        build_uninstall_plan,
        purge_memory_dir,
    )

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'all')
    dry_run = bool(getattr(args, 'dry_run', False))
    purge = bool(getattr(args, 'purge', False))
    skip_confirm = bool(getattr(args, 'yes', False))

    items = build_uninstall_plan(project_root, scope=scope)

    # Confirmation gate. `--purge` is irreversible (wipes the whole Daecore
    # home) and earns a typed confirmation instead of a plain y/N; the
    # ordinary uninstall (wiring + runtime, memory preserved) keeps the
    # lighter y/N gate it already had. `--yes` skips either gate.
    if not dry_run and not skip_confirm:
        if purge:
            home_path = daecore_home()
            try:
                confirmed = term.typed_confirm(
                    f'daecore uninstall --purge will PERMANENTLY delete {home_path} '
                    '-- the encrypted memory store, the index, and all runtime data. '
                    'This cannot be undone.',
                    'PURGE',
                    stream=sys.stderr,
                )
            except RuntimeError as exc:
                print(f'ERROR: {exc}', file=sys.stderr)
                print(
                    'daecore uninstall: pass --yes to purge on a non-interactive stream.',
                    file=sys.stderr,
                )
                return exit_codes.FAILED
            if not confirmed:
                term.summary('aborted', ok=False, stream=sys.stdout)
                return exit_codes.FAILED
        else:
            prompt = (
                'daecore uninstall will remove the Daecore-owned setup surface '
                f'(scope={scope}) and the side-by-side runtime. '
                '(Memory store at `~/.daecore/` will be preserved.) '
                'Proceed? [y/N] '
            )
            try:
                answer = input(prompt)
            except EOFError:
                answer = ''
            if answer.strip().lower() not in ('y', 'yes'):
                term.summary('aborted', ok=False, stream=sys.stdout)
                return exit_codes.FAILED

    term.header('daecore uninstall', 'dry-run' if dry_run else None, stream=sys.stdout)

    # 1. Stop the running daemon first so it releases any handle it holds
    #    inside the runtime tree before removal is attempted.
    if dry_run:
        term.step('skip', 'stop daemon', detail='dry-run', stream=sys.stdout)
    else:
        stopped = _stop_daemon()
        term.step(
            'ok' if stopped else 'skip', 'stop daemon',
            detail=None if stopped else 'not running', stream=sys.stdout,
        )

    # 2. Host-config scope cleanup — the existing sentinel-preserving contract.
    reports = apply_uninstall(items, dry_run=dry_run)

    # 3. Runtime-root removal — every side-by-side venv plus the pointers.
    #    Global regardless of --scope (the runtime tree is not scoped).
    runtime_root = auto_update.default_runtime_root()
    runtime_report = _remove_runtime_root(runtime_root, dry_run=dry_run)
    reports.append(runtime_report)

    # 4. `--purge`: destructive full wipe of the Daecore home, gated above.
    purge_status: str | None = None
    if purge:
        try:
            purge_status, purge_detail = purge_memory_dir(dry_run=dry_run)
        except OSError as exc:
            purge_status, purge_detail = 'error', (
                f'{type(exc).__name__}: {exc} -- a file is still in use (likely the '
                'running interpreter); run `pipx uninstall daecore` first, then retry '
                '`daecore uninstall --purge --yes`'
            )
        reports.append(UninstallReport(
            item=UninstallItem(
                target_path=daecore_home(),
                kind='purge-memory-dir',
                rationale='Daecore runtime data directory (memory, index, config)',
            ),
            status=purge_status,
            detail=purge_detail,
        ))

    # Render each item, then a keep-data receipt so the operator knows
    # exactly what's gone and what survived.
    counts = {'removed': 0, 'noop': 0, 'skip': 0, 'warn': 0, 'error': 0}
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        status = _UNINSTALL_STATUS.get(r.status, 'info')
        term.step(
            status, f'{r.status}  {r.item.target_path}',
            detail=(r.detail or r.item.rationale), stream=sys.stdout,
        )
    counts_detail = (
        f'removed={counts["removed"]} noop={counts["noop"]} '
        f'skip={counts["skip"]} warn={counts["warn"]} error={counts["error"]}'
    )

    if purge:
        if purge_status == 'removed':
            memory_state = purge_detail
        elif purge_status == 'noop':
            memory_state = 'already absent'
        else:  # 'error'
            memory_state = 'partially removed -- see warning above'
    else:
        memory_state = 'preserved'
    term.panel('uninstall receipt', [
        ('host wiring', counts_detail),
        ('runtime', _RUNTIME_STATE_LABEL.get(runtime_report.status, runtime_report.status)),
        ('daecore home (memory, index, config)', memory_state),
    ], stream=sys.stdout)

    term.summary(counts_detail, ok=(counts['error'] == 0), stream=sys.stdout)
    if not dry_run and counts['error'] == 0:
        if purge:
            note = 'Daecore uninstalled and purged. Run `daecore install` for a fresh bootstrap.'
        else:
            note = (
                'Daecore uninstalled (memory store preserved). '
                'Run `daecore install` to re-bootstrap with prior memory state.'
            )
        print(term.style('  ' + note, 'dim', stream=sys.stdout))
    return exit_codes.FAILED if counts['error'] else exit_codes.OK
