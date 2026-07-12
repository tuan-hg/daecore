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


def _confirm_uninstall(*, purge: bool, home_path: Path, scope: str):
    """Interactive gate for `daecore uninstall`; return an exit code to abort
    or None to proceed. Both paths are destructive now — the default removes
    the whole system and keeps only the decryptable memory bundle; `--purge`
    additionally destroys that bundle plus the OS-keychain entries."""
    from daecore.cli import exit_codes

    if purge:
        try:
            confirmed = term.typed_confirm(
                f'daecore uninstall --purge will PERMANENTLY delete the entire Daecore '
                f'home {home_path} INCLUDING the encrypted memory store and its keys, and '
                'remove this home\'s OS-keychain entries. Nothing of this home survives; '
                'a legacy shared keychain entry, if present, is retained and reported. '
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
        return None

    if scope != 'all':
        # A scoped run unwires host integration only — the system and memory
        # data stay. Say exactly that; the full-removal prompt below would
        # claim a destruction this run does not perform.
        prompt = (
            f'daecore uninstall will unwire Daecore host integration '
            f'(scope={scope}) — the sentinel-owned hooks and config blocks for '
            'that scope. The Daecore system and memory data stay installed. '
            'Proceed? [y/N] '
        )
    else:
        prompt = (
            f'daecore uninstall will remove the entire Daecore system (scope={scope}) — host '
            'wiring, the side-by-side runtime, the index, model caches, config/registry, and '
            'backups — keeping ONLY the encrypted memory bundle for a later `daecore install` '
            'to adopt. Proceed? [y/N] '
        )
    try:
        answer = input(prompt)
    except EOFError:
        answer = ''
    if answer.strip().lower() not in ('y', 'yes'):
        term.summary('aborted', ok=False, stream=sys.stdout)
        return exit_codes.FAILED
    return None


def cmd_uninstall(args):
    """Remove the entire Daecore system, preserving only the orphaned memory bundle.

    Default: stops the daemon, unwires host integration, and reduces
    `~/.daecore/` to the *orphaned memory bundle* — the encrypted store(s), the
    sealed-key material (`.keystore/`), and an `orphaned.json` manifest —
    removing everything else (the side-by-side runtime, index, model caches,
    config/registry, backups, and the Archon meta store). The OS keychain is
    left intact so the bundle stays decryptable, and a later `daecore install`
    auto-adopts it. `--purge` additionally deletes the bundle and this home's
    keychain entries — nothing of this home survives; a legacy shared keychain
    entry, if present, is retained and reported. `daecore.toml` and consumer chain dispatchers
    are never touched. The running interpreter cannot delete its own venv on
    Windows, so the receipt ends with the one manual `pipx uninstall` step.
    """
    from daecore.cli import exit_codes
    from daecore.cli.update_commands import _stop_daemon
    from daecore.daemon import auto_update
    from daecore.paths import effective_home, home, paths_equal
    from daecore.security.keychain_common import (
        delete_all_keys,
        keychain_backend_available,
        legacy_entries_present,
    )
    from daecore.setup.uninstall import (
        apply_uninstall,
        build_uninstall_plan,
        count_bundle_records,
        reduce_home_to_bundle,
        remove_bundle,
        remove_home_root,
        write_orphaned_manifest,
    )

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'all')
    dry_run = bool(getattr(args, 'dry_run', False))
    purge = bool(getattr(args, 'purge', False))
    skip_confirm = bool(getattr(args, 'yes', False))
    # Two homes, modeled separately. `system_home` is the Daecore SYSTEM dir
    # (`paths.home()`) — runtime, index, model caches, config/registry,
    # backups, `.keystore/`, and the orphaned manifest all live there, and it
    # is the ONLY tree this command ever reduces or rmtree's wholesale.
    # `store_home` is `effective_home()` — the store's ACTUAL parent, which
    # `DAECORE_MEMORY_HOME` can relocate away from system_home. Conflating the
    # two used to route every destructive action at whichever one
    # effective_home() picked; when they differ, that swept the WRONG tree (an
    # external store's unrelated siblings) while the real system stayed fully
    # installed and undetected. Reduce, the final home rmtree, and the
    # manifest all act on system_home only; store_home is used to count the
    # real store and, on --purge, to remove its bytes precisely (never via a
    # whole-tree rmtree of its parent). In the common no-override install the
    # two are identical, so nothing changes there.
    system_home = home()
    store_home = effective_home()
    store_relocated = not paths_equal(store_home, system_home)

    # Scope semantics: a scoped run (`--scope user|project`) unwires that
    # scope's host integration ONLY. System removal — daemon stop, home
    # reduction, bundle/manifest, purge — happens exclusively at the full
    # scope; the global home serves every workspace, so a project-scoped
    # command must never touch it.
    system_removal = scope == 'all'
    if purge and not system_removal:
        print(
            'ERROR: --purge removes the entire system; it cannot be combined '
            'with --scope user/project. Run a full `daecore uninstall --purge`.',
            file=sys.stderr,
        )
        return exit_codes.USAGE

    items = build_uninstall_plan(project_root, scope=scope)

    # Confirmation gate (see _confirm_uninstall — the prompt states exactly
    # what this scope will and will not remove).
    if not dry_run and not skip_confirm:
        rc = _confirm_uninstall(purge=purge, home_path=system_home, scope=scope)
        if rc is not None:
            return rc

    term.header(
        'daecore uninstall',
        'dry-run' if dry_run else (
            'purge' if purge else (None if system_removal else f'scope={scope}')
        ),
        stream=sys.stdout,
    )

    # Purge preflight: the keychain backend must be reachable BEFORE anything
    # is destroyed. Discovering it afterwards would strand credential entries
    # with the bundle already gone — aborting up front leaves a coherent
    # retry. keyring is a hard dependency, so unavailability means a broken
    # install, not a supported configuration.
    if purge and not dry_run and not keychain_backend_available():
        term.step(
            'fail', 'keychain',
            detail=(
                'keychain backend not usable — cannot verify or remove '
                'credential entries, so `--purge` cannot guarantee nothing '
                'survives. This means EITHER the `keyring` package is missing OR '
                'the platform has no working keychain backend (e.g. a headless '
                'host with no Secret Service). Nothing was removed. Enable/repair '
                'a keychain backend and retry, or remove the home directory '
                'manually once you have confirmed no credentials remain.'
            ),
            stream=sys.stdout,
        )
        term.summary('aborted', ok=False, stream=sys.stdout)
        return exit_codes.FAILED

    # 1. Stop the daemon so it releases any handle inside the home tree —
    #    only the full uninstall touches the home, so a scoped run leaves the
    #    daemon alone.
    if system_removal:
        if dry_run:
            term.step('skip', 'stop daemon', detail='dry-run', stream=sys.stdout)
        else:
            stopped = _stop_daemon()
            term.step(
                'ok' if stopped else 'skip', 'stop daemon',
                detail=None if stopped else 'not running', stream=sys.stdout,
            )

    # 2. Record count for the manifest + receipt — best-effort, taken AFTER the
    #    daemon is stopped (handle released) and closed before the reduce runs.
    #    Counted at store_home: a relocated store lives there, not necessarily
    #    under system_home, and counting at the wrong one silently reads zero.
    record_count = (
        None if (dry_run or not system_removal) else count_bundle_records(store_home)
    )

    # 3. Host-config scope cleanup — the sentinel-preserving contract.
    host_reports = apply_uninstall(items, dry_run=dry_run)

    # 4. Reduce the SYSTEM home to the bundle (full scope only); `runtime/` is
    #    routed through the busy-interpreter-tolerant remover so the running
    #    Windows venv can't crash the sweep. Never store_home: reduce sweeps
    #    every unrecognised entry, which is correct for the Daecore system
    #    tree but would be a blast-radius disaster against an external
    #    directory that merely happens to hold a relocated store.
    system_reports = [] if not system_removal else reduce_home_to_bundle(
        system_home, dry_run=dry_run,
        remove_runtime=lambda p: _remove_runtime_root(p, dry_run=dry_run),
    )
    # A refused reduction (blast-radius guard: dangerous root / no ownership
    # marker) means the directory was NOT treated as a Daecore home — no
    # manifest may be written into it and no bundle rows may be claimed.
    reduction_refused = any(
        r.item.kind == 'refuse-home-reduction' for r in system_reports
    )

    # 5. `--purge` deletes this home's keychain entries + bundle; the default
    #    writes the manifest LAST so the reduce pass can never eat it. A legacy
    #    shared keychain entry, if present, is retained and reported. A refused
    #    reduction stops the purge extras too — remove_home_root would
    #    otherwise rmtree the very directory the guard just protected.
    keychain_outcomes: dict[str, str] = {}
    legacy_keychain_entries: dict[str, bool] = {}
    keychain_failed = False
    manifest_ok = True
    manifest_detail = ''
    store_reports: list = []
    if purge and not reduction_refused:
        # Delete the keychain material FIRST — before the on-disk bundle. A
        # backend that fails at call time (despite the preflight) then leaves
        # the bundle intact and the run recoverable, rather than stranding
        # credential entries with the store already gone. On a keychain failure
        # the destructive half is SKIPPED entirely so nothing is stranded.
        if not dry_run:
            keychain_outcomes = delete_all_keys()
            legacy_keychain_entries = legacy_entries_present()
            keychain_failed = any(
                s in ('failed', 'backend-unavailable')
                for s in keychain_outcomes.values()
            )
        if not keychain_failed:
            system_reports.extend(remove_bundle(system_home, dry_run=dry_run))
            if store_relocated:
                # The store's bytes live outside system_home — purge them too,
                # PRECISELY: store_only=True restricts remove_bundle to the
                # recognised store dirs ONLY at this external target — it
                # never appends or removes a `.keystore` or `orphaned.json`
                # there. Daecore's REAL keystore + manifest live at
                # system_home (purged above); a `.keystore` dir or
                # `orphaned.json` sitting beside an external store parent may
                # be the operator's own unrelated data, so an unrelated
                # sibling living next to a relocated store survives untouched.
                store_reports = remove_bundle(store_home, dry_run=dry_run, store_only=True)
            # Final wipe so nothing of this home survives. A legacy shared
            # keychain entry, if present, is retained and reported. This runs
            # AFTER remove_bundle so the store + sealed key are already gone
            # even if a busy runtime remnant blocks this last rmtree. Never
            # store_home: an external store's parent is never rmtree'd, only
            # surgically purged above.
            system_reports.append(remove_home_root(system_home, dry_run=dry_run))
    elif system_removal and not reduction_refused:
        version = auto_update._current_package_version()
        manifest_ok, manifest_detail = write_orphaned_manifest(
            system_home, version=version, record_count=record_count, dry_run=dry_run,
        )

    # Receipt — summarised (the reduce sweeps dozens of files); anomalies loud:
    # errors fail, and every skip (a refusal to delete — sentinel missing, a
    # linked path) renders its own line so nothing left behind goes unsaid.
    # store_reports (the relocated store's own purge, when applicable) is kept
    # out of system_reports so `sys_removed` below still counts only the
    # system-home sweep, but it is folded into every aggregate check here so
    # nothing about the relocated store's purge goes unreported.
    all_reports = host_reports + system_reports + store_reports
    errors = [r for r in all_reports if r.status == 'error']
    warns = [r for r in all_reports if r.status == 'warn']
    skips = [r for r in all_reports if r.status == 'skip']
    host_removed = sum(1 for r in host_reports if r.status == 'removed')
    sys_removed = sum(1 for r in system_reports if r.status == 'removed')

    term.step(
        'ok', 'host wiring',
        detail=f'{host_removed} artifact(s) unwired (scope={scope})', stream=sys.stdout,
    )
    if system_removal and not reduction_refused:
        term.step(
            'ok', 'system removed',
            detail=(
                f'{sys_removed} path(s) — runtime, index, model caches, config/registry, '
                'backups (incl. pre-forget snapshots)'
            ),
            stream=sys.stdout,
        )
    for r in skips:
        term.step('skip', r.item.target_path.name, detail=r.detail, stream=sys.stdout)
    for r in warns:
        term.step('warn', r.item.target_path.name, detail=r.detail, stream=sys.stdout)
    for r in errors:
        term.step('fail', r.item.target_path.name, detail=r.detail, stream=sys.stdout)

    if purge and not reduction_refused:
        if not dry_run and keychain_failed:
            # The destructive half was SKIPPED to avoid stranding credentials
            # (keys could not be fully removed) — report honestly: the bundle is
            # preserved and the run is recoverable once the backend is healthy.
            k_failed = sorted(a for a, s in keychain_outcomes.items() if s == 'failed')
            if k_failed:
                term.step(
                    'fail', 'keychain',
                    detail=(
                        f'could not delete: {", ".join(k_failed)} — on-disk '
                        'bundle left intact (nothing stranded); retry once the '
                        'keyring backend is healthy'
                    ),
                    stream=sys.stdout,
                )
            else:
                term.step(
                    'fail', 'keychain',
                    detail=(
                        'backend became unavailable — entries not removed; '
                        'on-disk bundle left intact (nothing stranded), retry '
                        'after repairing the keyring backend'
                    ),
                    stream=sys.stdout,
                )
            term.step(
                'warn', 'memory bundle',
                detail='preserved — purge aborted before destroying the store',
                stream=sys.stdout,
            )
        else:
            term.step(
                'ok', 'memory bundle',
                detail='purged — store, keys, and manifest removed', stream=sys.stdout,
            )
            if store_relocated:
                store_bad = any(r.status in ('error', 'warn') for r in store_reports)
                store_removed = sum(1 for r in store_reports if r.status == 'removed')
                term.step(
                    'warn' if store_bad else 'ok', 'relocated store',
                    detail=(
                        f'residue may remain at {store_home} — see the warning above'
                        if store_bad else
                        f'{store_removed} path(s) purged at {store_home} (DAECORE_MEMORY_HOME)'
                    ),
                    stream=sys.stdout,
                )
            if not dry_run:
                k_removed = sorted(a for a, s in keychain_outcomes.items() if s == 'removed')
                if k_removed:
                    n = len(k_removed)
                    term.step(
                        'ok', 'keychain',
                        detail=f'{n} entr{"y" if n == 1 else "ies"} removed',
                        stream=sys.stdout,
                    )
                else:
                    term.step(
                        'ok', 'keychain',
                        detail='no entries present (TPM / machine-derived branch)',
                        stream=sys.stdout,
                    )
        if not dry_run and any(legacy_keychain_entries.values()):
            term.step(
                'warn', 'legacy keychain',
                detail=(
                    'legacy shared keychain entry retained — it may serve '
                    'other Daecore homes on this machine; on a single-install '
                    'machine, remove it manually from the OS credential manager'
                ),
                stream=sys.stdout,
            )
    elif system_removal and not reduction_refused:
        count_txt = (
            f'{record_count} records' if record_count is not None
            else 'record count unavailable'
        )
        if manifest_ok:
            term.step(
                'ok', 'memory bundle',
                detail=f'preserved — {count_txt} at {store_home / "projects"}', stream=sys.stdout,
            )
        else:
            term.step(
                'warn', 'memory bundle',
                detail=f'store preserved but manifest not written ({manifest_detail})',
                stream=sys.stdout,
            )
        term.step('ok', 'keychain', detail='preserved — bundle stays decryptable', stream=sys.stdout)

    # Honest exit: a failed (or unverifiable) keychain deletion — computed above,
    # which also SKIPPED the destructive half so nothing is stranded — an
    # unwritten manifest, OR a store whose bytes provably survived the purge (a
    # store dir linked outside the home: the link is removed but its contents
    # remain) all break the verb's contract. For purge, nothing of this home
    # survives; a legacy shared keychain entry, if present, is retained and
    # reported. For default uninstall, `install` must adopt the bundle. Any of
    # these failures therefore fails the run even though the sweep finished.
    store_residue = purge and any(
        r.item.kind == 'purge-store-residue' for r in system_reports + store_reports
    )
    ok = not errors and manifest_ok and not keychain_failed and not store_residue
    if dry_run:
        verdict = 'would uninstall' if system_removal else 'would unwire host integration'
    elif purge:
        verdict = (
            'purge incomplete — keychain namespace could not be removed; '
            'memory bundle preserved'
            if keychain_failed else
            'purge incomplete — store residue survived; see the warning above'
            if store_residue else
            'uninstalled and purged'
        )
    elif system_removal:
        verdict = 'uninstalled'
    else:
        verdict = f'host integration unwired (scope={scope})'
    term.summary(verdict, ok=ok, stream=sys.stdout)
    if not dry_run and ok:
        if purge:
            note = (
                'This Daecore home was fully removed. Run `pipx uninstall daecore` to remove the runtime '
                'seed, then `daecore install` for a fresh bootstrap.'
            )
        elif system_removal:
            note = (
                'Memory bundle preserved — `daecore install` will adopt it. Other workspaces '
                'were de-registered from the global registry. Run `pipx uninstall daecore` to '
                'remove the runtime seed.'
            )
        else:
            note = (
                'The Daecore system and memory data remain installed. Run '
                '`daecore uninstall` without --scope for full removal.'
            )
        print(term.style('  ' + note, 'dim', stream=sys.stdout))
    return exit_codes.OK if ok else exit_codes.FAILED
