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
from daecore.cli import data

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
    from daecore.daemon.update import _safe_remove_tree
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


def _confirm_uninstall(
    *,
    purge: bool,
    home_path: Path,
    scope: str,
    assume_yes: bool,
    confirm_purge: str | None,
    dry_run: bool,
):
    """Interactive gate for `daecore uninstall`; return an exit code to abort
    or None to proceed. Both paths are destructive now — the default removes
    the whole system and keeps only the decryptable memory bundle; `--purge`
    additionally destroys that bundle plus the OS-keychain entries."""
    from daecore.cli import exit_codes
    from daecore.cli.approval import approve_binary, approve_typed_intent

    if purge:
        decision = approve_typed_intent(
            prompt=(
                f'daecore uninstall --purge will PERMANENTLY delete the entire '
                f'Daecore home {home_path} INCLUDING the encrypted memory store '
                'and its keys, and remove this home\'s OS-keychain entries. '
                'Nothing of this home survives; a legacy shared keychain entry, '
                'if present, is retained and reported. This cannot be undone.'
            ),
            expected_token='PURGE',
            assume_yes=assume_yes,
            supplied_token=confirm_purge,
            dry_run=dry_run,
            required_invocation=(
                'daecore uninstall --purge --yes --confirm-purge PURGE'
            ),
            stream=sys.stderr,
        )
        if decision.approved:
            return None
        term.step(
            'fail', 'purge approval refused', detail=decision.detail,
            stream=sys.stderr,
        )
        return decision.exit_code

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
    decision = approve_binary(
        prompt=prompt.removesuffix(' [y/N] '),
        assume_yes=assume_yes,
        dry_run=dry_run,
        stream=sys.stderr,
    )
    if decision.approved:
        return None
    if decision.detail:
        term.step(
            'fail', 'uninstall approval refused', detail=decision.detail,
            stream=sys.stderr,
        )
    return exit_codes.FAILED


def cmd_uninstall(args):
    """Render the destructive lifecycle register around uninstall/purge."""
    from daecore import term

    with term.lifecycle('Uninstall', stream=sys.stdout) as flow:
        rc = _cmd_uninstall(args, flow=flow)
        if not flow.finished:
            flow.finish(
                'complete' if rc == 0 else 'failed',
                detail='uninstall did not reach final verification',
            )
        return rc


def _cmd_uninstall(args, *, flow):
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
    from daecore.paths import effective_home, home, paths_equal
    from daecore.security.keychain_common import (
        keychain_backend_available,
    )
    from daecore.setup.merge import SetupError
    from daecore.setup.uninstall import (
        build_uninstall_plan,
        freeze_home_safety,
        preflight_home_reduction,
        resolve_uninstall_plan,
        revalidate_home_safety,
        validate_uninstall_plan,
    )

    project_root = Path(getattr(args, 'project_root', None) or Path.cwd()).resolve()
    scope = getattr(args, 'scope', 'all')
    dry_run = bool(getattr(args, 'dry_run', False))
    purge = bool(getattr(args, 'purge', False))
    skip_confirm = bool(getattr(args, 'yes', False))
    confirm_purge = getattr(args, 'confirm_purge', None)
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
        flow.stage('preflight', 'Scope validation', detail='purge requires scope=all')
        term.step(
            'fail', '--purge requires a full-system uninstall',
            detail='--scope user/project cannot remove the entire system',
            stream=sys.stderr,
        )
        term.fix_hint('daecore uninstall --purge', stream=sys.stderr)
        flow.finish('failed', detail='purge requires scope=all; nothing was removed')
        return exit_codes.USAGE

    # A prior process may have died after committing an uninstall. Converge
    # that exact journaled intent before resolving a new plan; never layer a
    # second destructive transaction over recovery-required state.
    import json

    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        inspect_uninstall_transaction,
        recover_uninstall_transaction,
    )

    recovery = (
        inspect_uninstall_transaction()
        if dry_run
        else recover_uninstall_transaction()
    )
    if recovery.status in {RecoveryStatus.FAILED, RecoveryStatus.PENDING}:
        flow.stage('preflight', 'Prior uninstall recovery', detail='refused')
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps(recovery.as_dict(), sort_keys=True), stream=sys.stderr)
        flow.finish(
            'failed',
            detail='a prior uninstall requires recovery; no new plan was applied',
        )
        return exit_codes.FAILED
    if recovery.status in {RecoveryStatus.RECOVERED, RecoveryStatus.ROLLED_BACK}:
        flow.stage(
            'preflight',
            'Prior uninstall recovery',
            detail=recovery.reason,
        )
        term.step(
            'ok',
            'prior uninstall recovery applied',
            detail=recovery.reason,
            persistent=True,
            stream=sys.stdout,
        )

    try:
        items = resolve_uninstall_plan(build_uninstall_plan(project_root, scope=scope))
    except (SetupError, ValueError) as exc:
        term.step('fail', 'uninstall refused', detail=str(exc), stream=sys.stderr)
        flow.finish('failed', detail='uninstall plan refused; nothing changed')
        return exit_codes.FAILED
    flow.stage(
        'resolved',
        'Resolved uninstall plan',
        detail=f'{len(items)} host item(s); scope={scope}; '
               f'{"purge" if purge else "standard uninstall"}',
    )
    planning_failures = validate_uninstall_plan(items)
    if planning_failures:
        flow.stage('preflight', 'Host unwiring plan', detail='refused')
        for failure in planning_failures:
            term.step(
                'fail',
                str(failure.item.target_path),
                detail=failure.detail,
                stream=sys.stderr,
            )
        flow.finish(
            'failed',
            detail='host unwiring intent is ambiguous or unsafe; nothing was removed',
        )
        return exit_codes.FAILED

    # Purge preflight: the keychain backend must be reachable BEFORE anything
    # is destroyed. Discovering it afterwards would strand credential entries
    # with the bundle already gone — aborting up front leaves a coherent
    # retry. keyring is a hard dependency, so unavailability means a broken
    # install, not a supported configuration.
    if purge and not keychain_backend_available():
        flow.stage('preflight', 'Keychain and blast radius', detail='refused')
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
        flow.finish(
            'failed',
            detail='keychain preflight refused purge; nothing was removed',
        )
        return exit_codes.FAILED

    frozen_system_home_safety = None
    frozen_store_home_safety = None
    if system_removal:
        home_refusals: list[tuple[str, str]] = []
        reduction_refusal = preflight_home_reduction(system_home)
        if reduction_refusal is not None:
            home_refusals.append(('system home', reduction_refusal))
        if purge and store_relocated:
            store_refusal = preflight_home_reduction(store_home)
            if store_refusal is not None:
                home_refusals.append(('relocated store home', store_refusal))
        if home_refusals:
            flow.stage('preflight', 'Home reduction', detail='refused')
            for label, refusal in home_refusals:
                term.step(
                    'fail',
                    f'{label} preflight',
                    detail=f'{refusal}. Nothing was removed.',
                    stream=sys.stdout,
                )
            flow.finish(
                'failed',
                detail='home preflight refused uninstall; nothing was removed',
            )
            return exit_codes.FAILED
        try:
            frozen_system_home_safety = freeze_home_safety(
                system_home,
                include_stores=purge and not store_relocated,
            )
            if purge and store_relocated:
                frozen_store_home_safety = freeze_home_safety(
                    store_home,
                    include_stores=True,
                )
        except OSError as exc:
            flow.stage('preflight', 'Home identity', detail='refused')
            term.step(
                'fail', 'home preflight',
                detail=(
                    f'could not freeze destructive filesystem identity: '
                    f'{type(exc).__name__}: {exc}. Nothing was removed.'
                ),
                stream=sys.stdout,
            )
            flow.finish(
                'failed',
                detail='home identity could not be frozen; nothing was removed',
            )
            return exit_codes.FAILED

    # Freeze every recovery-relevant value before approval. This is an
    # in-memory intent only: the external journal is not written until after
    # approval, revalidation, and lease acquisition.
    from daecore.daemon import update
    from daecore.daemon.uninstall_transaction import build_uninstall_intent
    from daecore.security.home_identity import load_home_id
    from daecore.setup.uninstall import count_bundle_records
    from daecore.time_utils import utc_now

    try:
        frozen_home_id = load_home_id(create=False)
    except Exception:  # noqa: BLE001 - corrupt identity is handled by purge apply
        frozen_home_id = None
    frozen_record_count = (
        count_bundle_records(store_home) if system_removal else None
    )
    frozen_manifest_version = update._current_package_version()
    frozen_manifest_created_at = utc_now().isoformat()
    transaction_intent = build_uninstall_intent(
        items=items,
        scope=scope,
        purge=purge,
        system_home=system_home,
        store_home=store_home,
        store_relocated=store_relocated,
        home_id=frozen_home_id,
        manifest_version=frozen_manifest_version,
        manifest_created_at=frozen_manifest_created_at,
        record_count=frozen_record_count,
        store_targets=tuple(
            (proof.target / relative, physical)
            for proof in (frozen_system_home_safety, frozen_store_home_safety)
            if proof is not None
            for relative, physical, _identity in proof.store_identities
        ),
    )
    flow.stage(
        'preflight',
        'Safety and blast radius',
        detail='passed; no mutation performed',
    )

    # Confirmation follows complete read-only preflight. `--yes` only answers
    # the ordinary binary question; purge's unattended path additionally
    # requires the exact typed-intent flag. Dry-run records no approval because
    # it cannot apply the plan.
    flow.stage(
        'preflight' if dry_run else 'approval',
        'Destructive intent',
        detail=(
            'dry-run; confirmation not required'
            if dry_run
            else '--yes + typed PURGE token' if purge and skip_confirm
            else 'typed PURGE' if purge
            else '--yes' if skip_confirm
            else 'interactive confirmation'
        ),
    )
    rc = _confirm_uninstall(
        purge=purge,
        home_path=system_home,
        scope=scope,
        assume_yes=skip_confirm,
        confirm_purge=confirm_purge,
        dry_run=dry_run,
    )
    if rc is not None:
        flow.finish(
            'failed',
            detail='destructive intent was not confirmed; nothing was removed',
        )
        return rc
    if not dry_run:
        flow.approval_granted(
            detail=(
                '--yes + typed PURGE token recorded'
                if purge and skip_confirm
                else 'typed PURGE matched' if purge
                else '--yes approval recorded' if skip_confirm
                else 'interactive approval granted'
            ),
        )

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        for failure in stale_targets:
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                stream=sys.stderr,
            )
        flow.finish(
            'failed',
            detail='approved host plan changed; nothing was removed',
        )
        return exit_codes.FAILED

    apply_kwargs = {
        'items': items,
        'scope': scope,
        'dry_run': dry_run,
        'purge': purge,
        'system_removal': system_removal,
        'system_home': system_home,
        'store_home': store_home,
        'store_relocated': store_relocated,
        'frozen_record_count': frozen_record_count,
        'frozen_manifest_version': frozen_manifest_version,
        'frozen_manifest_created_at': frozen_manifest_created_at,
        'frozen_home_id': frozen_home_id,
    }
    # Dry-runs never acquire a lease or write a transaction journal.
    if dry_run:
        flow.stage(
            'apply',
            'Applying uninstall plan',
            detail='dry-run',
        )
        apply_rc = _apply_uninstall_plan(**apply_kwargs)
        flow.stage('verify', 'Verifying final state', detail=f'exit={apply_rc}')
        flow.finish(
            'complete' if apply_rc == 0 else 'failed',
            detail='dry-run remained write-free',
        )
        return apply_rc

    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
    )
    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
        fail_uninstall_transaction,
        mark_uninstall_step,
        verify_host_postimages,
        verify_store_terminal_states,
    )

    operation = (
        'purge' if purge else 'uninstall' if system_removal
        else f'uninstall-{scope}'
    )
    flow.stage(
        'apply',
        'Enter uninstall exclusion',
        detail=(
            'block daemon respawn and host writers through the destructive window'
            if system_removal
            else f'serialize host-configuration writers (scope={scope})'
        ),
    )
    lifecycle_lease = None
    host_lease = None
    try:
        if system_removal:
            lifecycle_attempt = acquire_lifecycle_lease(
                LifecycleMode.MAINTENANCE,
                operation=operation,
            )
            lifecycle_lease = lifecycle_attempt.lease
            if lifecycle_lease is None:
                with term.suspend_live_output(stream=sys.stderr):
                    data.emit(json.dumps({
                        'kind': 'daecore.lifecycle.maintenance',
                        **lifecycle_attempt.decision.as_dict(),
                    }, sort_keys=True), stream=sys.stderr)
                flow.finish(
                    'failed',
                    detail='another lifecycle operation owns the control plane',
                )
                return exit_codes.FAILED
        host_attempt = acquire_host_config_lease(operation=operation)
        host_lease = host_attempt.lease
    except (LifecycleGateError, OSError) as exc:
        if lifecycle_lease is not None:
            lifecycle_lease.release()
            lifecycle_lease = None
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.maintenance',
                'active': True,
                'mode': None,
                'operation': operation,
                'retryable': True,
                'reason': f'lifecycle control unavailable: {type(exc).__name__}: {exc}',
            }, sort_keys=True), stream=sys.stderr)
        flow.finish('failed', detail='maintenance exclusion could not be acquired')
        return exit_codes.FAILED
    if host_lease is None:
        if lifecycle_lease is not None:
            lifecycle_lease.release()
            lifecycle_lease = None
        with term.suspend_live_output(stream=sys.stderr):
            data.emit(json.dumps({
                'kind': 'daecore.lifecycle.host-config',
                **host_attempt.decision.as_dict(),
            }, sort_keys=True), stream=sys.stderr)
        flow.finish('failed', detail='another host writer owns the control plane')
        return exit_codes.FAILED
    transaction = None
    operation_context = None
    held_admission_lease = None
    bound_admission = False
    try:
        if system_removal:
            # Full-system removal is an OFFLINE operation: hold the exclusive
            # admission lease across the destructive window so no new store,
            # index, or host operation is admitted while the home is being
            # taken apart. Live holders finish first (the acquire waits for
            # them); afterwards ordinary admissions refuse with a retryable
            # after-maintenance decision until this process completes or the
            # journal-led recovery converges. Under CLI dispatch the admitted
            # `uninstall.system` context is offline-postured and the lease is
            # bound to it; a direct handler call without that context still
            # gets the identical cross-process exclusion.
            from daecore.operations.context import current_operation_context
            from daecore.operations.contract import Posture as _Posture
            from daecore.operations.lease import (
                acquire_operation_admission_lease,
            )

            operation_context = current_operation_context()
            held_admission_lease = acquire_operation_admission_lease(
                exclusive=True,
                timeout_sec=30.0,
            )
            if held_admission_lease is None:
                flow.finish(
                    'failed',
                    detail=(
                        'active installation operations did not release '
                        'admission for uninstall'
                    ),
                )
                return exit_codes.FAILED
            if (
                operation_context is not None
                and operation_context.descriptor.minimum_posture
                is _Posture.OFFLINE
            ):
                try:
                    operation_context.bind_admission_lease(
                        held_admission_lease,
                    )
                except Exception:
                    held_admission_lease.release()
                    held_admission_lease = None
                    raise
                held_admission_lease = None
                bound_admission = True
        # The leases close the last plan/apply race. Revalidate once more
        # under authority, then durably publish prepared -> committed before
        # the daemon stop or first host write.
        locked_stale = validate_uninstall_plan(items)
        if locked_stale:
            detail = '; '.join(
                f'{failure.item.target_path}: {failure.detail}'
                for failure in locked_stale
            )
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=detail,
                stream=sys.stderr,
            )
            return exit_codes.FAILED
        locked_home_refusals = []
        for label, proof in (
            ('system home', frozen_system_home_safety),
            ('relocated store home', frozen_store_home_safety),
        ):
            if proof is None:
                continue
            refusal = revalidate_home_safety(proof)
            if refusal is not None:
                locked_home_refusals.append(f'{label}: {refusal}')
        if locked_home_refusals:
            term.step(
                'fail',
                'approved uninstall home is stale',
                detail='; '.join(locked_home_refusals),
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='approved home identity changed; nothing was removed',
            )
            return exit_codes.FAILED
        transaction = begin_uninstall_transaction(transaction_intent)
        transaction = commit_uninstall_transaction(transaction)
        if bound_admission:
            # The durably committed journal is this operation's cutover
            # boundary: authoritative destruction is now sanctioned.
            operation_context._set_offline_phase('cutover')

        def checkpoint(step: str) -> None:
            assert transaction is not None
            mark_uninstall_step(transaction.transaction_id, step)

        apply_rc = _apply_uninstall_plan(
            **apply_kwargs,
            checkpoint=checkpoint,
        )
        if apply_rc == 0:
            hosts_ok, hosts_detail = verify_host_postimages(transaction_intent)
            if not hosts_ok:
                apply_rc = exit_codes.FAILED
                term.step(
                    'fail', 'host postcondition', detail=hosts_detail,
                    stream=sys.stderr,
                )
        if apply_rc == 0 and purge:
            stores_ok, stores_detail = verify_store_terminal_states(transaction_intent)
            if not stores_ok:
                apply_rc = exit_codes.FAILED
                term.step(
                    'fail', 'store postcondition', detail=stores_detail,
                    stream=sys.stderr,
                )
        if apply_rc == 0:
            disposition = (
                'purged' if purge else 'uninstalled' if system_removal
                else 'scoped_complete'
            )
            complete_uninstall_transaction(
                transaction.transaction_id,
                disposition=disposition,
            )
        else:
            fail_uninstall_transaction(
                transaction.transaction_id,
                reason='uninstall apply or final verification failed',
            )
        flow.stage('verify', 'Verifying destructive final state', detail=f'exit={apply_rc}')
        flow.finish(
            'complete' if apply_rc == 0 else 'failed',
            detail=(
                'Daecore home and memory removed' if purge and apply_rc == 0
                else 'system removed; recoverable memory bundle retained'
                if system_removal and apply_rc == 0
                else f'host wiring removed for scope={scope}'
                if apply_rc == 0
                else 'post-uninstall checks found remaining state'
            ),
        )
        return apply_rc
    except Exception as exc:  # noqa: BLE001 - journal keeps post-commit state recoverable
        if transaction is not None:
            try:
                from daecore.daemon.uninstall_transaction import (
                    read_uninstall_transaction,
                )

                current_transaction = read_uninstall_transaction()
                if (
                    current_transaction is not None
                    and current_transaction.transaction_id == transaction.transaction_id
                    and current_transaction.phase != 'prepared'
                ):
                    fail_uninstall_transaction(
                        transaction.transaction_id,
                        reason=f'{type(exc).__name__}: {exc}',
                    )
            except Exception:  # noqa: BLE001 - retain the primary failure
                pass
        term.step(
            'fail', 'uninstall transaction',
            detail=f'{type(exc).__name__}: {exc}',
            stream=sys.stderr,
        )
        flow.finish('failed', detail='committed uninstall requires recovery')
        return exit_codes.FAILED
    finally:
        if bound_admission:
            operation_context.release_admission_lease()
        elif held_admission_lease is not None:
            held_admission_lease.release()
        if host_lease is not None:
            host_lease.release()
        if lifecycle_lease is not None:
            # This is deliberately outside the removable Daecore homes and
            # remains held through final receipt/verification.
            lifecycle_lease.release()


def _apply_uninstall_plan(
    *,
    items,
    scope: str,
    dry_run: bool,
    purge: bool,
    system_removal: bool,
    system_home: Path,
    store_home: Path,
    store_relocated: bool,
    frozen_record_count: int | None = None,
    frozen_manifest_version: str | None = None,
    frozen_manifest_created_at: str | None = None,
    frozen_home_id: str | None = None,
    checkpoint=None,
    completed_steps: tuple[str, ...] = (),
):
    """Apply one already-resolved and approved uninstall action plan."""
    from daecore.cli import exit_codes
    from daecore.security.keychain_common import delete_all_keys, legacy_entries_present
    from daecore.setup.uninstall import (
        apply_uninstall,
        reduce_home_to_bundle,
        remove_bundle,
        remove_home_root,
        validate_uninstall_plan,
        write_orphaned_manifest,
    )
    completed = set(completed_steps)

    def complete_step(step: str) -> None:
        if checkpoint is not None:
            checkpoint(step)
        completed.add(step)

    stale_targets = validate_uninstall_plan(items)
    if stale_targets:
        for failure in stale_targets:
            term.step(
                'fail',
                'approved uninstall plan is stale',
                detail=f'{failure.item.target_path}: {failure.detail}',
                stream=sys.stderr,
            )
        return exit_codes.FAILED

    # 1. Stop the daemon so it releases any handle inside the home tree —
    #    only the full uninstall touches the home, so a scoped run leaves the
    #    daemon alone.
    if system_removal:
        if dry_run:
            term.step('skip', 'stop daemon', detail='dry-run', stream=sys.stdout)
        elif 'daemon-stopped' in completed:
            term.step('skip', 'stop daemon', detail='already completed', stream=sys.stdout)
        else:
            stop_status, stop_detail = _stop_daemon_for_uninstall(system_home)
            if stop_status == 'failed':
                term.step(
                    'fail', 'stop daemon', detail=stop_detail, stream=sys.stderr,
                )
                return exit_codes.FAILED
            term.step(
                'ok' if stop_status == 'stopped' else 'skip', 'stop daemon',
                detail=stop_detail, stream=sys.stdout,
            )
            complete_step('daemon-stopped')

    # 2. Record count for the manifest + receipt — best-effort, taken AFTER the
    #    daemon is stopped (handle released) and closed before the reduce runs.
    #    Counted at store_home: a relocated store lives there, not necessarily
    #    under system_home, and counting at the wrong one silently reads zero.
    record_count = frozen_record_count

    # 3. Host-config scope cleanup — the sentinel-preserving contract.
    host_reports = apply_uninstall(items, dry_run=dry_run)
    host_errors = any(report.status == 'error' for report in host_reports)
    if not dry_run and not host_errors:
        complete_step('host-unwired')

    # 4. Reduce the SYSTEM home to the bundle (full scope only); `runtime/` is
    #    routed through the busy-interpreter-tolerant remover so the running
    #    Windows venv can't crash the sweep. Never store_home: reduce sweeps
    #    every unrecognised entry, which is correct for the Daecore system
    #    tree but would be a blast-radius disaster against an external
    #    directory that merely happens to hold a relocated store.
    if not system_removal:
        system_reports = []
    elif not dry_run and 'home-reduced' in completed:
        system_reports = []
    else:
        system_reports = reduce_home_to_bundle(
            system_home, dry_run=dry_run,
            remove_runtime=lambda p: _remove_runtime_root(p, dry_run=dry_run),
        )
        if not dry_run and not any(r.status == 'error' for r in system_reports):
            complete_step('home-reduced')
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
        if not dry_run and 'keychain-removed' not in completed:
            keychain_outcomes = (
                delete_all_keys(home_id=frozen_home_id)
                if frozen_home_id is not None
                else delete_all_keys()
            )
            legacy_keychain_entries = legacy_entries_present()
            keychain_failed = any(
                s in ('failed', 'backend-unavailable')
                for s in keychain_outcomes.values()
            )
            if not keychain_failed:
                complete_step('keychain-removed')
        if not keychain_failed:
            bundle_already_removed = not dry_run and 'bundle-removed' in completed
            if not bundle_already_removed:
                system_reports.extend(remove_bundle(system_home, dry_run=dry_run))
            if store_relocated and not bundle_already_removed:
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
            if not bundle_already_removed:
                system_reports.append(remove_home_root(system_home, dry_run=dry_run))
                bundle_errors = any(
                    r.status == 'error'
                    or r.item.kind == 'purge-store-residue'
                    for r in system_reports + store_reports
                )
                if not dry_run and not bundle_errors:
                    complete_step('bundle-removed')
    elif system_removal and not reduction_refused:
        if not dry_run and 'manifest-written' in completed:
            manifest_ok = True
            manifest_detail = 'already completed'
        else:
            manifest_ok, manifest_detail = write_orphaned_manifest(
                system_home,
                version=frozen_manifest_version or 'unknown',
                record_count=record_count,
                dry_run=dry_run,
                created_at=frozen_manifest_created_at,
            )
            if not dry_run and manifest_ok:
                complete_step('manifest-written')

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
        'info' if dry_run else 'ok', 'host wiring',
        detail=(
            f'would unwire {host_removed} artifact(s) (scope={scope})'
            if dry_run
            else f'{host_removed} artifact(s) unwired (scope={scope})'
        ),
        stream=sys.stdout,
    )
    if system_removal and not reduction_refused:
        term.step(
            'info' if dry_run else 'ok',
            'system removal' if dry_run else 'system removed',
            detail=(
                f'{"would remove " if dry_run else ""}{sys_removed} path(s) — '
                'runtime, index, model caches, config/registry, '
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
        if dry_run:
            term.step(
                'info', 'memory bundle',
                detail='would purge store, keys, and manifest', stream=sys.stdout,
            )
            if store_relocated:
                term.step(
                    'info', 'relocated store',
                    detail=f'would purge paths at {store_home} (DAECORE_MEMORY_HOME)',
                    stream=sys.stdout,
                )
        elif keychain_failed:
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
                'info' if dry_run else 'ok', 'memory bundle',
                detail=(
                    f'would preserve {count_txt} at {store_home / "projects"}'
                    if dry_run
                    else f'preserved — {count_txt} at {store_home / "projects"}'
                ),
                stream=sys.stdout,
            )
        else:
            term.step(
                'warn', 'memory bundle',
                detail=f'store preserved but manifest not written ({manifest_detail})',
                stream=sys.stdout,
            )
        term.step(
            'info' if dry_run else 'ok',
            'keychain',
            detail=(
                'would preserve; bundle remains decryptable'
                if dry_run
                else 'preserved — bundle stays decryptable'
            ),
            stream=sys.stdout,
        )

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
    if not dry_run and ok:
        complete_step('final-state-verified')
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
    term.step(
        'ok' if ok else 'fail',
        'uninstall result',
        detail=verdict,
        stream=sys.stdout,
    )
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
        term.step(
            'info',
            'next step',
            detail=note,
            persistent=True,
            stream=sys.stdout,
        )
    return exit_codes.OK if ok else exit_codes.FAILED


def _stop_daemon_for_uninstall(system_home: Path) -> tuple[str, str]:
    """Stop the daemon and prove the singleton is absent before mutation."""
    from daecore.cli.update_commands import _stop_daemon
    from daecore.daemon.lock import _probe_lock_held, read_lock_owner

    stopped = _stop_daemon()
    lock_path = Path(system_home) / 'daemon.lock'
    owner = read_lock_owner(lock_path)
    if owner is not None:
        return (
            'failed',
            f'daemon singleton is still held by pid {owner[0]}; nothing was removed',
        )
    if lock_path.exists():
        try:
            with open(lock_path, 'a+') as handle:
                if _probe_lock_held(handle):
                    return (
                        'failed',
                        'daemon singleton remains held but its owner is not verifiable; '
                        'nothing was removed',
                    )
        except OSError as exc:
            return (
                'failed',
                f'cannot verify daemon singleton release: {type(exc).__name__}: {exc}; '
                'nothing was removed',
            )
    if stopped:
        return 'stopped', 'daemon stopped and singleton released'
    return 'absent', 'daemon singleton proven absent'


def _recover_uninstall_transaction(record, checkpoint):
    """Apply and verify one committed external uninstall journal.

    Recovery is intentionally quiet: guarded callers such as ``serve`` emit
    one structured recovery result, not an interleaving of human uninstall
    chrome. The journal contains no host payload bytes; reconstruction uses
    the frozen pre/post hashes and fails closed on any third state.
    """
    import contextlib
    import io
    import json

    from daecore.daemon.uninstall_transaction import (
        reconstruct_host_plan,
        verify_host_postimages,
        verify_store_terminal_states,
    )
    from daecore.paths import memory_store_dirs
    from daecore.setup.uninstall import (
        BUNDLE_MANIFEST_FILENAME,
        MANIFEST_SCHEMA,
        reduce_home_to_bundle,
    )

    intent = record.intent
    try:
        items = reconstruct_host_plan(intent)
        scope = str(intent['scope'])
        purge = bool(intent['purge'])
        system_removal = bool(intent['system_removal'])
        system_home = Path(str(intent['system_home']))
        store_home = Path(str(intent['store_home']))
        store_relocated = bool(intent['store_relocated'])
        manifest = intent['manifest']
        if not isinstance(manifest, dict):
            raise ValueError('manifest intent is not an object')
    except Exception as exc:  # noqa: BLE001 - corrupt journals fail closed
        return 1, f'cannot reconstruct committed uninstall intent: {exc}'

    captured_out = io.StringIO()
    captured_err = io.StringIO()
    with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
        rc = _apply_uninstall_plan(
            items=items,
            scope=scope,
            dry_run=False,
            purge=purge,
            system_removal=system_removal,
            system_home=system_home,
            store_home=store_home,
            store_relocated=store_relocated,
            frozen_record_count=manifest.get('record_count'),
            frozen_manifest_version=str(manifest.get('version') or 'unknown'),
            frozen_manifest_created_at=str(manifest.get('created_at') or ''),
            frozen_home_id=(
                str(intent['home_id']) if intent.get('home_id') is not None else None
            ),
            checkpoint=checkpoint,
            completed_steps=record.completed_steps,
        )
    if rc != 0:
        return 1, 'committed uninstall apply did not converge'

    hosts_ok, hosts_detail = verify_host_postimages(intent)
    if not hosts_ok:
        return 1, hosts_detail
    if not system_removal:
        return 0, 'scoped host wiring converged and verified'

    if purge:
        if system_home.exists():
            return 1, f'purge postcondition failed: {system_home} still exists'
        stores_ok, stores_detail = verify_store_terminal_states(intent)
        if not stores_ok:
            return 1, stores_detail
        try:
            store_residue = [
                path for path in memory_store_dirs(store_home) if path.exists()
            ]
        except OSError as exc:
            return 1, f'cannot verify relocated store purge: {exc}'
        if store_residue:
            return 1, 'purge postcondition failed: a memory store still exists'
        return 0, 'purge postconditions verified'

    manifest_path = system_home / BUNDLE_MANIFEST_FILENAME
    try:
        actual_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        return 1, f'orphaned bundle manifest is not verifiable: {exc}'
    expected_manifest = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': str(manifest.get('version') or 'unknown'),
        'created_at': str(manifest.get('created_at') or ''),
        'record_count': manifest.get('record_count'),
    }
    if actual_manifest != expected_manifest:
        return 1, 'orphaned bundle manifest diverged from committed intent'
    reduction_probe = reduce_home_to_bundle(
        system_home,
        dry_run=True,
        remove_runtime=lambda path: _remove_runtime_root(path, dry_run=True),
    )
    residual = [
        report for report in reduction_probe
        if report.status in {'removed', 'error'}
    ]
    if residual:
        return 1, 'uninstall postcondition failed: non-bundle home residue remains'
    return 0, 'uninstalled bundle postconditions verified'
