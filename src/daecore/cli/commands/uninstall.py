"""The ``daecore uninstall`` command: its checks, its review and one question, and how it ends."""
from __future__ import annotations

import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import exit_codes, term
from daecore.daemon.uninstall_transaction import RecordUnreadableError, uninstall_journal_path
from daecore.private_files import ControlCustodyError
from daecore.relay_support import environment
from daecore.setup import uninstall_execution, uninstall_types

if TYPE_CHECKING:
    from daecore.setup.uninstall_bundle_proof import BundleAdoptionProof
    from daecore.setup.uninstall_earlier import EarlierUninstall
    from daecore.setup.uninstall_home import HomeSafetyProof


def cmd_uninstall(args):
    """Render the destructive lifecycle register around uninstall/purge."""
    from daecore.operations.context import current_operation_context

    if current_operation_context() is not None:
        return _on_screen(args)
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    dry_run = bool(getattr(args, 'dry_run', False))
    with operation_scope(
        'daecore.cli.uninstall.preview' if dry_run else 'daecore.cli.uninstall.system',
        initiator=Initiator.CLI,
        trace_routine_lifecycle=False,
        trace_failures=False,
    ):
        return _on_screen(args)


def uninstall_flow(system_home, *, dry_run: bool, purge: bool):
    """Uninstall's screen: its title and its verdicts in plain words."""
    if dry_run:
        return term.lifecycle(f'Checking what uninstalling would remove from {system_home}', stream=sys.stdout,
                              verdicts={'complete': 'Preview only', 'failed': 'Preview did not finish'})
    title = (f'Removing Daecore and all memory in {system_home}' if purge
             else f'Removing Daecore · memory stays in {system_home}')
    return term.lifecycle(title, stream=sys.stdout,
                          verdicts={'complete': 'Removed from this device', 'failed': 'Uninstall did not finish'})


def _on_screen(args) -> int:
    """Run the already-admitted uninstall with one visible lifecycle."""
    from daecore.paths import home

    options = Options(
        dry_run=bool(getattr(args, 'dry_run', False)), purge=bool(getattr(args, 'purge', False)),
        assume_yes=bool(getattr(args, 'yes', False)), confirm_purge=getattr(args, 'confirm_purge', None))
    # Runtime, index, model caches, config, key material, and generated memory
    # have one installation root. DAECORE_HOME relocates that root wholesale;
    # the retired split-memory-home selector has no uninstall semantics.
    system_home = home()
    with uninstall_flow(system_home, dry_run=options.dry_run, purge=options.purge) as flow:
        with ExitStack() as home_pin:
            code = _Uninstall(options, system_home, flow, home_pin).run()
        if not flow.finished:
            flow.finish('complete' if code == 0 else 'failed', detail='uninstall did not reach final verification')
        return code


@dataclass(frozen=True)
class Options:
    dry_run: bool
    purge: bool
    # Answers only the ordinary question; an unattended purge also needs the exact typed word.
    assume_yes: bool
    confirm_purge: str | None


@dataclass(frozen=True)
class _Checked:
    """What the read-only checks found, frozen before the question so that the removal applies exactly that."""

    items: list[uninstall_types.UninstallItem]
    keys: uninstall_types.KeyDeletionPlan | None
    folder: HomeSafetyProof
    memory: BundleAdoptionProof | None
    home_id: str
    version: str
    created_at: str
    earlier: EarlierUninstall | None

    @property
    def record_count(self) -> int | None:
        return self.memory.record_count if self.memory is not None else None

    @property
    def stores(self) -> tuple[tuple[Path, Path], ...]:
        """Each memory folder a purge deletes, as named and as it really is. One behind a link that an earlier
        purge already removed counts until it is gone: only that purge's record still names it."""
        found = {physical: self.folder.target / relative for relative, physical, _identity in self.folder.store_identities}
        earlier = self.earlier.stores() if self.earlier is not None else ()
        return tuple((named, physical) for physical, named in ({path: path for path in earlier} | found).items())


class _Refused(Exception):
    """A check that ends uninstall before anything is removed: each problem's label and its cause."""

    def __init__(self, problems: list[tuple[str, str]], *, fix: str | None = None, stream=None) -> None:
        super().__init__(problems)
        self.problems, self.fix, self.stream = problems, fix, stream


class _Uninstall:
    """Remove the entire Daecore system, preserving only the orphaned memory bundle.

    Default: stops the daemon, unwires host integration, and reduces
    `~/.daecore/` to the *orphaned memory bundle* — the encrypted store(s), the
    sealed-key material (`.keystore/`), and an `orphaned.json` manifest —
    removing everything else (the side-by-side runtime, index, model caches,
    config/registry, backups, and the assurance store). The OS keychain is
    left intact so the bundle stays decryptable, and a later `daecore setup`
    auto-adopts it. `--purge` additionally deletes the bundle and this home's
    keychain entries — nothing of this home survives. Consumer chain
    dispatchers are never touched; the authority file is Daecore-home state
    and is removed.
    """

    def __init__(self, options: Options, system_home: Path, flow, home_pin: ExitStack) -> None:
        self.options, self.system_home, self.flow, self.home_pin = options, system_home, flow, home_pin
        self.purge = options.purge
        self.notices = _notices(flow)

    def run(self) -> int:
        try:
            earlier = self._find_earlier()
            checked = self._check(earlier)
            intent = self._intent(checked)
            self._name_earlier(earlier)
            stopped = self._ask(checked)
            if stopped is not None:
                return stopped
            self._recheck_agent_files(checked)
        except _Refused as refused:
            return self._refuse(refused)
        plan = self._approved_plan(checked)
        return self._preview(plan) if self.options.dry_run else self._apply(plan, intent, checked)

    def _refuse(self, refused: _Refused) -> int:
        for label, cause in refused.problems:
            term.step('fail', label, detail=cause, fix=refused.fix, stream=refused.stream or sys.stdout)
        self.flow.finish('failed', detail='nothing was removed')
        return exit_codes.FAILED

    # --- before the question: read-only

    def _find_earlier(self) -> EarlierUninstall | None:
        """The uninstall that stopped before this one, once this one can take it over."""
        from daecore.setup.uninstall_earlier import earlier_uninstall

        self.flow.stage('preflight', 'Checking for an unfinished uninstall')
        try:
            earlier = earlier_uninstall()
        except RecordUnreadableError as exc:
            if isinstance(exc.__cause__, ControlCustodyError):
                raise exc.__cause__ from None  # The command boundary names the operator's repair.
            raise _Refused([('The uninstall record cannot be read', term.reason(exc.__cause__))],
                           fix=f'restore your access to {uninstall_journal_path()}, then run the command again') from exc
        if earlier is None:
            return None
        elsewhere = earlier.elsewhere(self.system_home)
        if elsewhere is not None:
            raise _Refused([('An unfinished uninstall belongs to another folder', str(elsewhere))],
                           fix=f'run the command with DAECORE_HOME set to {elsewhere}')
        if earlier.replaced(self.system_home):
            raise _Refused([('An unfinished uninstall belongs to another Daecore installation',
                             f'{self.system_home} holds a different one now')],
                           fix='move this folder elsewhere, then run the command again')
        if earlier.purge and not self.purge and not earlier.left_memory_whole(self.system_home):
            raise _Refused([('An earlier purge already deleted memory', 'it is no longer complete, so this command cannot keep it')],
                           fix='daecore uninstall --purge')
        return earlier

    def _name_earlier(self, earlier: EarlierUninstall | None) -> None:
        if earlier is None:
            return
        if earlier.record is None:
            label = 'The record of an earlier uninstall is damaged'
            detail = f'this plan starts over from what is there now ({earlier.damage})'
        elif earlier.purge and not self.purge:
            label, detail = 'An earlier purge did not finish', 'your memory is still complete, so this plan keeps it'
        else:
            label, detail = 'An earlier uninstall did not finish', 'this plan removes what it left'
        term.step('warn', label, detail=detail, persistent=True, stream=sys.stdout)

    def _check(self, earlier: EarlierUninstall | None) -> _Checked:
        """Read everything the removal needs, before approval. The record is written only after it."""
        from daecore import __version__
        from daecore.time_utils import utc_now

        self.flow.stage('resolved', 'Reading agent files')
        items = _agent_files(earlier)
        self.flow.stage('preflight', 'Checking what will be deleted' if self.purge else 'Checking your memory')
        keys = _keys_to_delete(self.system_home) if self.purge else None
        folder = self._folder()
        memory = None if self.purge else _kept_memory(self.system_home)
        return _Checked(items, keys, folder, memory, _home_id(self.system_home, keys, memory),
                        __version__, utc_now().isoformat(), earlier)

    def _folder(self) -> HomeSafetyProof:
        from daecore.setup.uninstall_home import freeze_home_safety, preflight_home_reduction

        refusal = preflight_home_reduction(self.system_home)
        if refusal is not None:
            raise _Refused([('Home check', refusal)])
        try:
            return freeze_home_safety(self.system_home, include_stores=self.purge, home_pin=self.home_pin)
        except OSError as exc:
            raise _Refused([('Home check', f'could not record which files are there: {term.reason(exc)}')]) from exc

    def _intent(self, checked: _Checked) -> dict:
        """The record's content, in memory until approval, revalidation and lease acquisition."""
        from daecore.setup.uninstall_intent import build_uninstall_intent

        return build_uninstall_intent(
            items=checked.items,
            purge=self.purge,
            system_home=self.system_home,
            home_id=checked.home_id,
            manifest_version=checked.version,
            manifest_created_at=checked.created_at,
            record_count=checked.record_count,
            key_deletion=checked.keys.as_dict() if checked.keys is not None else None,
            bundle_proof=checked.memory.as_dict() if checked.memory is not None else None,
            store_targets=checked.stores,
        )

    # --- the question

    def _ask(self, checked: _Checked) -> int | None:
        """Show what goes and what stays, then ask. A preview cannot apply the plan, so it asks nothing.

        Returns an exit code when the plan was not approved."""
        moves_left = _left_by_moves() if self.purge else ()
        review(checked.items, purge=self.purge, record_count=checked.record_count, key_plan=checked.keys,
               moves_left=moves_left)
        if self.options.dry_run:
            return None
        from daecore.approval import close_unapproved

        decision = confirm(self.flow, self.options, home_path=self.system_home,
                           moved_from=tuple(folder.path for folder in moves_left if folder.moved_from))
        if not decision.approved:
            close_unapproved(self.flow, decision, unchanged=(
                'nothing was removed' if checked.earlier is None
                else 'nothing more was removed; the earlier uninstall is still unfinished'))
            return decision.exit_code
        self.flow.stage('apply', uninstall_execution.RECHECKING)
        return None

    def _recheck_agent_files(self, checked: _Checked) -> None:
        from daecore.setup.uninstall import validate_uninstall_plan

        stale = validate_uninstall_plan(checked.items)
        if stale:
            raise _Refused([('Approved uninstall plan is stale', f'{failure.item.target_path}: {failure.detail}')
                            for failure in stale], stream=sys.stderr)

    # --- after it

    def _approved_plan(self, checked: _Checked) -> uninstall_types.ApprovedUninstallPlan:
        return uninstall_types.ApprovedUninstallPlan(
            items=tuple(checked.items), dry_run=self.options.dry_run, purge=self.purge, system_home=self.system_home,
            frozen_record_count=checked.record_count,
            frozen_manifest_version=checked.version,
            frozen_manifest_created_at=checked.created_at,
            frozen_key_plan=checked.keys,
            frozen_store_targets=tuple(physical for _named, physical in checked.stores) if self.purge else (),
        )

    def _preview(self, plan: uninstall_types.ApprovedUninstallPlan) -> int:
        """Dry-runs never acquire a lease or write a transaction journal."""
        self.flow.stage('apply', 'Checking what would be removed')
        applied = uninstall_execution.execute_uninstall(plan, on_notice=self.notices)
        self.flow.finish('complete' if applied.success else 'failed', detail='nothing was removed')
        return exit_codes.OK if applied.success else exit_codes.FAILED

    def _apply(self, plan: uninstall_types.ApprovedUninstallPlan, intent: dict, checked: _Checked) -> int:
        from daecore.daemon import runtime

        # Read while the runtime that names the command's tool environment is still here.
        seed, removal_command = runtime.recorded_seed_venv(), runtime.launcher_removal_command()
        result = uninstall_execution.run_approved_uninstall(
            plan, intent, home_safety=checked.folder, bundle_proof=checked.memory, earlier=checked.earlier,
            on_notice=self.notices)
        if result.refusal is not None:
            running = result.refusal.get('operation')
            term.step('fail', 'Uninstall cannot start now', stream=sys.stderr,
                      detail=f'{running} is still running' if running else result.refusal['reason'])
        if result.success:
            self.flow.stage('verify', 'Removing the daecore command')
            _remove_command_last(result, seed, removal_command)
        return self._end(result)

    def _end(self, result: uninstall_types.UninstallResult) -> int:
        """Close the screen, or leave that to the launcher that still has the runtime to remove."""
        if not result.runtime_left:
            self.flow.finish('complete' if result.success else 'failed', detail=result.detail)
            return exit_codes.OK if result.success else exit_codes.FAILED
        if _launcher_offers(environment.LAUNCHER_ENDS_SCREEN):
            self.flow.hand_over()
            return environment.END_PURGE_EXIT if self.purge else environment.END_UNINSTALL_EXIT
        self.flow.finish('complete', detail=result.detail)
        return environment.REMOVE_HOME_EXIT if self.purge else environment.REMOVE_RUNTIME_EXIT


# --- the checks ------------------------------------------------------------------------------


def _agent_files(earlier: EarlierUninstall | None) -> list[uninstall_types.UninstallItem]:
    """The planned change of every agent file, those included that only an earlier uninstall's record still names."""
    from daecore.setup.merge.types import SetupError
    from daecore.setup.uninstall import (
        build_uninstall_plan,
        resolve_uninstall_plan,
        validate_uninstall_plan,
    )

    try:
        items = build_uninstall_plan()
        known = {_entry(item) for item in items}
        left = earlier.agent_files if earlier is not None else ()
        items = resolve_uninstall_plan([*items, *(item for item in left if _entry(item) not in known)])
    except (SetupError, ValueError) as exc:
        raise _Refused([('Uninstall refused', str(exc))], stream=sys.stderr) from exc
    failures = validate_uninstall_plan(items)
    if failures:
        raise _Refused([(str(failure.item.target_path), failure.detail) for failure in failures], stream=sys.stderr)
    return items


def _entry(item: uninstall_types.UninstallItem) -> tuple:
    """What tells one planned change from another. A record names the real file, setup's list perhaps a link to it."""
    return (item.target_path.resolve(), item.kind, *item.sentinels, *item.json_paths, item.md_section)


def _keys_to_delete(system_home: Path) -> uninstall_types.KeyDeletionPlan | None:
    from daecore.security.key_material import credential_backend_available, plan_key_deletion

    plan = plan_key_deletion(home=system_home)
    if plan is None:
        return None
    if plan.refused:
        raise _Refused([('Key custody', plan.refusal)])
    if plan.requires_credential_backend and not credential_backend_available():
        raise _Refused([('Credential store', 'This purge includes an operating-system credential entry, but the '
                                             'credential store is not responding. Repair the credential store and '
                                             'retry.')])
    return plan


def _kept_memory(system_home: Path) -> BundleAdoptionProof:
    from daecore.setup.uninstall_bundle_proof import prove_bundle_adoptable

    try:
        return prove_bundle_adoptable(system_home)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _Refused([('Memory bundle', f'a later setup could not adopt it: {exc}')]) from exc


def _home_id(system_home: Path, keys: uninstall_types.KeyDeletionPlan | None, memory: BundleAdoptionProof | None) -> str:
    from daecore.security.key_material import home_identity

    known = memory if memory is not None else keys
    if known is not None:
        return known.home_id
    try:
        return home_identity(create=False, home=system_home)
    except Exception as exc:  # noqa: BLE001 - unknown custody cannot authorize destruction
        raise _Refused([('Home identity', str(exc))]) from exc


def _left_by_moves():
    """What home moves left outside the home, for the purge plan. If their records cannot be read,
    the plan shows nothing and the purge's own step warns that it could not check."""
    from daecore.daemon.relocation.retirement import left_by_moves

    try:
        return left_by_moves()
    except (OSError, RuntimeError, ValueError):
        return ()


# --- the review and the question -------------------------------------------------------------


def confirm(flow, options: Options, *, home_path, moved_from=(), input_fn=None):
    """Ask uninstall's one question, beneath the review of what goes and what
    stays. `--purge` asks for the typed word PURGE, and unattended it needs
    `--confirm-purge PURGE` as well as `--yes`. The purge question names every
    folder it deletes itself, because it is asked on stderr and the review
    above it is on stdout, which may be redirected. ``input_fn`` stands in for
    the person's answer, for previews and tests."""
    from daecore.approval import approve_binary, approve_typed_intent, ask

    def decide():
        if options.purge:
            old = ''.join(f" It also deletes Daecore's files from {path}, where the home was before a move."
                          for path in moved_from)
            return approve_typed_intent(
                prompt=f'Delete Daecore and all memory in {home_path}? This cannot be undone.{old}',
                expected_token='PURGE',
                assume_yes=options.assume_yes,
                supplied_token=options.confirm_purge,
                dry_run=False,
                required_invocation='daecore uninstall --purge --yes --confirm-purge PURGE',
                token_option='--confirm-purge',
                stream=sys.stderr,
                input_fn=input_fn,
            )
        return approve_binary(
            prompt='Remove Daecore from this device? Your memory stays.',
            assume_yes=options.assume_yes,
            dry_run=False,
            stream=sys.stderr,
            input_fn=input_fn,
        )

    return ask(flow, decide, step='Approve removal', stream=sys.stderr)


def review(items, *, purge: bool, record_count: int | None, key_plan, moves_left) -> None:
    """What uninstall removes and keeps, in short, before its question and as
    a preview's answer. Anything unusual shows in full: an agent file Daecore
    will not touch, the system keychain's entries and old folders a purge
    deletes."""
    rows = [('Removes', 'everything in this folder: your memory, its keys and Daecore' if purge
             else "Daecore's runtime, search index, models, settings and backups")]
    rows.extend(_agent_rows(items))
    keychain = sum(1 for target in key_plan.targets if target.external) if key_plan is not None else 0
    if keychain:
        rows.append(('Keychain', f"{term.count(keychain, 'entry', 'entries')} for this folder"))
    dot = term.glyph('·', sys.stdout)
    rows.extend(('Old folder', f'{folder.path} {dot} ' + (
        "Daecore's files left where the home was before a move" if folder.moved_from
        else 'a copy an undone home move set aside; removed only if unchanged')) for folder in moves_left)
    rows.append(('Keeps', _kept_row(purge, record_count)))
    term.panel('', rows, stream=sys.stdout)


def _agent_rows(items) -> list[tuple[str, str]]:
    changing = sum(item.planned_status == 'removed' for item in items)
    rows = [('Agents', f"Daecore's connection, from {term.count(changing, 'file')}")] if changing else []
    dot = term.glyph('·', sys.stdout)
    # Planning skips only a whole file whose ownership line does not name Daecore's owner.
    return rows + [('Left in place', f'{item.target_path} {dot} no Daecore ownership line, so it stays')
                   for item in items if item.planned_status == 'skip']


def _kept_row(purge: bool, record_count: int | None) -> str:
    if purge:
        return 'nothing: this cannot be undone'
    records = f"{term.count(record_count, 'record')}, " if record_count is not None else ''
    return f'your memory: {records}encrypted, for a later `daecore setup`'


# --- what the removal reports ----------------------------------------------------------------


def _notices(flow):
    """Show the removal on ``flow``: the work that starts on its live row, and each result as a row."""
    def show(notice: uninstall_types.UninstallNotice) -> None:
        if notice.level == 'now':
            flow.stage('apply', notice.label)
        else:
            render_notice(notice)

    return show


def render_notice(notice: uninstall_types.UninstallNotice) -> None:
    term.step(
        notice.level, notice.label, detail=notice.detail, fix=notice.fix,
        stream=sys.stderr if notice.error_stream else sys.stdout,
        persistent=notice.persistent,
    )


def _launcher_offers(handoff: str) -> bool:
    """Whether the launcher that waits for this uninstall does what ``handoff`` names."""
    return environment.handoff_value(handoff) == '1'


def _remove_command_last(result, seed, removal_command) -> None:
    """The `daecore` command goes last, once the uninstall has succeeded, so a
    failed one keeps the command its retry needs.

    The launcher waiting for this uninstall on Windows removes it after this
    process exits. Elsewhere this process asks the installer and reports what
    happened. Otherwise the row names the installer's command.
    """
    shown = removal_command or 'uv tool uninstall daecore or pipx uninstall daecore, whichever installed it'
    if not (result.runtime_left and _launcher_offers(environment.LAUNCHER_REMOVES_COMMAND)):
        render_notice(_removed_here(seed, removal_command, shown))
    elif not _launcher_offers(environment.LAUNCHER_ENDS_SCREEN):
        # A launcher that ends the screen says this itself, once it has asked the installer.
        render_notice(uninstall_types.UninstallNotice(
            'info', 'Daecore command', f'removed once this command exits; if it stays, run `{shown}`', persistent=True))


def _removed_here(seed, removal_command, shown: str) -> uninstall_types.UninstallNotice:
    from daecore.daemon import runtime

    problem = ''
    if runtime.can_remove_command_in_process() and seed is not None and removal_command is not None:
        problem = runtime.remove_launcher_package(seed)
        if problem is None:
            return uninstall_types.UninstallNotice('ok', 'Daecore command removed', '', persistent=True)
    return uninstall_types.UninstallNotice('warn', 'Daecore command remains', problem, persistent=True, fix=shown)
