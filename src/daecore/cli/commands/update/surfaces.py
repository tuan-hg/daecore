"""What the installation keeps around its runtime, and bringing it back in step with one.

Agent files, the relay copy, the stable command, stored data and health-check settings each follow the selected
runtime through their own owner. A failure here never undoes a committed runtime: it is corrected forward.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli.commands.update import installed_runtime, receipt, stored_data
from daecore.cli.commands.update.screen import close
from daecore.daemon import runtime_change
from daecore.daemon.update import progress as update_progress


@dataclass(frozen=True)
class InstalledSurfaces:
    """The installation that serves requests now, and which of its surfaces fell behind its runtime.

    ``migrations`` are the stored-data steps its runtime still plans, or ``None`` when it could not say.
    """

    runtime: Path | None
    executable: str
    version: str | None
    connections_stale: bool
    relay_pending: bool
    command_pending: bool
    migrations: list[stored_data.ReconcileAction] | None
    intents_pending: bool

    @property
    def data_pending(self) -> bool:
        return self.migrations is None or bool(self.migrations)

    @property
    def current(self) -> bool:
        return not (self.connections_stale or self.relay_pending or self.command_pending
                    or self.data_pending or self.intents_pending)


def inspect_surfaces(runtime_dir: Path | None, executable: str, version: str | None, *,
                     keeps_runtime: bool) -> InstalledSurfaces:
    """Compare each surface with the runtime that serves requests.

    Agent files and stored data matter only while ``keeps_runtime`` says its packages stay. A replacement
    renews both.
    """
    from daecore.daemon import runtime

    # The stable relay copy and the tool launcher must follow the active
    # runtime; custody reports which of them fell behind. An owned artifact
    # the runtime cannot vouch for is attempted too, so its publication fails
    # in the receipt instead of the update reporting success around it.
    behind: set[str] = set()
    if runtime_dir is not None:
        artifacts = runtime.artifact_currency(runtime_dir)
        behind = {*artifacts.stale, *artifacts.unassessable}
    intents_pending = _intents_pending()
    stale, migrations = False, []
    if keeps_runtime:
        stale = not installed_runtime.connections_current(executable)
        migrations = stored_data.remaining_reconcile_rules(executable, str(Path.cwd()), expected_version=version)
    return InstalledSurfaces(
        runtime=runtime_dir, executable=executable, version=version, connections_stale=stale,
        relay_pending='relay' in behind, command_pending='launcher' in behind, migrations=migrations,
        intents_pending=intents_pending,
    )


def _intents_pending() -> bool:
    try:
        return runtime_change.assurance_intent_pending()
    except (OSError, ValueError, RuntimeError):
        return True


def refresh_connections(daecore: str) -> int:
    """Refresh owned host files and report the same repair on either update path.

    Behind a finished uninstall only full setup may write agent files, and it rewrites them itself, so the
    update leaves them to it and names that step instead of failing on a refused refresh.
    """
    from daecore.daemon.uninstall_transaction import RecoveryStatus, inspect_uninstall_transaction

    if inspect_uninstall_transaction().status is RecoveryStatus.UNINSTALLED:
        return 0  # Full setup owns the agent files. The final startup check reports the block.
    code = installed_runtime.rewrite_connections(daecore)
    if code != 0:
        term.step('fail', 'Agent connections not updated', detail=f'setup exited with code {code}',
                  fix='daecore setup --refresh-templates --yes', stream=sys.stdout)
    return code


def publish_command(runtime_dir: Path) -> str | None:
    """Point the stable ``daecore`` command at ``runtime_dir``; the reason when it could not be."""
    from daecore.daemon import runtime

    return _published(runtime.publish_seed_launcher, runtime_dir, 'Daecore command not updated')


def _publish_relay(runtime_dir: Path) -> str | None:
    from daecore.daemon import runtime

    return _published(runtime.publish_relay, runtime_dir, 'MCP relay not updated')


def _published(publish: Callable[[Path], object], runtime_dir: Path, label: str) -> str | None:
    """Publish one owned artifact and keep its failure for the completion verdict."""
    try:
        publish(runtime_dir)
    except RuntimeError as exc:
        term.step('fail', label, detail=str(exc), fix='daecore update', stream=sys.stderr)
        return str(exc)
    return None


def reconcile_intents() -> str | None:
    """Register the health checks this runtime owns; the reason when that failed."""
    error = runtime_change.reconcile_assurance_intents()
    if error is not None:
        term.step('fail', 'Health-check settings not saved', detail=error, fix='daecore update', stream=sys.stderr)
    return error


def converge(installed: InstalledSurfaces, update_lock, flow) -> int:
    """Bring every surface that fell behind back in step, without reinstalling the current runtime."""
    issues = _converged(installed, update_lock, flow)
    if issues.failed:
        close(flow, 'failed', title='Update not finished', detail=issues.detail())
        return exit_codes.FAILED
    if (blocked := receipt.finish_blocked(installed.version, flow)) is not None:
        return blocked
    flow.complete_stage()
    shown = receipt.display_version(installed.version)
    term.brand_panel(term.version(shown) if shown else 'version unavailable', stream=sys.stdout)
    close(flow, 'complete', title=_renewed(installed))
    return exit_codes.OK


def _renewed(installed: InstalledSurfaces) -> str:
    """The most important thing that was behind, as what is done about it now."""
    if installed.data_pending:
        return 'Stored data updated'
    return 'Agent connections updated' if installed.connections_stale else 'Installation repaired'


def _converged(installed: InstalledSurfaces, update_lock, flow) -> receipt.CompletionIssues:
    host_rc, relay_error, command_error = 0, None, None
    # Setup checks the selected program before touching any host file.
    # Repair the private copy first so one update can fix both.
    if installed.relay_pending:
        relay_error = _publish_relay(installed.runtime)
    if installed.connections_stale and relay_error is None:
        if installed.data_pending:
            update_progress.now('updating agent connections')
        else:
            flow.stage('apply', 'Updating agent connections')
        host_rc = refresh_connections(installed.executable)
    if installed.command_pending:
        command_error = publish_command(installed.runtime)
    data_problem = _converge_data(installed, update_lock) if installed.data_pending else {}
    intent_error = reconcile_intents() if installed.intents_pending else None
    return receipt.CompletionIssues(
        host_rc=host_rc, relay_error=relay_error, launcher_error=command_error, intent_error=intent_error, **data_problem)


def _converge_data(installed: InstalledSurfaces, update_lock) -> dict[str, str]:
    """Update the stored data, and return what that left undone."""
    update_progress.changes('data')
    outcome = stored_data.converge_data_migrations(
        installed.executable, installed.migrations, expected_version=installed.version, update_lock=update_lock)
    if outcome.status == 'committed':
        return {}
    # A restored update told its failure on the step that failed.
    if outcome.status != 'failed-restored':
        update_progress.fail(outcome.detail, outcome.repair or 'daecore update', otherwise=update_progress.PREPARE)
    return {'service_error' if outcome.status == 'committed-incomplete' else 'migration_error': outcome.detail}


__all__ = [
    'InstalledSurfaces',
    'converge',
    'inspect_surfaces',
    'publish_command',
    'reconcile_intents',
    'refresh_connections',
]
