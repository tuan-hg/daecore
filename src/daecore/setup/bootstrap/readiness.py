"""Install readiness: daemon liveness, MCP probe, convergence, tombstones."""
from __future__ import annotations

import logging
import sys
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import datetime

from daecore import envconf, exit_codes, term
from daecore.health_readiness import HealthReadiness
from daecore.paths import home
from daecore.setup.bootstrap.types import (
    InstallOptions,
    InstallReadiness,
    McpReadinessProbe,
    RuntimeConfigPlan,
    StepResult,
)
from daecore.setup.bootstrap.words import step_name

# The row of the unfinished step says why, and the fix beneath the verdict is the command.
WORKS_IN_PART = 'Daecore works. The command below finishes the rest.'


def _install_tombstone_for_readiness() -> tuple[str | None, str | None]:
    """Resolve the exact completed uninstall an approved install may revive."""
    from daecore.daemon.uninstall_transaction import (
        TransactionIntegrityError,
        completed_uninstall_allows_install_start,
        read_uninstall_transaction,
    )

    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return None, f'uninstall recovery journal is invalid: {exc}'
    complete = record is not None and record.phase == 'complete'
    if not complete or record.disposition not in {'uninstalled', 'purged'}:
        return None, None
    if completed_uninstall_allows_install_start(record.transaction_id, require_home=home()):
        return record.transaction_id, None
    return None, (
        'completed uninstall recovery fence does not match the rebuilt '
        'Daecore home; startup remains disabled'
    )


def _release_uninstall_tombstone_after_readiness(
    transaction_id: str,
) -> str | None:
    """Clear the exact uninstall fence only after live readiness succeeds."""
    from daecore.daemon.uninstall_transaction import clear_completed_uninstall

    if clear_completed_uninstall(
        transaction_id=transaction_id,
        require_home=home(),
    ):
        term.step(
            'ok',
            'Uninstall recovery fence',
            detail='cleared after Daecore, MCP, and doctor checks passed',
            persistent=True,
            stream=sys.stdout,
        )
        return None
    return (
        'could not clear the completed uninstall recovery fence after rebuilding '
        'the Daecore home; startup remains disabled'
    )


def _ensure_install_daemon(install_transaction_id: str | None = None) -> tuple[str | None, str | None]:
    """Return a trusted daemon MCP URL, or why there is none, spawning through daemon process control.

    Process control owns daemon identity checks, spawn-budget handling, and
    the external uninstall-maintenance exclusion. Reusing that owner keeps
    install from growing a second, less-safe daemon bootstrap implementation.
    """
    daemon_mode = str(envconf.get('DAECORE_DAEMON_MODE') or 'auto').strip().lower()
    if daemon_mode == 'off':
        return (
            None,
            'DAECORE_DAEMON_MODE=off keeps Daecore from starting, and full install '
            'readiness needs it; unset it or choose auto/force, then re-run install',
        )
    try:
        from daecore.daemon import spawning, trust

        url, host, port, explicit_url = trust.resolve_endpoint()
        ready = trust.daemon_trusted(host, port, explicit_url=explicit_url) or spawning.spawn_and_wait(
            host, port, explicit_url, recover_untrusted=True, install_transaction_id=install_transaction_id)
        return (url, None) if ready else (None, f'Daecore did not become ready at {host}:{port}')
    except Exception as exc:  # noqa: BLE001 - converted to structured readiness
        return None, term.reason(exc)


def _probe_mcp_readiness(url: str) -> McpReadinessProbe:
    """Initialize MCP, list tools, and call health over one live session."""
    try:
        import anyio

        with _quiet_transport():
            return anyio.run(_ask_service, url)
    except Exception as exc:  # noqa: BLE001 - readiness must report, not crash
        return McpReadinessProbe(error=term.reason(exc))


@contextmanager
def _quiet_transport():
    """The MCP SDK and httpx log each request of a working session, which is noise here. Their levels come back, so an
    embedding host's logging policy is untouched."""
    loggers = [logging.getLogger(name) for name in ('httpx', 'mcp.client.streamable_http')]
    before = [logger.level for logger in loggers]
    try:
        for logger in loggers:
            logger.setLevel(max(logger.level, logging.WARNING))
        yield
    finally:
        for logger, level in zip(loggers, before, strict=True):
            logger.setLevel(level)


async def _ask_service(url: str) -> McpReadinessProbe:
    import anyio
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    from daecore.daemon.ticket_auth import daemon_http_client

    with anyio.fail_after(30):
        async with (
            daemon_http_client(url) as http_client,
            streamable_http_client(url, http_client=http_client) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = _listed(tool.name for tool in (await session.list_tools()).tools)
            if 'health' in tools.missing_tools:
                return tools
            return _with_health(tools, await session.call_tool('health', {}))


def _listed(tools) -> McpReadinessProbe:
    """The tools a service lists, beside the ones that this release serves."""
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    names, public = tuple(sorted(tools)), frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)
    missing, unexpected = tuple(sorted(public.difference(names))), tuple(sorted(set(names) - public))
    errors = [f'MCP tools/list {problem}: {", ".join(found)}' for problem, found in (
        ('is missing required tools', missing), ('contains unexpected tools', unexpected)) if found]
    return McpReadinessProbe(initialized=True, tool_names=names, missing_tools=missing, unexpected_tools=unexpected,
                             error='; '.join(errors) or None)


def _with_health(tools: McpReadinessProbe, result) -> McpReadinessProbe:
    from mcp import types

    from daecore.health_readiness import HEALTH_READINESS_META_KEY, parse_health_readiness

    if not isinstance(result, types.CallToolResult):
        return replace(tools, error='health returned no completed tool result')
    errors = list(filter(None, (tools.error, 'health tool returned an error' if result.is_error else None)))
    # Readiness comes from the typed block this same call returned, never from the wording beside it. A missing,
    # unknown-version or internally inconsistent block is a failure: install has already replaced a stale daemon by
    # this point, so there is nothing older to stay compatible with.
    readiness = None
    try:
        readiness = parse_health_readiness((result.meta or {}).get(HEALTH_READINESS_META_KEY))
    except ValueError as exc:
        errors.append(str(exc))
    text = '\n'.join(item.text for item in result.content if isinstance(item, types.TextContent))
    return replace(tools, health_ok=not result.is_error, health_text=text, readiness=readiness,
                   error='; '.join(errors) or None)


def keep_daemon_running():
    """Hold the daemon readiness proved while Doctor checks it.

    The MCP probe is its last client, so on a slow device it would stop itself
    during the check. That changes its record twice, and each change voids a scan.
    """
    from daecore.daemon.retrieval_client import hold_running_daemon

    return hold_running_daemon()


def _install_retry_command(opts: InstallOptions, *, complete: bool = False) -> str:
    """Render a retry that preserves every explicit install choice."""
    from daecore.workspace.scope import command_argument

    argv = ['daecore', 'setup']
    argv += [part for step in (() if complete else sorted(opts.skip)) for part in ('--skip', step)]
    if opts.plan_file is None:
        argv += [part for host in opts.host for part in ('--host', host)]
    argv += [flag for flag, chosen in (('--force-virtualized-fs', opts.force_virtualized_fs),
                                       ('--confirm-detected', opts.confirm_detected)) if chosen]
    if opts.plan_file is not None:
        argv += ['--plan', str(opts.plan_file)]
    unattended = opts.yes and not complete
    if unattended and (opts.host or opts.plan_file is not None):
        argv.append('--yes')
    return ' '.join(command_argument(str(value)) for value in argv)


class _NotReady(Exception):
    """A live check that failed. Its row has told why, in the same words."""


def _verify_install_readiness(
    opts: InstallOptions,
    results: list[StepResult],
    *,
    corpus_applicable: bool | None = False,
    runtime_config: RuntimeConfigPlan | None = None,
    install_transaction_id: str | None = None,
    started_at: datetime | None = None,
) -> InstallReadiness:
    """Prove daemon + MCP readiness, preserving failure versus partial; ``started_at`` is when this setup began."""
    withheld = _withheld(opts, results)
    if withheld is not None:
        return withheld
    repair = _unfinished_acceleration_repair()
    try:
        health = _test_connection(_start_service(install_transaction_id))
        if runtime_config is not None:
            _check_index(runtime_config.config)
        proven = _proven(health, corpus_applicable)
    except _NotReady as problem:
        return InstallReadiness('failed', False, exit_codes.FAILED, str(problem), _install_retry_command(opts))
    # Unfinished acceleration downgrades the FINAL verdict but never skips
    # the live proof above: a dead daemon must surface as the failure it is,
    # not hide behind a repair command that cannot fix it. Automation must
    # tell this from a fully ready accelerated installation, so the exit is
    # PARTIAL even though the evidence is complete.
    if any(result.status == 'unfinished' for result in results):
        return InstallReadiness('partial', True, exit_codes.PARTIAL, WORKS_IN_PART, repair,
                                core_proven=_profile_recorded(started_at))
    return proven


def _withheld(opts: InstallOptions, results: list[StepResult]) -> InstallReadiness | None:
    """The verdict of a setup whose steps already decide it, so that nothing starts Daecore."""
    named = {status: ', '.join(result.name for result in results if result.status == status)
             for status in ('failed', 'skipped', 'blocked')}
    if named['failed']:
        return InstallReadiness('failed', False, exit_codes.FAILED, f"steps requiring attention: {named['failed']}",
                                _install_retry_command(opts))
    if named['skipped']:
        # Each skipped step and each one it kept from running has its own row; the verdict says what comes next.
        return InstallReadiness('partial', False, exit_codes.PARTIAL,
                                'Finished steps are kept, and setup without --skip runs the rest.',
                                _install_retry_command(opts, complete=True))
    if named['blocked']:
        return InstallReadiness('failed', False, exit_codes.FAILED,
                                f"blocked steps without a completed prerequisite: {named['blocked']}",
                                _install_retry_command(opts))
    return None


def _start_service(install_transaction_id: str | None) -> str:
    with term.task('Starting Daecore', stream=sys.stdout) as task:
        url, problem = _ensure_install_daemon(install_transaction_id)
        if url is None:
            task.stop('fail', label='Daecore did not start', detail=problem)
            raise _NotReady(problem)
        task.stop(detail=url)
        return url


def _test_connection(url: str) -> HealthReadiness:
    """Reach Daecore as an agent does, and return what its health tool says."""
    with term.task('Testing the agent connection', stream=sys.stdout) as task:
        probe = _probe_mcp_readiness(url)
        if not probe.verified:
            problem = probe.error or probe.readiness_error or 'incomplete MCP readiness evidence'
            task.stop('fail', label='The agent connection does not work', detail=problem)
            raise _NotReady(problem)
        task.stop(detail=f"{term.count(len(probe.tool_names), 'tool')}; health ok")
        return probe.readiness


def _check_index(config) -> None:
    with term.task('Checking the search index', stream=sys.stdout) as task:
        try:
            converged, detail = _check_install_convergence(config)
        except Exception as exc:  # noqa: BLE001 - readiness must stay structured
            converged, detail = False, f'could not verify stored fingerprints: {term.reason(exc)}'
        if not converged:
            task.stop('fail', label='The search index is not ready', detail=detail)
            raise _NotReady(detail)
        task.stop(detail=detail)


def _proven(health: HealthReadiness, corpus_applicable: bool | None) -> InstallReadiness:
    """The verdict on a service that answers: with an index, or without one when no workspace needs it."""
    if health.index_populated:
        return InstallReadiness(
            'ready', True, 0, core_proven=True,
            detail=f'Daecore, MCP, and the index verified ({term.count(health.chunk_count, "passage")})')
    if corpus_applicable is not False:
        detail = (
            'an applicable workspace corpus was approved, but live health '
            'did not prove a populated ready index'
            if corpus_applicable
            else 'workspace indexability could not be proven; refusing a memory-ready verdict'
        )
        # No check's own row told this one.
        term.step('fail', step_name('daemon+mcp'), detail=detail, persistent=True, stream=sys.stdout)
        raise _NotReady(detail)
    return InstallReadiness('memory-ready', True, 0, core_proven=True,
                            detail='Daecore, MCP, and memory verified; no workspace index is available')


def _profile_recorded(since: datetime | None) -> bool:
    """Whether the execution-profile record this setup wrote, ``since`` it began, reads back. An unfinished
    step is optional acceleration only when it did; a profile that could not be saved is required state that
    failed, even beside a record an earlier setup left."""
    from daecore.inference import profile as execution_profile

    try:
        if execution_profile.active_profile().provenance != 'record':
            return False
        written = datetime.fromisoformat(execution_profile.load_state().record.acceleration_unfinished['recorded_at'])
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return False
    return since is not None and written >= since


def _unfinished_acceleration_repair() -> str:
    """Return the exact next action for the recorded unfinished state."""
    from daecore.inference import profile as execution_profile

    record = None
    with suppress(Exception):  # Readiness still has the safe default.
        record = execution_profile.load_state().record
    if record is None:
        return execution_profile.PROFILE_STATE_REPAIR
    if record.pending is not None:
        return 'daecore refresh'
    repair = (record.acceleration_unfinished or {}).get('repair')
    # Without one, acceleration is active, but its launcher or health registration did not finish. Repeating the
    # recorded request redoes that work without switching profiles; `update` could install a newer release.
    return repair or f'daecore setup --accelerator {record.requested_mode}'


def _check_install_convergence(config) -> tuple[bool, str]:
    """One read-only fingerprint check before claiming install readiness.

    The install process never runs reconciliation here, and nothing runs it
    unattended: every registered rule is an operator-owned rebuild, so a
    pending plan fails readiness immediately with the exact owning
    commands instead of turning install readiness into an implicit rebuild
    approval.
    """

    from daecore.reconcile import plan_current

    pending = plan_current(config)
    if not pending:
        return True, 'stored fingerprints match the installed package'
    names = ', '.join(rule.name for rule in pending)
    commands = ', then '.join(
        f'`daecore {" ".join(rule.command)}`' for rule in pending
    )
    return False, (
        f'operator data migration required: {names}; run {commands}'
    )
