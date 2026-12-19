"""Install readiness: daemon liveness, MCP probe, convergence, tombstones."""
from __future__ import annotations

import sys
from datetime import datetime

from daecore import envconf, term
from daecore.paths import home
from daecore.setup.bootstrap.types import (
    STEP_LABELS,
    InstallOptions,
    InstallReadiness,
    McpReadinessProbe,
    RuntimeConfigPlan,
    StepResult,
)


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
    if (
        record is None
        or record.phase != 'complete'
        or record.disposition not in {'uninstalled', 'purged'}
    ):
        return None, None
    if completed_uninstall_allows_install_start(
        record.transaction_id,
        require_home=home(),
    ):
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


def _ensure_install_daemon(
    *,
    install_transaction_id: str | None = None,
) -> tuple[str | None, str | None]:
    """Return a trusted daemon MCP URL, spawning through daemon process control.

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
        if trust.daemon_trusted(
            host,
            port,
            explicit_url=explicit_url,
        ):
            return url, None
        spawn_ready = (
            spawning.spawn_and_wait(
                host,
                port,
                explicit_url,
                install_transaction_id=install_transaction_id,
                recover_untrusted=True,
            )
            if install_transaction_id is not None
            else spawning.spawn_and_wait(host, port, explicit_url, recover_untrusted=True)
        )
        if spawn_ready:
            return url, None
        return None, f'Daecore did not become ready at {host}:{port}'
    except Exception as exc:  # noqa: BLE001 - converted to structured readiness
        return None, term.reason(exc)


def _probe_mcp_readiness(url: str) -> McpReadinessProbe:
    """Initialize MCP, list tools, and call health over one live session."""
    from daecore.health_readiness import HEALTH_READINESS_META_KEY, parse_health_readiness
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    public_tools = frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)

    async def _probe() -> McpReadinessProbe:
        import anyio
        from mcp import ClientSession, types
        from mcp.client.streamable_http import streamable_http_client

        from daecore.daemon.ticket_auth import daemon_http_client

        with anyio.fail_after(30):
            async with (
                daemon_http_client(url) as http_client,
                streamable_http_client(url, http_client=http_client) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                listed = await session.list_tools()
                names = tuple(sorted(tool.name for tool in listed.tools))
                actual = set(names)
                missing = tuple(sorted(public_tools.difference(actual)))
                unexpected = tuple(sorted(actual.difference(public_tools)))
                if 'health' in missing:
                    return McpReadinessProbe(
                        initialized=True,
                        tool_names=names,
                        missing_tools=missing,
                        unexpected_tools=unexpected,
                        error=(
                            'MCP tools/list is missing required tools: '
                            + ', '.join(missing)
                        ),
                    )
                result = await session.call_tool('health', {})
                if not isinstance(result, types.CallToolResult):
                    return McpReadinessProbe(
                        initialized=True, tool_names=names, missing_tools=missing,
                        unexpected_tools=unexpected,
                        error='health returned no completed tool result',
                    )
                is_error = result.is_error
                text_parts = [
                    item.text for item in result.content
                    if isinstance(item, types.TextContent)
                ]
                health_text = '\n'.join(text_parts)
                errors: list[str] = []
                if missing:
                    errors.append(
                        'MCP tools/list is missing required tools: '
                        + ', '.join(missing)
                    )
                if unexpected:
                    errors.append(
                        'MCP tools/list contains unexpected tools: '
                        + ', '.join(unexpected)
                    )
                if is_error:
                    errors.append('health tool returned an error')
                # Readiness comes from the typed block this same call
                # returned, never from the wording beside it. A missing,
                # unknown-version, or internally inconsistent block is a
                # failure with an actionable detail — install has already
                # replaced a stale daemon by this point, so there is
                # nothing older to stay compatible with.
                readiness = None
                try:
                    readiness = parse_health_readiness((result.meta or {}).get(HEALTH_READINESS_META_KEY))
                except ValueError as exc:
                    errors.append(str(exc))
                return McpReadinessProbe(
                    initialized=True,
                    tool_names=names,
                    missing_tools=missing,
                    unexpected_tools=unexpected,
                    health_ok=not is_error,
                    health_text=health_text,
                    readiness=readiness,
                    error='; '.join(errors) if errors else None,
                )

    try:
        import logging

        import anyio

        # The MCP SDK and httpx log successful handshake/request traffic at
        # INFO. That is useful for library debugging but is internal transport
        # noise in the install lifecycle. Raise only those two library channels
        # for the bounded probe, then restore their exact prior levels so an
        # embedding host's logging policy is untouched.
        sdk_loggers = (
            logging.getLogger('httpx'),
            logging.getLogger('mcp.client.streamable_http'),
        )
        prior_levels = tuple(logger.level for logger in sdk_loggers)
        try:
            for logger in sdk_loggers:
                logger.setLevel(max(logger.level, logging.WARNING))
            return anyio.run(_probe)
        finally:
            for logger, level in zip(sdk_loggers, prior_levels, strict=True):
                logger.setLevel(level)
    except Exception as exc:  # noqa: BLE001 - readiness must report, not crash
        return McpReadinessProbe(error=term.reason(exc))


def keep_daemon_running():
    """Hold the daemon readiness proved while Doctor checks it.

    The MCP probe is its last client, so on a slow device it would stop itself
    during the check. That changes its record twice, and each change voids a scan.
    """
    from daecore.daemon.retrieval_client import hold_running_daemon

    return hold_running_daemon()


def _install_retry_command(opts: InstallOptions, *, complete: bool = False) -> str:
    """Render a retry that preserves every explicit install choice."""
    argv = ['daecore', 'setup']
    for step in (() if complete else sorted(opts.skip)):
        argv.extend(['--skip', step])
    if opts.plan_file is None:
        for host in opts.host:
            argv.extend(['--host', host])
    if opts.force_virtualized_fs:
        argv.append('--force-virtualized-fs')
    if opts.confirm_detected:
        argv.append('--confirm-detected')
    if opts.plan_file is not None:
        argv.extend(['--plan', str(opts.plan_file)])
    if opts.yes and not complete and (opts.host or opts.plan_file is not None):
        argv.append('--yes')
    from daecore.workspace.scope import command_argument

    return ' '.join(command_argument(str(value)) for value in argv)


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
    from daecore import exit_codes

    failed = [result.name for result in results if result.status == 'failed']
    if failed:
        return InstallReadiness(
            'failed',
            False,
            1,
            f'steps requiring attention: {", ".join(failed)}',
            _install_retry_command(opts),
        )

    # Unfinished acceleration downgrades the FINAL verdict but never skips
    # the live proof below: the claim "the safe active profile remains usable"
    # is only honest once daemon + MCP + health actually verified — a dead
    # daemon must surface as the failure it is, not hide behind an
    # acceleration note whose repair command cannot fix it.
    unfinished_note = '; '.join(
        result.note
        for result in results
        if result.status == 'unfinished' and result.note
    ) or (
        'acceleration unfinished'
        if any(result.status == 'unfinished' for result in results)
        else ''
    )
    acceleration_repair = _unfinished_acceleration_repair()

    skipped = [result.name for result in results if result.status == 'skipped']
    blocked = [result.name for result in results if result.status == 'blocked']
    if skipped:
        # Each skipped step and each one it kept from running has its own row; the verdict says what comes next.
        return InstallReadiness(
            'partial',
            False,
            exit_codes.PARTIAL,
            'Finished steps are kept, and setup without --skip runs the rest.',
            _install_retry_command(opts, complete=True),
        )
    if blocked:
        return InstallReadiness(
            'failed',
            False,
            exit_codes.FAILED,
            f'blocked steps without a completed prerequisite: {", ".join(blocked)}',
            _install_retry_command(opts),
        )

    with term.task('Verifying Daecore readiness', stream=sys.stdout) as task:
        if install_transaction_id is None:
            url, daemon_error = _ensure_install_daemon()
        else:
            url, daemon_error = _ensure_install_daemon(
                install_transaction_id=install_transaction_id,
            )
        if url is None:
            detail = daemon_error or 'Daecore did not start'
            task.stop('fail', detail=detail)
            return InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=url)

    with term.task('Verifying MCP initialization, tools, and health', stream=sys.stdout) as task:
        probe = _probe_mcp_readiness(url)
        if not probe.verified:
            detail = (
                probe.error
                or probe.readiness_error
                or 'incomplete MCP readiness evidence'
            )
            task.stop('fail', detail=detail)
            return InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=f"{term.count(len(probe.tool_names), 'tool')}; health ok")

    if runtime_config is not None:
        with term.task('Verifying stored fingerprints', stream=sys.stdout) as task:
            try:
                config = runtime_config.config
                converged, detail = _check_install_convergence(config)
            except Exception as exc:  # noqa: BLE001 - readiness must stay structured
                converged = False
                detail = (
                    'could not verify stored fingerprints: '
                    f'{term.reason(exc)}'
                )
            if not converged:
                task.stop('fail', detail=detail)
                return InstallReadiness(
                    'failed', False, 1, detail, _install_retry_command(opts),
                )
            task.stop(detail=detail)

    # `probe.verified` already required a valid readiness block, so these are
    # typed facts from the same observation that produced the text above.
    readiness = probe.readiness
    if readiness is None:
        # Keep this invariant explicit even if a future probe changes the
        # definition of `verified` without updating this consumer.
        detail = 'verified MCP readiness probe has no structured readiness block'
        return _not_proven(detail, opts)
    chunk_count = readiness.chunk_count
    index_ready = readiness.index_populated
    if index_ready:
        if unfinished_note:
            # Live-proven on the CPU floor with acceleration unfinished:
            # automation must distinguish this from a fully ready
            # accelerated installation, so the exit is PARTIAL even though
            # the daemon evidence is complete (verified stays True).
            return InstallReadiness(
                'partial',
                True,
                exit_codes.PARTIAL,
                f'Daecore, MCP, and the index verified ({term.count(chunk_count, "passage")}); '
                f'{unfinished_note}',
                acceleration_repair,
                core_proven=_profile_recorded(started_at),
            )
        return InstallReadiness(
            'ready',
            True,
            0,
            f'Daecore, MCP, and the index verified ({term.count(chunk_count, "passage")})',
            core_proven=True,
        )
    if corpus_applicable is not False:
        detail = (
            'an applicable workspace corpus was approved, but live health '
            'did not prove a populated ready index'
            if corpus_applicable is True
            else 'workspace indexability could not be proven; refusing a memory-ready verdict'
        )
        return _not_proven(detail, opts)
    if unfinished_note:
        return InstallReadiness(
            'partial',
            True,
            exit_codes.PARTIAL,
            'Daecore, MCP, and memory verified; '
            f'{unfinished_note}',
            acceleration_repair,
            core_proven=_profile_recorded(started_at),
        )
    return InstallReadiness(
        'memory-ready',
        True,
        0,
        'Daecore, MCP, and memory verified; no workspace index is available',
        core_proven=True,
    )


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


def _not_proven(detail: str, opts) -> InstallReadiness:
    """A readiness failure no check row has told: its own row says why, as a failed check's row does."""
    term.step('fail', STEP_LABELS['daemon+mcp'], detail=detail, persistent=True, stream=sys.stdout)
    return InstallReadiness('failed', False, 1, detail, _install_retry_command(opts))


def _unfinished_acceleration_repair() -> str:
    """Return the exact next action for the recorded unfinished state."""
    from daecore.inference import profile as execution_profile

    try:
        record = execution_profile.load_state().record
    except Exception:  # noqa: BLE001 - readiness still has the safe default
        record = None
    if record is not None and record.pending is not None:
        return 'daecore refresh'
    if record is not None and record.acceleration_unfinished is not None:
        repair = record.acceleration_unfinished.get('repair')
        if isinstance(repair, str) and repair:
            return repair
    if record is not None:
        # Acceleration is active, but its launcher or health registration
        # did not finish. Repeating the recorded request redoes that work
        # without switching profiles; `update` could install a newer release.
        return f'daecore setup --accelerator {record.requested_mode}'
    return execution_profile.PROFILE_STATE_REPAIR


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
