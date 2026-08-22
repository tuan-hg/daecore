"""Install readiness: daemon liveness, MCP probe, convergence, tombstones

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import re
import sys
import time
from typing import TYPE_CHECKING

from daecore import envconf, term
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.setup.install import (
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
        'Daecore home; daemon startup remains disabled'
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
            'uninstall recovery fence',
            detail='cleared after daemon, MCP, and doctor readiness',
            persistent=True,
            stream=sys.stdout,
        )
        return None
    return (
        'could not clear the completed uninstall recovery fence after rebuilding '
        'the Daecore home; daemon startup remains disabled'
    )


def _ensure_install_daemon(
    *,
    install_transaction_id: str | None = None,
) -> tuple[str | None, str | None]:
    """Return a trusted daemon MCP URL, spawning through the guarded launcher.

    The launcher owns daemon identity checks, spawn-budget handling, and the
    external uninstall-maintenance exclusion. Reusing that path keeps install
    from growing a second, less-safe daemon bootstrap implementation.
    """
    daemon_mode = str(envconf.get('DAECORE_DAEMON_MODE') or 'auto').strip().lower()
    if daemon_mode == 'off':
        return (
            None,
            'DAECORE_DAEMON_MODE=off disables the daemon required for full install '
            'readiness; unset it or choose auto/force, then re-run install',
        )
    try:
        from daecore.scripts import mcp_launcher

        url, host, port, explicit_url = mcp_launcher._resolve_daemon_url()
        if mcp_launcher._daemon_alive_and_trusted(
            host,
            port,
            explicit_url=explicit_url,
        ):
            return url, None
        if mcp_launcher._tcp_alive(host, port):
            # A same-version wheel/pipx reinstall changes the package
            # fingerprint while the already-running daemon still serves the
            # previous files. The launcher's normal auto route replaces that
            # trusted Daecore-but-stale process; install must use the same
            # ownership-proven recovery instead of waiting against an occupied
            # port until the spawn budget expires.
            if not mcp_launcher._recover_untrusted_daemon(host, port):
                return (
                    None,
                    f'daemon at {host}:{port} is live but does not match the '
                    'installed runtime and could not be replaced safely',
                )
        spawn_ready = (
            mcp_launcher._spawn_and_wait_with_backoff(
                host,
                port,
                explicit_url,
                install_transaction_id=install_transaction_id,
            )
            if install_transaction_id is not None
            else mcp_launcher._spawn_and_wait_with_backoff(host, port, explicit_url)
        )
        if spawn_ready:
            return url, None
        return None, f'daemon did not become ready at {host}:{port}'
    except Exception as exc:  # noqa: BLE001 - converted to structured readiness
        return None, f'{type(exc).__name__}: {exc}'


def _result_metadata(result) -> object | None:
    """Read the readiness block from an MCP call result's metadata.

    The SDK exposes the wire's ``_meta`` as ``meta`` on the parsed model;
    both spellings are accepted so the probe does not depend on which one a
    given client version surfaces.
    """
    from daecore.health_readiness import HEALTH_READINESS_META_KEY

    meta = getattr(result, 'meta', None)
    if meta is None:
        meta = getattr(result, '_meta', None)
    if not isinstance(meta, dict):
        return None
    return meta.get(HEALTH_READINESS_META_KEY)


def _probe_mcp_readiness(url: str) -> McpReadinessProbe:
    """Initialize MCP, list tools, and call health over one live session."""
    import daecore.setup.install as _install
    from daecore.health_readiness import parse_health_readiness
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    async def _probe() -> McpReadinessProbe:
        import anyio
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        with anyio.fail_after(30):
            async with streamable_http_client(url) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    names = tuple(sorted(tool.name for tool in listed.tools))
                    actual = set(names)
                    missing = tuple(sorted(PUBLIC_MCP_TOOL_NAMES.difference(actual)))
                    unexpected = tuple(sorted(actual.difference(PUBLIC_MCP_TOOL_NAMES)))
                    if 'health' in missing:
                        return _install.McpReadinessProbe(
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
                    is_error = bool(
                        getattr(result, 'isError', False)
                        or getattr(result, 'is_error', False)
                    )
                    text_parts = [
                        str(item.text)
                        for item in getattr(result, 'content', ())
                        if getattr(item, 'text', None) is not None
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
                        readiness = parse_health_readiness(_result_metadata(result))
                    except ValueError as exc:
                        errors.append(str(exc))
                    return _install.McpReadinessProbe(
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
        return _install.McpReadinessProbe(error=f'{type(exc).__name__}: {exc}')


def _install_retry_command(opts: InstallOptions) -> str:
    """Render a retry that preserves every explicit install choice."""
    argv = ['daecore', 'install']
    for step in sorted(opts.skip):
        argv.extend(['--skip', step])
    if opts.refresh_templates:
        argv.append('--refresh-templates')
    if opts.plan_file is None:
        for host in opts.host:
            argv.extend(['--host', host])
    if opts.scope:
        argv.extend(['--scope', opts.scope])
    if opts.allow_editable_runtime:
        argv.append('--allow-editable-runtime')
    if opts.force_virtualized_fs:
        argv.append('--force-virtualized-fs')
    if opts.confirm_detected:
        argv.append('--confirm-detected')
    if opts.plan_file is not None:
        argv.extend(['--plan', str(opts.plan_file)])
    if opts.yes:
        argv.append('--yes')
    argv.extend(['--project-root', str(opts.project_root)])

    def quote(value: str) -> str:
        return value if value and not re.search(r'[\s"]', value) else (
            '"' + value.replace('"', '\\"') + '"'
        )

    return ' '.join(quote(str(value)) for value in argv)


def _verify_install_readiness(
    opts: InstallOptions,
    results: list[StepResult],
    *,
    corpus_applicable: bool | None = False,
    runtime_config: RuntimeConfigPlan | None = None,
    install_transaction_id: str | None = None,
) -> InstallReadiness:
    """Prove daemon + MCP readiness, preserving failure versus partial."""
    import daecore.setup.install as _install
    from daecore.cli import exit_codes

    failed = [result.name for result in results if result.status == 'failed']
    if failed:
        return _install.InstallReadiness(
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
        return _install.InstallReadiness(
            'partial',
            False,
            exit_codes.PARTIAL,
            (
                f'requested skips: {", ".join(skipped)}'
                + (f'; blocked dependants: {", ".join(blocked)}' if blocked else '')
            ),
            _install_retry_command(opts),
        )
    if blocked:
        return _install.InstallReadiness(
            'failed',
            False,
            exit_codes.FAILED,
            f'blocked steps without a completed prerequisite: {", ".join(blocked)}',
            _install_retry_command(opts),
        )

    with term.task('Verifying daemon readiness', stream=sys.stdout) as task:
        if install_transaction_id is None:
            url, daemon_error = _install._ensure_install_daemon()
        else:
            url, daemon_error = _install._ensure_install_daemon(
                install_transaction_id=install_transaction_id,
            )
        if url is None:
            detail = daemon_error or 'daemon did not start'
            task.stop('fail', detail=detail)
            return _install.InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=url)

    with term.task('Verifying MCP initialization, tools, and health', stream=sys.stdout) as task:
        probe = _install._probe_mcp_readiness(url)
        if not probe.verified:
            detail = (
                probe.error
                or probe.readiness_error
                or 'incomplete MCP readiness evidence'
            )
            task.stop('fail', detail=detail)
            return _install.InstallReadiness(
                'failed', False, 1, detail, _install_retry_command(opts),
            )
        task.stop(detail=f'{len(probe.tool_names)} tools; health ok')

    if runtime_config is not None:
        with term.task('Verifying stored fingerprints', stream=sys.stdout) as task:
            try:
                config = _install._runtime_config_after_intake(runtime_config)
                converged, detail = _wait_for_install_convergence(config)
            except Exception as exc:  # noqa: BLE001 - readiness must stay structured
                converged = False
                detail = (
                    'could not verify stored fingerprints: '
                    f'{type(exc).__name__}: {exc}'
                )
            if not converged:
                task.stop('fail', detail=detail)
                return _install.InstallReadiness(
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
        return _install.InstallReadiness(
            'failed', False, 1, detail, _install_retry_command(opts),
        )
    chunk_count = readiness.chunk_count
    index_ready = readiness.index_populated
    if index_ready:
        if unfinished_note:
            # Live-proven on the CPU floor with acceleration unfinished:
            # automation must distinguish this from a fully ready
            # accelerated installation, so the exit is PARTIAL even though
            # the daemon evidence is complete (verified stays True).
            return _install.InstallReadiness(
                'partial',
                True,
                exit_codes.PARTIAL,
                f'daemon + MCP + indexed corpus verified ({chunk_count} '
                f'chunks); {unfinished_note}',
                acceleration_repair,
            )
        return _install.InstallReadiness(
            'ready',
            True,
            0,
            f'daemon + MCP + indexed corpus verified ({chunk_count} chunks)',
        )
    if corpus_applicable is not False:
        detail = (
            'an applicable workspace corpus was approved, but live health '
            'did not prove a populated ready index'
            if corpus_applicable is True
            else 'workspace indexability could not be proven; refusing a memory-ready verdict'
        )
        return _install.InstallReadiness(
            'failed',
            False,
            exit_codes.FAILED,
            detail,
            _install_retry_command(opts),
        )
    if unfinished_note:
        return _install.InstallReadiness(
            'partial',
            True,
            exit_codes.PARTIAL,
            'daemon + MCP + memory surface verified; '
            f'{unfinished_note}',
            acceleration_repair,
        )
    return _install.InstallReadiness(
        'memory-ready',
        True,
        0,
        'daemon + MCP + memory surface verified; no indexed corpus is available',
    )


def _unfinished_acceleration_repair() -> str:
    """Return the exact next action for the recorded unfinished state."""
    try:
        from daecore.inference import profile as execution_profile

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
        # Acceleration is already active; only the rest of update convergence
        # failed. Preserve the recorded operator choice instead of re-running
        # automatic hardware selection and possibly switching profiles.
        return 'daecore update'
    return 'daecore update --accelerator auto'


def _pending_install_reconciliations(config) -> tuple:
    """Return the live stored-vs-package reconciliation plan without mutation."""
    from daecore.cli.drift_commands import (
        _eligible_rules,
        _package_fingerprints,
        _stored_fingerprints_for,
    )
    from daecore.cli.drift_planner import plan_reconciliations

    rules = _eligible_rules(config)
    stored = _stored_fingerprints_for(config)
    package = _package_fingerprints(rules, config)
    return tuple(plan_reconciliations(stored, package, rules=rules))


def _wait_for_install_convergence(
    config,
    *,
    timeout_sec: float = 45.0,
    poll_sec: float = 0.25,
) -> tuple[bool, str]:
    """Wait read-only for daemon-owned cheap convergence before claiming ready.

    The install process never runs reconciliation here. It only observes the
    daemon's already-enabled cheap auto-convergence pass. Expensive rules stay
    operator-owned and fail immediately instead of turning install readiness
    into an implicit rebuild approval.
    """
    import daecore.setup.install as _install
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while True:
        pending = _install._pending_install_reconciliations(config)
        if not pending:
            return True, 'stored fingerprints match the installed package'
        operator_owned = tuple(
            rule.name for rule in pending if getattr(rule, 'cost', None) != 'cheap'
        )
        if operator_owned:
            commands = ', then '.join(
                f'`daecore {" ".join(rule.command)}`' for rule in pending
            )
            return False, (
                'operator data migration required: '
                f'{", ".join(operator_owned)}; run {commands}'
            )
        if time.monotonic() >= deadline:
            names = ', '.join(rule.name for rule in pending)
            commands = ', then '.join(
                f'`daecore {" ".join(rule.command)}`' for rule in pending
            )
            return False, (
                'timed out waiting for daemon-owned fingerprint convergence '
                f'({names}); run {commands}'
            )
        time.sleep(max(0.01, poll_sec))
