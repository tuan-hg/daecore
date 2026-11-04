"""Start, restart, stop and re-enable the daemon, reading each transition back."""
from __future__ import annotations

import argparse
import functools

from installation_verifier import (
    daemon_readiness,
    measurements,
    memory_readback,
    runner,
    sandbox,
)
from installation_verifier.receipt import STATUS_NOT_RUN

DAEMON_MEASUREMENTS = ('daemon_restart',)


# Banked by the cold launcher probe inside the daemon lifecycle, after the kill
# switch has proven the port free and enable has lifted the fence.
COLD_START_MEASUREMENTS = ('recall_cold',)

#: One lifecycle verb's listener settles within this wait.
port_settles = functools.partial(sandbox.port_settles, timeout=15.0)


def _daemon_answers(drive: runner.Runner, name: str) -> bool:
    identity = sandbox.wait_for_owned_daemon(drive.box, timeout=15.0)
    return runner.check(
        drive, name, identity,
        passed='the sandbox pidfile and /health identify the same daemon',
        failed='no daemon matching the sandbox pidfile answered /health',
        data=identity or {},
    )


def _port_is_free(drive: runner.Runner, name: str) -> bool:
    port = drive.box.port
    return runner.check(
        drive, name, not port_settles(port, expected=False),
        passed=f'run port {port} is free as required',
        failed=f'run port {port} is still in use',
        data={},
    )


def _close_after_refused_start(drive: runner.Runner) -> None:
    # The refusal names a boot log; keep what it says before the sandbox
    # that holds it is removed.
    drive.attach_diagnosis(
        'daemon-boot.log', drive.box.home / 'daemon-boot.log',
    )
    drive.receipt.open_claim(
        name='daemon_lifecycle',
        status=STATUS_NOT_RUN,
        reason=(
            'the daemon declined to start on this installation, so the '
            'transitions after it were not driven; see daemon_start'
        ),
    )
    measurements.close_measurements(
        drive,
        (*DAEMON_MEASUREMENTS, *COLD_START_MEASUREMENTS),
        'requires a running daemon; see the daemon_lifecycle claim',
    )


def _close_after_lasting_kill_switch(drive: runner.Runner) -> None:
    # The kill switch is persistent: every verb after this one would be
    # refused because the installation is disabled, and the receipt
    # would blame each of them for a failure that happened here.
    drive.receipt.open_claim(
        name='post_lifecycle_operations',
        status=STATUS_NOT_RUN,
        reason=(
            'the installation did not come back from the kill switch, so '
            'every later verb would be refused as disabled'
        ),
    )
    measurements.close_measurements(
        drive,
        COLD_START_MEASUREMENTS,
        'requires an enabled installation with a free port; '
        'see post_lifecycle_operations',
    )


def _first_read_after_enable(drive: runner.Runner, *, index_published: bool) -> bool:
    """The cold launcher probe, then the CLI read; returns whether the read held.

    Enable is deliberately demand-lived: removing the sentinel does not leave
    an unattached daemon resident. The kill switch just proved the port free,
    so the cold launcher probe is the first daemon-backed read: with the
    required models resident it measures recall_cold and, while its lease holds
    the daemon, sweeps every route without a credential. The CLI read that
    follows proves the command path. The probe's own pass or fail is recorded
    by the call as the required first-recall step; the cold number is banked
    only against a published index, the same condition the warm number it is
    compared with needs, because a recall over an empty index answers at once.
    """
    probe_payload = daemon_readiness.record_cold_mcp_recall(
        drive,
        bank_cold=index_published,
        first_call='recall',
        query=runner.SEEDED_RECALL_QUERY,
    )[1]
    if probe_payload is None:
        measurements.close_measurements(
            drive,
            COLD_START_MEASUREMENTS,
            'requires a free run port before the cold launcher probe; '
            'see daemon_absent_before_first_mcp_call',
        )
    else:
        daemon_readiness.record_unauthenticated_route_sweep(drive, probe_payload)
    if not index_published:
        measurements.close_measurements(
            drive,
            COLD_START_MEASUREMENTS,
            'requires a published index; see index_build_and_recall',
        )
    return memory_readback.record_memory_readback(
        drive, name='daemon_demand_after_enable', token='zarvintel',
        failure_detail='the memory was not delivered after the kill switch was lifted',
    )


def exercise_daemon_lifecycle(
    drive: runner.Runner, args: argparse.Namespace, *, index_published: bool,
) -> tuple[bool, bool]:
    """Start, restart, and stop the daemon, reading each transition back.

    The exit status of a lifecycle verb says the command ran, not that a
    listener exists. A running transition therefore requires a matching
    sandbox pidfile and /health identity; a stopped transition requires the
    port to become free. Driven whatever the index state is: whether a daemon
    can serve an installation that has not published one is a question about
    the product, and answering it from the harness would put a claim in the
    receipt that this run never observed.

    Returns ``(operations_unfenced, daemon_ready)``. The verbs after this one do
    not need the daemon but the kill switch would refuse them all; Doctor needs
    both an index and a live daemon-produced health record. Teardown owns the
    last stop.
    """
    started = drive.run('enable', timeout=900)
    drive.step(
        'daemon_start',
        started,
        required=False,
        proof='the installation is enabled and its daemon started',
    )
    if not started.ok:
        _close_after_refused_start(drive)
        # The kill switch was never used, so the verbs after this are free.
        return True, False
    _daemon_answers(drive, 'daemon_listening_after_start')

    # Restart is measured as well as exercised: it is the one lifecycle cost an
    # operator pays interactively, and `restart` verifies the replacement
    # answers /health before returning, so each sample is a whole cycle.
    drive.measure(
        DAEMON_MEASUREMENTS[0],
        args=('restart',),
        repeats=min(args.repeats, 3),
        cost_class='cold',
        notes='drain, terminate, respawn, and verify the replacement on /health',
    )
    _daemon_answers(drive, 'daemon_listening_after_restart')

    stopped = drive.run('disable', timeout=600)
    drive.step(
        'daemon_stop',
        stopped,
        required=False,
        proof='the public kill switch stopped the daemon',
    )
    _port_is_free(drive, 'no_daemon_listening_after_stop')

    resumed = drive.run('enable', timeout=900)
    drive.step(
        'daemon_restored_after_stop',
        resumed,
        required=False,
        proof='the installation-wide disable fence was removed',
    )
    if not resumed.ok:
        _close_after_lasting_kill_switch(drive)
        return False, False
    demand_ok = _first_read_after_enable(drive, index_published=index_published)
    return True, demand_ok and _daemon_answers(drive, 'daemon_listening_after_restore')
