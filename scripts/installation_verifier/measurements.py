"""What a profile owes in measurements, taken or closed with a reason."""
from __future__ import annotations

import argparse

from installation_verifier import (
    daemon_readiness,
    profiles,
    relay_session,
    runner,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    STATUS_UNDRIVEN,
)

# Every distribution this profile owes, grouped by what would stop it. Named
# here rather than left implicit in the call sequence: a measurement that is
# neither recorded nor opened vanishes from the receipt, and an absent row reads
# exactly like one that was never an obligation.
BASELINE_MEASUREMENTS = ('status_warm', 'memory_write_ack', 'version_probe')


INDEX_DERIVED_MEASUREMENTS = (
    'recall_first',
    'recall_warm',
    'refresh_warm_rebuild',
)


MEASUREMENT_OBLIGATIONS = (
    *profiles.resolve(profiles.RELEASE).measurements,
)


def close_measurements(
    drive: runner.Runner, names, reason: str, *, status: str = STATUS_NOT_RUN
) -> None:
    """Open a claim for each named obligation the run did not record.

    Called with the specific groups first and the whole set last, so every
    obligation carries the truest reason available and none can be left absent.
    """
    payload = drive.receipt.payload
    measured = {row.get('name') for row in payload.get('measurements', [])}
    opened = {claim.get('name') for claim in payload.get('open_claims', [])}
    for name in names:
        if name in measured or f'measurement:{name}' in opened:
            continue
        drive.receipt.open_claim(
            name=f'measurement:{name}',
            status=status,
            reason=reason,
        )


def _close_all_remaining(drive: runner.Runner) -> None:
    """Backstop: nothing this profile owes may be absent from the receipt."""
    close_measurements(
        drive,
        MEASUREMENT_OBLIGATIONS,
        'this profile defines no scenario that drives it',
        status=STATUS_UNDRIVEN,
    )


def close_profile_measurements(drive: runner.Runner, args) -> None:
    """Name only the measurement obligations owned by the selected profile."""
    obligations = tuple(
        getattr(args, 'measurement_obligations', MEASUREMENT_OBLIGATIONS)
    )
    close_measurements(
        drive,
        obligations,
        'this profile defines no scenario that drives it',
        status=STATUS_UNDRIVEN,
    )


def measure_envelope(
    drive: runner.Runner, args: argparse.Namespace, *, index_published: bool
) -> None:
    """Bank distributions for what this run could actually observe.

    ``index_published`` is decided once, by the lifecycle phase that either
    built an index or declined to. Re-reading free memory here would let the
    two phases disagree: memory dipping between them would leave a published
    index with its recall obligations recorded as never run.
    """
    status_warm, memory_write_ack, version_probe = BASELINE_MEASUREMENTS
    *recalls, refresh_warm_rebuild = INDEX_DERIVED_MEASUREMENTS
    drive.measure(
        status_warm,
        args=('status',),
        repeats=args.repeats,
        cost_class='warm',
        notes='steady-state read of installation and workspace state',
    )
    drive.measure(
        memory_write_ack,
        args=lambda sample: (
            'remember',
            'The marbeck acknowledgement sample '
            f'{sample + 1} records a distinct installed write.',
        ),
        repeats=args.repeats,
        cost_class='warm',
        notes='public memory-write acknowledgement, model-free',
    )
    drive.measure(
        version_probe,
        args=('--version',),
        repeats=args.repeats,
        cost_class='cold',
        notes='process start plus import cost of the installed package; the '
              'floor under every other command',
    )

    if not index_published:
        close_measurements(
            drive,
            INDEX_DERIVED_MEASUREMENTS,
            'requires a published index; see the index_build_and_recall claim',
        )
        _close_all_remaining(drive)
        return

    # The separate cold MCP probe already proved demand startup. Short-lived
    # CLI processes alone can leave the daemon draining between these samples.
    with relay_session.connected_host(drive) as problem:
        evidence = {}
        if not problem:
            status, ready, evidence = daemon_readiness.wait_for_daemon_readiness(drive, require_resident=False)
            if not ready:
                drive.retain_for_diagnosis(status)
                problem = 'the daemon did not become ready for recall'
        if problem:
            drive.record('recall_returns_the_seeded_document', status=STATUS_FAILED, detail=problem, data=evidence)
            close_measurements(drive, recalls, problem)
        else:
            _measure_recalls(drive, args, *recalls)
    drive.measure(
        refresh_warm_rebuild,
        args=('refresh',),
        repeats=1,
        cost_class='warm',
        notes=(
            'cache-aware rebuild over an unchanged workspace; reusable work is '
            'retained, but the operation still requires build residency'
        ),
    )
    measured = {
        row.get('name') for row in drive.receipt.payload.get('measurements', [])
    }
    missing = sorted(set(args.measurement_obligations) - measured)
    runner.check(
        drive, 'measurement_driver_coverage', not missing,
        passed='every release measurement obligation was driven',
        failed=f'measurement drivers missing for {missing}',
        data={'missing_count': len(missing)},
    )


def _measure_recalls(drive, args, recall_first, recall_warm):
    """The first timed search also proves correctness. Never retry a measured call."""
    first_recall = drive.run('search', runner.SEEDED_RECALL_QUERY)
    first_recall_readback = drive.assert_names(
        'recall_returns_the_seeded_document',
        first_recall,
        'zarvintel',
        why='the first measured search did not return the seeded document',
    )
    drive.measure_outcome(
        recall_first,
        first_recall,
        valid=first_recall_readback.status == STATUS_PASSED,
        cost_class='first-call',
        notes='first measured recall; the same call must return the seeded document',
    )
    drive.measure(
        recall_warm,
        args=('search', runner.SEEDED_RECALL_QUERY),
        repeats=args.repeats,
        cost_class='warm',
        notes='steady-state recall after the model is resident',
    )
