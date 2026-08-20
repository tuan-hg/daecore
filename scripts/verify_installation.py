#!/usr/bin/env python3
"""Verify a built Daecore artifact as an installed system.

    python scripts/verify_installation.py --pipx-python C:/verifier-pipx/Scripts/python.exe
    python scripts/verify_installation.py --pipx-python /opt/verifier/bin/python --keep-sandbox

The run installs the exact wheel named by a custody manifest into an isolated
pipx home, proves the installed package is what imports, compares the source
tree, wheel, source archive and installed payload member-for-member, exercises
the operator-facing lifecycle, measures what it costs, and writes one
``daecore.installation-verification.v1`` receipt.

Nothing here builds an artifact. ``scripts/build_release.py`` is the only
builder, and this verifier consumes the bytes that builder attested to. An
operation this run could not perform is recorded as an open claim with its
reason rather than omitted, because a receipt that is silent about a scenario
reads exactly like one that passed it.

The run never touches the operator's Daecore home, daemon, model cache, host
configuration, or keychain. Its child environments are built from an allow-list
rather than inherited, its state lives under one sentinel-marked root, and it
uses the machine-derived key tier so that no keychain entry is ever written —
which also means it records integration-only key-storage evidence and cannot
satisfy a release profile's platform key-storage requirement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_release as release_custody  # noqa: E402
from installation_verifier import runner, sandbox  # noqa: E402
from installation_verifier.receipt import (  # noqa: E402
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    STATUS_UNDRIVEN,
    Receipt,
)

# Every distribution this profile owes, grouped by what would stop it. Named
# here rather than left implicit in the call sequence: a measurement that is
# neither recorded nor opened vanishes from the receipt, and an absent row reads
# exactly like one that was never an obligation.
BASELINE_MEASUREMENTS = ('status_warm', 'memory_write_ack', 'version_probe')
INDEX_DERIVED_MEASUREMENTS = (
    'recall_cold',
    'recall_warm',
    'composed_operation',
    'refresh_noop',
    'delta_refresh',
    'full_refresh',
)
UNDRIVEN_MEASUREMENTS = ('daemon_restart',)
MEASUREMENT_OBLIGATIONS = (
    *BASELINE_MEASUREMENTS,
    *INDEX_DERIVED_MEASUREMENTS,
    *UNDRIVEN_MEASUREMENTS,
)


def _positive_int(value: str) -> int:
    """Argparse type for a sample count that cannot create an empty run."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('must be a positive integer') from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return parsed


def _exception_summary(exc: BaseException) -> str:
    """Describe an abort without copying its possibly private message."""
    message = str(exc)
    digest = hashlib.sha256(message.encode('utf-8', errors='replace')).hexdigest()
    return (
        f'{type(exc).__name__}; message_sha256={digest}; '
        f'message_chars={len(message)}'
    )


def _say(message: str) -> None:
    """Print a summary line that a legacy console encoding cannot kill.

    Daecore's own output carries box-drawing and status glyphs, and a Windows
    console still defaults to cp1252. A verifier whose last act is to crash
    while reporting its verdict would destroy the run it just completed.
    """
    encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
    safe = message.encode(encoding, 'replace').decode(encoding, 'replace')
    sys.stdout.write(safe + '\n')
    sys.stdout.flush()


def _bound_artifact(packages: Path, entry: dict, kind: str) -> Path:
    """Resolve one manifest entry to a file whose bytes the manifest attests.

    Named, then verified, then used. Globbing the directory would install
    whatever file happened to sit beside a stale manifest while the receipt
    recorded the manifest's digest for it — the verifier would then attest to
    bytes it never ran.
    """
    filename = entry.get('filename')
    if not filename:
        raise SystemExit(f'custody manifest names no {kind} filename')
    path = packages / str(filename)
    if not path.is_file():
        raise SystemExit(f'custody manifest names a missing {kind}: {path}')

    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != entry.get('sha256'):
        raise SystemExit(
            f'{kind} bytes do not match the custody manifest: '
            f'manifest {entry.get("sha256")}, file {actual}'
        )
    size = entry.get('size')
    if size is not None and path.stat().st_size != size:
        raise SystemExit(
            f'{kind} size does not match the custody manifest: '
            f'manifest {size}, file {path.stat().st_size}'
        )
    return path


def _resolve_artifacts(manifest_path: Path) -> tuple[Path, Path, dict]:
    """Read the custody manifest and bind the exact bytes it attests to."""
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'custody manifest is unreadable: {exc}') from exc
    packages = manifest_path.parent / 'packages'
    problems = release_custody.verify_bundle(payload, packages)
    if problems:
        summary = '; '.join(problems[:8])
        if len(problems) > 8:
            summary += f'; and {len(problems) - 8} more problem(s)'
        raise SystemExit(f'custody manifest or artifact bundle is invalid: {summary}')
    artifacts = payload.get('artifacts') or {}
    wheel = _bound_artifact(packages, artifacts.get('wheel') or {}, 'wheel')
    sdist = _bound_artifact(packages, artifacts.get('sdist') or {}, 'source archive')
    return wheel, sdist, payload


def _artifact_digests(
    payload: dict,
    *,
    manifest_path: Path,
) -> dict[str, object]:
    """The custody facts the receipt must carry to be worth anything."""
    artifacts = payload.get('artifacts') or {}
    source = payload['source']
    release = payload['release']
    digests: dict[str, object] = {
        'builder_contract': payload['builder_contract'],
        'manifest_version': payload['manifest_version'],
        'package_version': payload['package']['version'],
        'source_revision': source['revision'],
        'source_dirty': source['dirty'],
        'production_eligible': release['production_eligible'],
        'release_tag': release['release_tag'],
        'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    digests.update({
        f'{name}_sha256': (artifacts.get(name) or {})['sha256']
        for name in ('wheel', 'sdist')
        if (artifacts.get(name) or {}).get('sha256')
    })
    identity = (payload.get('runtime_payload') or {}).get('identity')
    if identity:
        digests['runtime_payload_identity'] = identity
    return digests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--manifest',
        type=Path,
        default=Path('dist/release-custody.json'),
        help='Custody manifest emitted by scripts/build_release.py.',
    )
    parser.add_argument(
        '--pipx-python',
        type=Path,
        required=True,
        help='Interpreter that owns a pipx installation. Must not be the '
             'operator user-site pipx: the sandbox redirects APPDATA, which '
             'moves the user-site root out from under it.',
    )
    parser.add_argument(
        '--receipt',
        type=Path,
        default=Path('dist/installation-verification.json'),
        help='Where to write the receipt.',
    )
    parser.add_argument(
        '--profile',
        default='local-windows-integration',
        help='Receipt profile label.',
    )
    parser.add_argument(
        '--keep-sandbox',
        action='store_true',
        help='Retain the sandbox for diagnosis instead of removing it.',
    )
    parser.add_argument(
        '--repeats',
        type=_positive_int,
        default=5,
        help='Samples per warm measurement.',
    )
    args = parser.parse_args(argv)

    manifest = args.manifest.resolve()
    if not manifest.is_file():
        raise SystemExit(f'no custody manifest at {manifest}')
    wheel, sdist, payload = _resolve_artifacts(manifest)

    box = sandbox.create()
    try:
        receipt = Receipt(
            path=args.receipt.resolve(),
            profile=args.profile,
            run_id=box.run_id,
            started_at=runner.utc_stamp(),
            roles=box.roles(),
        )
    except BaseException:
        sandbox.remove(box)
        raise
    leaked = sandbox.assert_no_ambient_leak()
    receipt.environment_policy(
        ambient_daecore_variables_dropped=leaked,
        key_storage='machine-derived tier; integration-only evidence',
        model_cache='cold sandbox-owned',
        daemon_port=box.port,
        control_root_is_home_sibling=box.control.parent == box.home.parent,
        pipx_shape_preserved=box.pipx_home.name == 'pipx',
    )
    receipt.artifact(
        manifest=str(manifest.name),
        wheel=wheel.name,
        sdist=sdist.name,
        **_artifact_digests(payload, manifest_path=manifest),
    )

    drive = runner.Runner(box, receipt)
    _say(f'sandbox: {box.root}')
    _say(f'receipt: {args.receipt}')

    try:
        installed = drive.install_exact_wheel(wheel, args.pipx_python.resolve())
        if installed.status != STATUS_PASSED:
            # Everything downstream needs the installed console script, so the
            # remaining obligations are declared open rather than attempted and
            # reported as unrelated failures.
            receipt.open_claim(
                name='installed_system_scenarios',
                status=STATUS_NOT_RUN,
                reason='the exact wheel could not be installed',
            )
        else:
            drive.verify_installed_distribution(
                expected_version=str(payload['package']['version'])
            )
            drive.prove_not_shadowed()
            drive.prove_payload_equivalence(manifest)
            index_published = _exercise_lifecycle(drive, args)
            _measure_envelope(drive, args, index_published=index_published)
    except BaseException as exc:
        # The traceback goes to a console nobody keeps. Without this the
        # receipt — the only durable record — would seal whatever verdict the
        # steps completed so far implied, which for an early abort is `passed`.
        drive.record(
            'run_aborted',
            status=STATUS_FAILED,
            detail=_exception_summary(exc),
        )
        args.keep_sandbox = True
        raise
    finally:
        # One finish, always: a run killed part-way still leaves a receipt whose
        # last recorded step names the boundary it reached.
        verdict = _finish(receipt, drive, box, args)
    return verdict


def _exercise_lifecycle(drive: runner.Runner, args: argparse.Namespace) -> bool:
    """Drive the operator-facing lifecycle and read every result back.

    Returns whether an index was built and proved readable, which is the one
    fact the measurement phase must not re-derive for itself.
    """
    box = drive.box
    runner.workspace_seed(box.workspace)

    version = drive.run('--version')
    drive.step(
        'version', version, proof=version.stdout.strip() or 'reported a version'
    )

    # Bootstrap. Recorded as degraded rather than fatal because a failure here
    # must not hide everything downstream — the whole point of installing is to
    # find out which later steps still work.
    install = drive.run('install', '--yes', '--host', 'agents_md', timeout=2400)
    drive.step(
        'daecore_install',
        install,
        required=False,
        proof='install completed',
    )

    status = drive.run('status')
    drive.step('status', status, proof='status read the sandbox home')

    remember = drive.run(
        'remember',
        'The zarvintel handshake reconciles quorum drift between ledger replicas.',
    )
    drive.step(
        'memory_write',
        remember,
        proof='a durable memory was written',
        data={'store_provisioned_after_write': drive.store_provisioned()},
    )
    if remember.ok and not drive.store_provisioned():
        drive.record(
            'memory_write_readback',
            status=STATUS_FAILED,
            detail='remember exited zero but provisioned no store',
        )

    # `--all` because the bare verb renders a composition dashboard rather than
    # records: asserting content against that surface would fail on a healthy
    # installation, and accepting its exit code would prove nothing.
    listing = drive.run('memory', 'map', '--all')
    drive.step(
        'memory_read_back',
        listing,
        required=False,
        proof='the written memory is readable through the public surface',
    )
    drive.assert_names(
        'memory_read_back_content',
        listing,
        'zarvintel',
        why='the memory just written is not in what the listing returned',
    )

    doctor = drive.run('doctor', timeout=1200)
    drive.step('doctor', doctor, required=False, proof='doctor completed')

    _exercise_custody(drive)

    free_mb = runner.free_memory_mb()
    drive.receipt.environment_policy(free_memory_mb_at_measurement=free_mb)
    # The product's own residency gate knows the active provider, reserves, and
    # build class. A verifier-side RAM constant would be a shadow policy that can
    # disagree with it, especially on an accelerated runtime, so drive the public
    # commands and let their governed refusal be the evidence.
    absorb = drive.run('absorb', '--yes', timeout=2400)
    drive.step('absorb', absorb, required=False, proof='workspace absorbed')
    refresh = drive.run('refresh', timeout=3600)
    drive.step('refresh', refresh, required=False, proof='index published')
    published = drive.run('reports', 'stats')
    drive.step(
        'index_published',
        published,
        required=False,
        proof='the published index is readable',
    )
    index_published = refresh.ok and published.ok
    if not index_published:
        drive.receipt.open_claim(
            name='index_build_and_recall',
            status=STATUS_NOT_RUN,
            reason='public absorb and refresh did not yield a readable index',
        )

    footprint = runner.directory_bytes(box.home)
    drive.record(
        'disk_footprint',
        status=STATUS_PASSED,
        detail=f'{round(footprint / (1024 * 1024), 1)} MB under the sandbox home',
        data={'home_bytes': footprint},
    )
    return index_published


def _exercise_custody(drive: runner.Runner) -> None:
    """Checkpoint, restore, and prune through the installed console commands.

    Restore is run against the sandbox's own home, and its result is read back
    rather than inferred from the exit status: a restore that returns zero and
    leaves no readable store is the exact failure this step exists to catch.
    """
    box = drive.box
    checkpoint_dir = box.root / 'checkpoint'

    backup = drive.run(
        'store', 'backup', str(checkpoint_dir), timeout=1200
    )
    made = backup.ok and checkpoint_dir.is_dir()
    drive.step(
        'checkpoint_create',
        backup,
        required=False,
        proof='a canonical checkpoint directory was written',
        data={'checkpoint_written': made},
    )
    if backup.ok and not made:
        drive.record(
            'checkpoint_create_readback',
            status=STATUS_FAILED,
            detail='backup exited zero but wrote no checkpoint directory',
        )

    if made:
        restore = drive.run(
            'store', 'restore', str(checkpoint_dir), '--force',
            timeout=1200,
        )
        store_present = drive.store_provisioned()
        drive.step(
            'checkpoint_restore',
            restore,
            required=False,
            proof='the checkpoint restored over the live sandbox home',
            data={'store_present_after_restore': store_present},
        )
        if restore.ok and not store_present:
            # A refusal that rolls back is a pass for this step; a restore that
            # reports success over an empty home is the failure the step exists
            # to catch, and recording it only as data would not catch it.
            drive.record(
                'checkpoint_restore_readback',
                status=STATUS_FAILED,
                detail='restore exited zero but left no store behind',
            )
        after = drive.run('memory', 'map', '--all')
        drive.step(
            'post_restore_read',
            after,
            required=False,
            proof='memory is readable after the restore',
        )
        # A restore that refused and rolled back must leave the pre-restore
        # memory in place; one that silently emptied the store would otherwise
        # exit zero here with nothing to show.
        drive.assert_names(
            'post_restore_content',
            after,
            'zarvintel',
            why='the restore left a readable store without the memory it held',
        )

    prune = drive.run('store', 'prune')
    drive.step(
        'prune_dry_run',
        prune,
        required=False,
        proof='reclaimable artifacts are reported without deleting by default',
    )

    forget = drive.run('store', 'forget', '--help')
    drive.step(
        'forget_surface',
        forget,
        required=False,
        proof='the forget surface is reachable from the installed package',
    )


def _close_measurements(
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
    _close_measurements(
        drive,
        MEASUREMENT_OBLIGATIONS,
        'this profile defines no scenario that drives it',
        status=STATUS_UNDRIVEN,
    )


def _measure_envelope(
    drive: runner.Runner, args: argparse.Namespace, *, index_published: bool
) -> None:
    """Bank distributions for what this run could actually observe.

    ``index_published`` is decided once, by the lifecycle phase that either
    built an index or declined to. Re-reading free memory here would let the
    two phases disagree: memory dipping between them would leave a published
    index with its recall obligations recorded as never run.
    """
    drive.measure(
        'status_warm',
        args=('status',),
        repeats=args.repeats,
        cost_class='warm',
        notes='steady-state read of installation and workspace state',
    )
    drive.measure(
        'memory_write_ack',
        args=(
            'remember',
            'The marbeck coefficient measures retrieval spread across shards.',
        ),
        repeats=args.repeats,
        cost_class='warm',
        notes='public memory-write acknowledgement, model-free',
    )
    drive.measure(
        'version_probe',
        args=('--version',),
        repeats=args.repeats,
        cost_class='cold',
        notes='process start plus import cost of the installed package; the '
              'floor under every other command',
    )

    if not index_published:
        _close_measurements(
            drive,
            INDEX_DERIVED_MEASUREMENTS,
            'requires a published index; see the index_build_and_recall claim',
        )
        _close_all_remaining(drive)
        return

    # Before any recall is timed, prove recall returns the seeded document at
    # all: a search that finds nothing exits zero, and its timings would bank
    # as a clean distribution over an empty result.
    drive.assert_names(
        'recall_returns_the_seeded_document',
        drive.run('search', 'zarvintel handshake quorum drift'),
        'zarvintel',
        why='recall exited zero without returning the seeded document',
    )
    drive.measure(
        'recall_cold',
        args=('search', 'zarvintel handshake quorum drift'),
        repeats=1,
        cost_class='cold',
        notes='first recall against fresh state; includes model load',
    )
    drive.measure(
        'recall_warm',
        args=('search', 'zarvintel handshake quorum drift'),
        repeats=args.repeats,
        cost_class='warm',
        notes='steady-state recall after the model is resident',
    )
    drive.measure(
        'refresh_noop',
        args=('refresh',),
        repeats=1,
        cost_class='warm',
        notes='cache-aware no-change refresh over an already-published index',
    )
    _close_all_remaining(drive)


def _finish(receipt: Receipt, drive: runner.Runner, box: sandbox.Sandbox, args) -> int:
    # Closed here rather than at the end of the measurement phase, because the
    # phase is skipped entirely when the install fails or a step raises — the
    # two runs whose obligations most need naming.
    _close_all_remaining(drive)
    # `install` readiness can start a daemon. Stop it through the installed
    # public lifecycle command, whose sandboxed home/control roots identify the
    # owned process. Never infer process ownership from the port and kill it.
    if box.daecore_exe.is_file():
        stopped = drive.run('disable', timeout=300)
        drive.step(
            'sandbox_daemon_shutdown',
            stopped,
            proof='the public lifecycle stopped and fenced the sandbox daemon',
        )

    # The independent read-back: even a successful lifecycle exit is not proof
    # that the listener is gone. A survivor also makes removal partial on
    # Windows, so it remains a hard failure.
    listening = sandbox.port_in_use(box.port)
    drive.record(
        'no_daemon_left_listening',
        status=STATUS_PASSED if not listening else STATUS_FAILED,
        detail=(
            f'nothing is listening on the run port {box.port}'
            if not listening
            else f'a process is still listening on the run port {box.port}; '
                 'stop it before reusing this host'
        ),
    )
    if args.keep_sandbox:
        _say(f'sandbox retained at {box.root}')
        drive.record(
            'sandbox_retained',
            status=STATUS_DEGRADED,
            detail='the operator retained <sandbox_root> for diagnosis',
        )
    else:
        try:
            sandbox.remove(box)
        except sandbox.SandboxError as exc:
            # Recorded, not just printed: debris left on the operator's machine
            # is a fact about the run, and stderr is not the durable record.
            drive.record(
                'sandbox_removed', status=STATUS_FAILED, detail=str(exc)
            )
            print(f'sandbox cleanup refused: {exc}', file=sys.stderr)
        else:
            drive.record(
                'sandbox_removed',
                status=STATUS_PASSED,
                detail='the sentinel-owned sandbox was fully removed',
            )

    # Sealed last, so teardown — the phase that can strand a live daemon or
    # leave debris on the operator's machine — is inside the verdict rather
    # than after it.
    verdict = receipt.finish(finished_at=runner.utc_stamp())
    leaks = receipt.payload.get('leaked_operator_paths') or []
    if leaks:
        print(
            'REFUSING to treat this receipt as publishable: it names an '
            f'operator-owned path ({leaks})',
            file=sys.stderr,
        )
    _say(f'verdict: {verdict}')
    for row in receipt.payload['steps']:
        if row['status'] in {STATUS_FAILED, STATUS_DEGRADED}:
            _say(f"  {row['status']}: {row['name']} -- {row.get('detail', '')[:160]}")
    for claim in receipt.payload['open_claims']:
        _say(f"  open: {claim['name']} -- {claim['reason'][:160]}")
    # Only a clean run exits zero. A degraded run is one where something the
    # profile drives did not work, and an exit status that cannot express that
    # is the same silent-success problem the receipt exists to prevent.
    return 0 if verdict == STATUS_PASSED else 1


if __name__ == '__main__':
    raise SystemExit(main())
