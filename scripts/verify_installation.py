#!/usr/bin/env python3
"""Verify a built Daecore artifact as an installed system.

    python scripts/verify_installation.py --profile quick
    python scripts/verify_installation.py --profile update --baseline-manifest PATH \\
        --installed-runtime RUNTIME_DIR
    python scripts/verify_installation.py --profile release --keep-sandbox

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
configuration, or keychain; ``--installed-runtime`` only reads the named
runtime's package files, to prove the update baseline reproduces them. The
update profile moves the baseline into a managed runtime through its own
update, as installed, then forces a rollback at every switch boundary before
the update's decision and requires that runtime to be selected again and to
serve unchanged state. Its child environments are built from an allow-list
rather than inherited, its state lives under one sentinel-marked root, and it
blocks the operator's OS keychain. The explicit ``--macos-keychain`` lane is
restricted to a disposable GitHub-hosted Mac and restores its sandbox preferences
after using an owned keychain. Quick and update may otherwise use the explicit
weak development fallback; release requires strong-key readback.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import build_release as release_custody  # noqa: E402
from installation_verifier import (  # noqa: E402
    profiles,
    runner,
    sandbox,
    scenarios,
    tooling,
)
from installation_verifier.receipt import (  # noqa: E402
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    STATUS_UNDRIVEN,
    Receipt,
)

from daecore.runtime_contracts import runtime_modes  # noqa: E402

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
DAEMON_MEASUREMENTS = ('daemon_restart',)
# Banked by the cold launcher probe inside the daemon lifecycle, after the kill
# switch has proven the port free and enable has lifted the fence.
COLD_START_MEASUREMENTS = ('recall_cold',)
MEASUREMENT_OBLIGATIONS = (
    *profiles.resolve(profiles.RELEASE).measurements,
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


def verifier_closure_sha256() -> str:
    """Bind verifier scripts and the source package used for test admission."""
    root = Path(__file__).resolve().parents[1]
    members = [Path(__file__).resolve(), root / 'scripts/build_release.py',
               *sorted((root / 'scripts/installation_verifier').rglob('*.py')),
               *sorted((root / 'src/daecore').rglob('*.py'))]
    digest = hashlib.sha256()
    for path in members:
        name = path.relative_to(root).as_posix().encode('utf-8')
        digest.update(len(name).to_bytes(8, 'big') + name)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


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


def _tooling_root(path: Path | None) -> Path:
    """The verifier's private tooling folder, or an exit that names the fix."""
    try:
        return tooling.ensure_root(path)
    except tooling.ToolingCustodyError as exc:
        raise SystemExit(
            "Other accounts can open the verifier's tooling folder\n"
            f'  {exc.path}\n'
            "  fix: remove other accounts' access to that folder, then run the verifier again"
        ) from exc
    except tooling.ToolingError as exc:
        raise SystemExit(str(exc)) from exc


def _resolve_artifacts(manifest_path: Path, *, baseline: bool = False) -> tuple[Path, Path, dict]:
    """Read the custody manifest and bind the exact bytes it attests to.

    A baseline skips this release's required runtime payload and build
    inputs; both are held to custody, archive hygiene, version identity and
    wheel/sdist parity.
    """
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'custody manifest is unreadable: {exc}') from exc
    packages = manifest_path.parent / 'packages'
    problems = release_custody.verify_bundle(payload, packages, require_contents=not baseline)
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


def _json_object(outcome: runner.Outcome) -> dict[str, object] | None:
    """Parse one command-owned JSON object, never prose or a JSON scalar."""
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--manifest',
        type=Path,
        default=Path('dist/release-custody.json'),
        help='Custody manifest emitted by scripts/build_release.py.',
    )
    parser.add_argument(
        '--dependency-wheel', type=Path, action='append', default=[],
        help='Exact candidate dependency wheel; also used for the baseline unless separately supplied.',
    )
    parser.add_argument(
        '--baseline-dependency-wheel', type=Path, action='append', default=[],
        help='Exact predecessor dependency wheel for the update profile; repeat for distinct packages.',
    )
    parser.add_argument(
        '--pipx-python',
        type=Path,
        help='Optional interpreter that owns pipx. By default the verifier '
             'provisions and reuses its own pinned pipx environment.',
    )
    parser.add_argument('--installer', choices=('pipx', 'uv'), default='pipx',
                        help='Persistent tool installer to qualify (default: pipx).')
    parser.add_argument('--python-version', choices=('3.12', '3.13', '3.14'),
                        help='Tool interpreter; the installer downloads it when missing.')
    parser.add_argument(
        '--tooling-root',
        type=Path,
        default=tooling.DEFAULT_ROOT,
        help='Persistent sentinel-owned root for pinned pipx and verified '
             'model blobs (default: %(default)s).',
    )
    parser.add_argument(
        '--baseline-manifest',
        type=Path,
        help='Explicit supported-baseline custody manifest. Required only '
             'for the update profile.',
    )
    parser.add_argument(
        '--installed-runtime',
        type=Path,
        help="The operator's installed runtime directory the baseline must "
             'reproduce; read only, never started. Update profile only.',
    )
    parser.add_argument(
        '--candidate-source',
        type=Path,
        default=sandbox.repository_root(),
        help='Exact source tree the update profile promotes (default: the '
             'current repository).',
    )
    parser.add_argument(
        '--receipt',
        type=Path,
        help='Where to write the receipt. The default is a unique run-id path '
             'under dist/.',
    )
    parser.add_argument(
        '--profile',
        choices=profiles.names(),
        default=profiles.QUICK,
        help='Closed verification contract (default: %(default)s).',
    )
    parser.add_argument(
        '--keep-sandbox',
        action='store_true',
        help='Retain the sandbox for diagnosis instead of removing it.',
    )
    parser.add_argument(
        '--update-crash-at', choices=scenarios.UPDATE_CRASH_BOUNDARIES,
        help='Interrupt the candidate at one durable boundary, then require normal update recovery in this fresh sandbox.',
    )
    parser.add_argument(
        '--accelerator', choices=runtime_modes(), default='cpu',
        help='Expected mode for release or update qualification (default: cpu).',
    )
    parser.add_argument('--macos-keychain', action='store_true',
                        help='Use an isolated strong keychain on a disposable GitHub-hosted Mac.')
    parser.add_argument(
        '--repeats',
        type=_positive_int,
        default=5,
        help='Samples per warm measurement.',
    )
    args = parser.parse_args(argv)
    explicit_receipt = args.receipt is not None
    profile = profiles.resolve(args.profile)
    if args.update_crash_at and not profile.accepts_crash_boundary:
        parser.error(f'--update-crash-at requires --profile {profiles.choices("accepts_crash_boundary")}')
    if args.accelerator != 'cpu' and not profile.accepts_accelerator:
        parser.error(f'--accelerator requires --profile {profiles.choices("accepts_accelerator")} '
                     'for accelerated qualification')
    if args.macos_keychain:
        from installation_verifier.keychain import require_disposable_mac

        require_disposable_mac()
    args.measurement_obligations = profile.measurements
    baseline_profiles = profiles.choices('requires_baseline')
    if profile.requires_baseline and args.baseline_manifest is None:
        parser.error(f'--profile {profile.name} requires --baseline-manifest')
    if not profile.requires_baseline and args.baseline_manifest is not None:
        parser.error(f'--baseline-manifest is accepted only by --profile {baseline_profiles}')
    if not profile.requires_baseline and args.installed_runtime is not None:
        parser.error(f'--installed-runtime is accepted only by --profile {baseline_profiles}')
    if not profile.requires_baseline and args.baseline_dependency_wheel:
        parser.error(f'--baseline-dependency-wheel is accepted only by --profile {baseline_profiles}')
    if args.baseline_dependency_wheel and not args.dependency_wheel:
        parser.error('--baseline-dependency-wheel requires --dependency-wheel for the candidate')
    # A baseline profile proves its baseline is the installed runtime; without
    # one it cannot pass, so it refuses now rather than after the whole run.
    if profile.requires_baseline and args.installed_runtime is None:
        parser.error(f'--profile {profile.name} requires --installed-runtime')
    if args.installed_runtime is not None and not args.installed_runtime.is_dir():
        parser.error(f'no installed runtime directory at {args.installed_runtime}')

    manifest = args.manifest.resolve()
    if not manifest.is_file():
        raise SystemExit(f'no custody manifest at {manifest}')
    wheel, sdist, payload = _resolve_artifacts(manifest)
    baseline: tuple[Path, Path, dict] | None = None
    if args.baseline_manifest is not None:
        baseline_manifest = args.baseline_manifest.resolve()
        if not baseline_manifest.is_file():
            raise SystemExit(f'no baseline custody manifest at {baseline_manifest}')
        baseline = _resolve_artifacts(baseline_manifest, baseline=True)

    tooling_root = _tooling_root(args.tooling_root)
    box = sandbox.create(retained=args.keep_sandbox, installer=args.installer)
    sandbox.write_product_authority(
        box,
        keep_daemon_running=profile.keeps_daemon_running,
    )
    if args.receipt is None:
        args.receipt = Path('dist') / (
            f'installation-verification-{profile.name}-{box.run_id}.json'
        )
    operator_roots = [
        str(Path(sys.prefix).resolve()),
        str(manifest.parent),
        str(args.candidate_source.resolve()),
    ]
    if args.baseline_manifest is not None:
        operator_roots.append(str(args.baseline_manifest.resolve().parent))
    ambient_launcher = shutil.which('daecore')
    if ambient_launcher:
        launcher_path = Path(ambient_launcher).resolve()
        operator_roots.append(str(launcher_path.parent.parent))
    if args.pipx_python is not None:
        operator_roots.append(str(args.pipx_python.resolve().parent.parent))
    try:
        receipt = Receipt(
            path=args.receipt.resolve(),
            profile=args.profile,
            required_scenarios=profile.required_scenarios(
                crash_at=args.update_crash_at,
                macos_keychain=args.macos_keychain,
                accelerator=args.accelerator,
            ),
            run_id=box.run_id,
            started_at=runner.utc_stamp(),
            roles={
                **box.roles(),
                str(tooling_root): 'verifier_tooling',
            },
            operator_roots=tuple(operator_roots),
            trusted_roots=(str(tooling_root), str(box.root)),
            lock_path=(
                tooling.receipt_lock_path(tooling_root, args.receipt.resolve())
                if explicit_receipt
                else None
            ),
            path_is_unique=not explicit_receipt,
        )
    except BaseException:
        sandbox.remove(box)
        raise
    receipt.artifact(
        verifier_closure_sha256=verifier_closure_sha256(),
        update_crash_boundary=args.update_crash_at,
        requested_accelerator=args.accelerator,
        candidate_manifest=str(manifest.name),
        candidate_wheel=wheel.name,
        candidate_sdist=sdist.name,
        **{
            f'candidate_{key}': value
            for key, value in _artifact_digests(
                payload, manifest_path=manifest,
            ).items()
        },
    )
    if baseline is not None:
        baseline_wheel, baseline_sdist, baseline_payload = baseline
        baseline_digests = _artifact_digests(
            baseline_payload,
            manifest_path=args.baseline_manifest.resolve(),
        )
        receipt.artifact(
            baseline_manifest=args.baseline_manifest.resolve().name,
            baseline_wheel=baseline_wheel.name,
            baseline_sdist=baseline_sdist.name,
            baseline_version=str(baseline_payload['package']['version']),
            **{
                f'baseline_{key}': value
                for key, value in baseline_digests.items()
            },
        )

    test_launch = ExitStack()
    drive = runner.Runner(
        box,
        receipt,
        allow_weak_encryption=profile.allow_weak_encryption and not args.macos_keychain,
    )
    drive.failure_transcript_path = tooling.diagnostic_path(tooling_root, box.run_id)
    _say(f'sandbox: {box.root}')
    _say(f'receipt: {args.receipt}')

    exercised = _ExerciseResult()
    try:
        # Only this supervisor imports source test support. Measured children
        # retain their allow-listed environment and installed entry points.
        from daecore.testing import launch

        expected_support = Path(__file__).resolve().parents[1] / 'src/daecore/testing/launch.py'
        if Path(launch.__file__).resolve() != expected_support:
            raise RuntimeError('test support was imported from a different source tree')
        drive.test_admission = test_launch.enter_context(launch.activate(box.root.parent))
        if args.macos_keychain:
            from installation_verifier.keychain import DisposableKeychain

            drive.macos_keychain = DisposableKeychain(box.root, environment=drive.child_environment())
            test_launch.callback(drive.macos_keychain.close)
            drive.record('macos_keychain_isolated', status=STATUS_PASSED,
                         detail='owned keychain is the exclusive sandbox default and search list')
        drive.bind_dependency_wheels(
            args.baseline_dependency_wheel or args.dependency_wheel,
            artifact_role='baseline' if args.baseline_dependency_wheel else 'candidate',
        )
        with tooling.ensure_installer(args.installer, tooling_root, args.pipx_python) as installer_runtime:
            leaked = sandbox.assert_no_ambient_leak()
            receipt.environment_policy(
                ambient_daecore_variables_dropped=leaked,
                key_storage=(
                    'strong backend required; disposable macOS keychain'
                    if args.macos_keychain else
                    'strong backend required; operator keychain blocked'
                    if not profile.allow_weak_encryption
                    else 'weak fallback allowed; operator keychain blocked'
                ),
                model_cache=(
                    'verifier-owned content-addressed warm cache'
                    if profile.use_model_blob_cache
                    else 'cold sandbox-owned'
                ),
                package_cache='cold sandbox-owned and removed with the run',
                installer=args.installer,
                installer_version=installer_runtime.version,
                installer_python=installer_runtime.python_version,
                installer_managed=installer_runtime.managed,
                requested_python=args.python_version,
                daemon_port=box.port,
                control_root_is_home_sibling=box.control.parent == box.home.parent,
            )
            if profile.use_model_blob_cache:
                seeded = tooling.seed_model_blobs(tooling_root, box.models_home)
                drive.record(
                    'model_blob_cache_seeded',
                    status=(
                        STATUS_PASSED if seeded.rejected == 0 else STATUS_FAILED
                    ),
                    detail=(
                        f'{seeded.files} digest-checked model blobs transferred; '
                        'the candidate must hash them and mint fresh receipts'
                    ),
                    data=seeded.as_dict(),
                )
            install_wheel = baseline[0] if baseline is not None else wheel
            install_payload = baseline[2] if baseline is not None else payload
            installed_role = 'baseline' if baseline is not None else 'candidate'
            installed = drive.install_exact_wheel(
                install_wheel,
                installer_runtime.python,
                artifact_role=installed_role,
                python_request=args.python_version,
            )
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
                artifact_role=installed_role,
                expected_version=str(install_payload['package']['version'])
            )
            drive.prove_not_shadowed(artifact_role=installed_role, expected_python=args.python_version)
            if args.macos_keychain:
                # Distinguish native keychain access from later daemon/relay
                # startup. This synthetic credential never provisions a product key.
                probe = (
                    "import keyring, secrets\n"
                    "service = 'daecore-installation-verifier'\n"
                    "account = secrets.token_hex(16)\n"
                    "value = secrets.token_hex(32)\n"
                    "keyring.set_password(service, account, value)\n"
                    "assert keyring.get_password(service, account) == value\n"
                    "keyring.delete_password(service, account)\n"
                    "assert keyring.get_password(service, account) is None\n"
                    "print('native macOS keychain roundtrip passed')\n"
                )
                checked = drive.probe_python(probe, timeout=20)
                drive.step('macos_keychain_roundtrip', checked,
                           proof='installed Python stored, read and removed an isolated native credential')
                if not checked.ok:
                    raise RuntimeError('installed Python could not use the isolated native keychain')
            # Prove the artifact this run installed came from its custody manifest.
            if baseline is None:
                drive.prove_payload_equivalence(
                    manifest,
                    artifact_role='candidate',
                    source_root=args.candidate_source,
                )
            else:
                drive.prove_payload_equivalence(
                    args.baseline_manifest.resolve(),
                    artifact_role='baseline',
                    compare_source=False,
                )
                scenarios.record_baseline_matches_installed_runtime(
                    drive, args.installed_runtime,
                )
            _EXERCISES[profile.name](
                drive, args, exercised, manifest=manifest, payload=payload, baseline=baseline,
                tooling_root=tooling_root,
            )
    except BaseException as exc:
        # The traceback goes to a console nobody keeps. Without this the
        # receipt — the only durable record — would seal whatever verdict the
        # steps completed so far implied, which for an early abort is `passed`.
        try:
            sandbox.retain(box)
            args.keep_sandbox = True
        except sandbox.SandboxError as retain_exc:
            drive.record(
                'sandbox_auto_retain_failed',
                status=STATUS_FAILED,
                detail=_exception_summary(retain_exc),
            )
        drive.record(
            'run_aborted',
            status=STATUS_FAILED,
            detail=_exception_summary(exc),
        )
        raise
    finally:
        # One finish, always: a run killed part-way still leaves a receipt whose
        # last recorded step names the boundary it reached.
        try:
            verdict = _finish(
                receipt,
                drive,
                box,
                args,
                tooling_root=tooling_root,
                publish_model_cache=(profile.use_model_blob_cache and exercised.cacheable),
                model_blobs=exercised.model_blobs,
            )
        except BaseException as exc:
            # Finalization itself is evidence. Preserve the original failure
            # class, seal whatever was recorded, and retain any run root that
            # still exists instead of losing the state needed to diagnose it.
            if box.root.exists():
                try:
                    sandbox.retain(box)
                    args.keep_sandbox = True
                except sandbox.SandboxError:
                    pass
            try:
                drive.record(
                    'finalization_aborted',
                    status=STATUS_FAILED,
                    detail=_exception_summary(exc),
                )
            finally:
                if receipt.payload.get('finished_at') is None:
                    receipt.finish(finished_at=runner.utc_stamp())
            raise
        finally:
            try:
                test_launch.close()
            finally:
                receipt.close()
    return verdict


@dataclasses.dataclass
class _ExerciseResult:
    """What a profile's exercise has established so far.

    The exercise records each fact as soon as it is known, so finalization
    still reads it when a later step raises.
    """

    #: Whether finalization may publish the run's models to the warm cache.
    cacheable: bool = False
    #: Where finalization reads those models when the home no longer holds them.
    model_blobs: Path | None = None


def _remove_completely(
    drive: runner.Runner, args: argparse.Namespace, *, tooling_root: Path, passed: bool, reason: str,
) -> None:
    """End a passed exercise as a user leaves: purge, then remove the package.

    A failed exercise skips the removal and leaves its obligations open with
    the reason, so a sandbox kept with ``--keep-sandbox`` still holds the
    failed installation; the ordinary teardown removes it otherwise.
    """
    if not passed:
        for name in profiles.FULL_REMOVAL_SCENARIOS:
            drive.receipt.open_claim(name=name, status=STATUS_NOT_RUN, reason=reason)
        return
    with tooling.ensure_installer(args.installer, tooling_root, args.pipx_python) as installer_runtime:
        scenarios.exercise_full_removal(drive, installer_python=installer_runtime.python)


def _keep_model_blobs(box: sandbox.Sandbox) -> Path | None:
    """Copy the model blobs out of the home the purge deletes, for publication."""
    source = box.models_home / 'blobs' / 'sha256'
    if not source.is_dir():
        return None
    kept = box.root / 'model-cache'
    shutil.copytree(source, kept / 'blobs' / 'sha256')
    return kept


def _exercise_quick(
    drive: runner.Runner, args: argparse.Namespace, result: _ExerciseResult, *, tooling_root: Path,
    **_artifacts,
) -> None:
    passed = scenarios.exercise_quick(drive)
    result.cacheable = passed
    _remove_completely(drive, args, tooling_root=tooling_root, passed=passed,
                       reason='the quick exercise did not pass')


def _exercise_update(
    drive: runner.Runner,
    args: argparse.Namespace,
    result: _ExerciseResult,
    *,
    manifest: Path,
    payload: dict,
    baseline: tuple[Path, Path, dict] | None,
    tooling_root: Path,
) -> None:
    if baseline is None:
        raise RuntimeError('update profile reached execution without its baseline')
    result.cacheable = scenarios.exercise_update(
        drive,
        candidate_manifest=manifest,
        baseline_manifest=args.baseline_manifest,
        candidate_version=str(payload['package']['version']),
        candidate_source=args.candidate_source,
        crash_at=args.update_crash_at,
        accelerator=args.accelerator,
        candidate_dependency_wheels=args.dependency_wheel if args.baseline_dependency_wheel else None,
    )
    if result.cacheable and args.accelerator == 'metal':
        # The baseline this exercise seeded holds the promotaris memory. A
        # mapping that fails revokes the cache; one that raises leaves it.
        result.cacheable = scenarios.record_relevance_mapping(drive, mode='metal', token='promotaris')
    if result.cacheable:
        result.model_blobs = _keep_model_blobs(drive.box)
    _remove_completely(drive, args, tooling_root=tooling_root, passed=result.cacheable,
                       reason='the update exercise did not pass')


def _exercise_release(
    drive: runner.Runner, args: argparse.Namespace, result: _ExerciseResult, *, tooling_root: Path,
    **_artifacts,
) -> None:
    index_published = _exercise_lifecycle(drive, args)
    _measure_envelope(drive, args, index_published=index_published)
    if index_published and args.accelerator == 'metal':
        # The lifecycle wrote and indexed the zarvintel memory.
        scenarios.record_relevance_mapping(drive, mode='metal', token='zarvintel')
    adopted = index_published and scenarios.exercise_removal(drive)
    _remove_completely(drive, args, tooling_root=tooling_root, passed=adopted,
                       reason='the release exercise did not re-adopt its retained memory')


#: How each closed profile is driven. Each exercise records in its result
#: whether the run may publish its models to the warm cache (a release run
#: never does), then removes the installation completely if it passed.
_EXERCISES = {
    profiles.QUICK: _exercise_quick,
    profiles.UPDATE: _exercise_update,
    profiles.RELEASE: _exercise_release,
}


def _exercise_lifecycle(drive: runner.Runner, args: argparse.Namespace) -> bool:
    """Drive the operator-facing lifecycle and read every result back.

    Returns whether an index was built and proved readable, which is the one
    fact the measurement phase must not re-derive for itself.
    """
    box = drive.box
    runner.workspace_seed(box.workspace)

    version = drive.run('--version')
    drive.step(
        'version', version, proof='the installed runtime reported its version'
    )

    # Follow normal first-run setup: it provisions the installation's key before
    # any profile transition can seal a recovery checkpoint. Mac qualification
    # first proves automatic selection, then the explicit same-release choice.
    expected_mode = getattr(args, 'accelerator', 'cpu')
    install = scenarios.setup_installed(drive, '--yes', '--host', 'codex')
    drive.step(
        'daecore_install', install, required=expected_mode == 'metal',
        proof='full setup completed',
    )
    if expected_mode == 'metal' and (not install.ok or not _record_metal_selection(drive, 'auto')):
        return False
    profile = scenarios.setup_installed(drive, '--accelerator', expected_mode)
    drive.step('execution_profile_setup', profile,
               proof=f'same-release {expected_mode} runtime prepared and verified')
    if not profile.ok:
        return False
    if expected_mode == 'metal' and not _record_metal_selection(drive, 'metal'):
        return False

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
        drive.retain_for_diagnosis(remember)
        drive.record(
            'memory_write_readback',
            status=STATUS_FAILED,
            detail='remember exited zero but provisioned no store',
        )

    scenarios.record_memory_readback(drive, name='memory_read_back_content', token='zarvintel',
                                    failure_detail='the committed memory was not delivered within the startup and projection deadline')
    selected = getattr(args, 'profile', None)
    if selected is not None and 'platform_key_storage' in profiles.resolve(selected).scenarios:
        _exercise_platform_key_storage(drive)

    # Before intake: what Doctor says about a home that has been created but
    # holds no index yet. The provisioned reading is taken further down, once
    # there is something for it to diagnose.
    doctor = drive.run('doctor', timeout=2400)
    drive.step(
        'doctor_before_intake',
        doctor,
        required=False,
        proof='full diagnostics completed against a home with no index',
    )

    if not _exercise_update_provenance(drive):
        drive.receipt.open_claim(
            name='post_update_operations',
            status=STATUS_NOT_RUN,
            reason=(
                'the installed runtime did not produce the exact pre-mutation '
                'provenance refusal, so the bytes now serving are not trusted '
                'for later artifact claims; nothing after this step was driven'
            ),
        )
        drive.receipt.open_claim(
            name='index_build_and_recall',
            status=STATUS_NOT_RUN,
            reason=(
                'intake was not attempted against a possibly replaced '
                'runtime; see post_update_operations'
            ),
        )
        return False
    free_mb = runner.free_memory_mb()
    drive.receipt.environment_policy(free_memory_mb_at_measurement=free_mb)
    # The product's own residency gate knows the active provider, reserves, and
    # build class. A verifier-side RAM constant would be a shadow policy that can
    # disagree with it, especially on an accelerated runtime, so drive the public
    # commands and let their governed refusal be the evidence.
    added = drive.run('add', '--yes', timeout=2400)
    drive.step('add', added, required=False, proof='workspace added')
    refresh = drive.run('refresh', timeout=3600)
    drive.step('refresh', refresh, required=False, proof='index published')
    published = drive.run('status', '--json')
    published_chunks = scenarios.published_index_chunks(published)
    if published_chunks is None:
        drive.retain_for_diagnosis(published)
    drive.record(
        'index_published',
        status=STATUS_PASSED if published_chunks is not None else STATUS_DEGRADED,
        detail=(
            f'the contracted status view reports {published_chunks} published file chunks'
            if published_chunks is not None
            else 'the contracted status view reports no positive published index'
        ),
        data={
            **published.receipt_evidence(),
            'published_chunks': published_chunks,
        },
        duration_ms=published.duration_ms,
    )
    # This is a read-back claim, not an inference from the refresh exit. A
    # fresh sandbox cannot have a predecessor generation, and a positive
    # machine-readable count proves what later recall measurements depend on.
    index_published = published_chunks is not None
    if not index_published:
        drive.receipt.open_claim(
            name='index_build_and_recall',
            status=STATUS_NOT_RUN,
            reason='public add and refresh did not yield a readable index',
        )

    # Restore requires registered projection targets. Qualify a successful
    # restore only after ordinary intake established that supported state.
    if index_published and not _exercise_custody(drive):
        drive.receipt.open_claim(
            name='post_recovery_operations', status=STATUS_NOT_RUN,
            reason='interrupted restore left a maintenance barrier; later lifecycle and measurement work was not driven',
        )
        return False

    # These follow intake rather than sitting with the other lifecycle verbs:
    # sync has nothing to reconcile and forget nothing to refuse until a
    # workspace and a memory exist, so driving them earlier would measure an
    # empty installation instead of the behavior.
    operations_unfenced, daemon_ready = _exercise_daemon_lifecycle(
        drive, args, index_published=index_published,
    )
    if index_published and daemon_ready:
        # Check the live provisioned installation after its daemon lifecycle succeeds.
        drive.step(
            'doctor_provisioned',
            drive.run('doctor', timeout=2400),
            required=False,
            proof='full diagnostics passed against a live provisioned installation',
        )
    else:
        drive.receipt.open_claim(
            name='doctor_on_a_provisioned_installation',
            status=STATUS_NOT_RUN,
            reason=(
                'no index was published; see index_build_and_recall'
                if not index_published
                else 'the daemon did not become ready; see daemon_lifecycle'
            ),
        )
    if operations_unfenced:
        _exercise_sync(drive)
        _exercise_forget(drive)

    footprint = runner.directory_bytes(box.home)
    drive.record(
        'disk_footprint',
        status=STATUS_PASSED,
        detail=f'{round(footprint / (1024 * 1024), 1)} MB under the sandbox home',
        data={'home_bytes': footprint},
    )
    return index_published


def _record_metal_selection(drive: runner.Runner, requested: str) -> bool:
    # Public status is the same boundary the installed operator reads.
    status = drive.run('status', '--json', timeout=120)
    payload = _json_object(status)
    observed = ((payload.get('daemon') or {}).get('execution_profile') or {}) if isinstance(payload, dict) else {}
    passed = status.ok and observed.get('mode') == 'metal' and observed.get('requested_mode') == requested
    drive.record('metal_auto_selection' if requested == 'auto' else 'metal_explicit_selection',
                 status=STATUS_PASSED if passed else STATUS_FAILED,
                 detail='public status confirms Metal and its requested mode' if passed
                 else 'public status did not confirm the selected Metal mode',
                 data={'mode': observed.get('mode'), 'requested_mode': observed.get('requested_mode'),
                       **status.receipt_evidence(operation='profile_status')})
    return passed


def _exercise_platform_key_storage(drive: runner.Runner) -> bool:
    """Read a strong backend back without creating or exposing key bytes."""
    from daecore.security.key_material import ProviderId

    outcome, payload = drive.probe_key_storage()
    backend = payload.get('backend') if isinstance(payload, dict) else None
    key_present = (
        payload.get('key_present') is True if isinstance(payload, dict) else False
    )
    sealed = drive.box.home / '.keystore' / 'windows-dpapi.sealed'
    platform_proof = (
        backend == ProviderId.WINDOWS_DPAPI.value and sealed.is_file()
        if sys.platform == 'win32'
        else backend == ProviderId.OS_KEYCHAIN.value
    )
    passed = bool(outcome.ok and key_present and platform_proof)
    if not passed:
        drive.retain_for_diagnosis(outcome)
    drive.record(
        'platform_key_storage',
        status=STATUS_PASSED if passed else STATUS_FAILED,
        detail=(
            'the existing store key resolves from the isolated strong backend'
            if passed
            else 'no isolated strong backend could read the existing store key'
        ),
        data={
            **outcome.receipt_evidence(operation='key_storage_probe'),
            'backend': backend,
            'key_present': key_present,
            'sealed_file_present': sealed.is_file() if sys.platform == 'win32' else None,
        },
        duration_ms=outcome.duration_ms,
    )
    return passed


def _exercise_update_provenance(drive: runner.Runner) -> bool:
    """A wheel installation must not resolve itself to a registry release.

    This installation is the exact artifact under verification. An update that
    silently resolved the published name would replace those bytes with
    whatever a registry serves — and pre-publication it resolves to nothing at
    all, which is how a GPU host's accelerator remediation used to end an
    otherwise valid install. The required behavior is a refusal that names the
    artifact and the flag that would let the operator proceed.
    """
    # A refusal is this drill's required answer, so it is not a child that
    # failed and does not belong in the transcript of ones that did.
    attempted = drive.run('update', timeout=600, accept=(2,))
    output = (attempted.stdout + attempted.stderr).casefold()
    # Current source has two planning-time refusals: a recorded artifact origin
    # after profile activation, and direct installation metadata before it.
    recorded_origin = ('this runtime came from an exact artifact; '
                       'pass --source <local-tree> to choose an update source') in output
    direct_origin = all(marker in output for marker in (
        'this runtime was installed from ', 'not from a package index', 'pass --source <local-tree>',
    ))
    provenance_refusal = attempted.returncode == 2 and (recorded_origin or direct_origin)
    if not provenance_refusal:
        drive.retain_for_diagnosis(attempted)
    drive.record(
        'update_refuses_to_replace_the_verified_artifact',
        status=STATUS_PASSED if provenance_refusal else STATUS_FAILED,
        detail=(
            'the installed runtime refused a registry replacement and named '
            'the source flag'
            if provenance_refusal
            else 'expected the direct-artifact provenance refusal naming '
                 f'--source; {attempted.failure_summary()}'
        ),
        data=attempted.receipt_evidence(),
    )
    # Only the exact planning-time refusal establishes that update stopped
    # before its mutation path. A different non-zero exit may have happened
    # after replacement began, so later claims cannot safely keep attributing
    # the installed bytes to the custody-verified wheel.
    return provenance_refusal


#: One lifecycle verb's listener settles within this wait.
_port_settles = functools.partial(sandbox.port_settles, timeout=15.0)


def _exercise_daemon_lifecycle(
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
    box = drive.box

    def listening(name: str, *, expected: bool) -> bool:
        identity = (
            sandbox.wait_for_owned_daemon(box, timeout=15.0)
            if expected
            else None
        )
        observed = bool(identity) if expected else _port_settles(
            box.port, expected=False,
        )
        if expected:
            detail = (
                'the sandbox pidfile and /health identify the same daemon'
                if observed
                else 'no daemon matching the sandbox pidfile answered /health'
            )
        else:
            detail = (
                f'run port {box.port} is free as required'
                if not observed
                else f'run port {box.port} is still in use'
            )
        drive.record(
            name,
            status=STATUS_PASSED if observed == expected else STATUS_FAILED,
            detail=detail,
            data=identity or {},
        )
        return observed == expected

    started = drive.run('enable', timeout=900)
    drive.step(
        'daemon_start',
        started,
        required=False,
        proof='the installation is enabled and its daemon started',
    )
    if not started.ok:
        # The refusal names a boot log; keep what it says before the sandbox
        # that holds it is removed.
        drive.attach_diagnosis(
            'daemon-boot.log', box.home / 'daemon-boot.log',
        )
        drive.receipt.open_claim(
            name='daemon_lifecycle',
            status=STATUS_NOT_RUN,
            reason=(
                'the daemon declined to start on this installation, so the '
                'transitions after it were not driven; see daemon_start'
            ),
        )
        _close_measurements(
            drive,
            (*DAEMON_MEASUREMENTS, *COLD_START_MEASUREMENTS),
            'requires a running daemon; see the daemon_lifecycle claim',
        )
        # The kill switch was never used, so the verbs after this are free.
        return True, False
    listening('daemon_listening_after_start', expected=True)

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
    listening('daemon_listening_after_restart', expected=True)

    stopped = drive.run('disable', timeout=600)
    drive.step(
        'daemon_stop',
        stopped,
        required=False,
        proof='the public kill switch stopped the daemon',
    )
    listening('no_daemon_listening_after_stop', expected=False)

    resumed = drive.run('enable', timeout=900)
    drive.step(
        'daemon_restored_after_stop',
        resumed,
        required=False,
        proof='the installation-wide disable fence was removed',
    )
    demand_ok = False
    if resumed.ok:
        # Enable is deliberately demand-lived: removing the sentinel does not
        # leave an unattached daemon resident. The kill switch just proved the
        # port free, so the cold launcher probe is the first daemon-backed
        # read: with the required models resident it measures recall_cold and,
        # while its lease holds the daemon, sweeps every route without a
        # credential. The CLI read that follows proves the command path. The
        # probe's own pass or fail is recorded by the call as the required
        # first-recall step; the cold number is banked only against a
        # published index, the same condition the warm number it is compared
        # with needs, because a recall over an empty index answers at once.
        probe_payload = scenarios.record_cold_mcp_recall(
            drive,
            bank_cold=index_published,
            first_call='recall',
            query=runner.SEEDED_RECALL_QUERY,
        )[1]
        if probe_payload is None:
            _close_measurements(
                drive,
                COLD_START_MEASUREMENTS,
                'requires a free run port before the cold launcher probe; '
                'see daemon_absent_before_first_mcp_call',
            )
        else:
            scenarios.record_unauthenticated_route_sweep(drive, probe_payload)
        if not index_published:
            _close_measurements(
                drive,
                COLD_START_MEASUREMENTS,
                'requires a published index; see index_build_and_recall',
            )
        demand_ok = scenarios.record_memory_readback(
            drive, name='daemon_demand_after_enable', token='zarvintel',
            failure_detail='the memory was not delivered after the kill switch was lifted',
        )
    restored_listening = (
        listening('daemon_listening_after_restore', expected=True)
        if demand_ok
        else False
    )
    if not resumed.ok:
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
        _close_measurements(
            drive,
            COLD_START_MEASUREMENTS,
            'requires an enabled installation with a free port; '
            'see post_lifecycle_operations',
        )
    return resumed.ok, resumed.ok and demand_ok and restored_listening


def _exercise_sync(drive: runner.Runner) -> None:
    """Read the synchronization policy back, then run one explicit catch-up."""
    # 'automatic sync' opens the sources report's summary: finding it proves
    # the report rendered rather than an empty one, and no more -- which
    # value it holds is not something this profile knows to expect.
    reported = drive.run('sources', timeout=600)
    rendered = 'automatic sync' in (reported.stdout + reported.stderr)
    if not (reported.accepted and rendered):
        drive.retain_for_diagnosis(reported)
    drive.record(
        'sync_status',
        status=STATUS_PASSED if reported.accepted and rendered else STATUS_FAILED,
        detail=(
            'the sources report rendered its automatic-sync summary'
            if reported.accepted and rendered
            else 'expected a sources report naming the automatic-sync policy; '
                 f'{reported.failure_summary()}'
        ),
        data=reported.receipt_evidence(),
    )
    caught_up = drive.run('sync', timeout=1800)
    drive.step(
        'sync_catch_up',
        caught_up,
        required=False,
        proof='an explicit catch-up reconciled every registered source',
    )


def _exercise_forget(drive: runner.Runner) -> None:
    """Prove the forget surface is reachable and that it cannot fire alone.

    Scheduling a forget requires the operator to type an exact phrase, and no
    flag stands in for that. This profile therefore cannot schedule one — and
    supplying a bypass so that it could would remove the property worth
    verifying. What an unattended run can prove is the safety half: asked to
    destroy governed memory with nobody at the keyboard, the installed package
    refuses and leaves the store exactly as it was. Execution and cancellation
    stay open rather than mocked.
    """
    listed = drive.run('forget', 'status', '--json')
    answered = '"requests":[]' in ''.join(
        (listed.stdout + listed.stderr).split()
    ).lower()
    if not (listed.accepted and answered):
        drive.retain_for_diagnosis(listed)
    drive.record(
        'forget_status_is_readable',
        status=STATUS_PASSED if listed.accepted and answered else STATUS_FAILED,
        detail=(
            'the forget status surface returned an empty request list'
            if listed.accepted and answered
            else 'expected an empty forget request list; '
                 f'{listed.failure_summary()}'
        ),
        data=listed.receipt_evidence(),
    )
    attempted = drive.run('forget', '--all', '--json', accept=(1,))
    # The refusal is one exit code AND its own sentence. A timeout (124), a
    # usage error from a renamed flag (2), or a crash are all non-zero too,
    # and reading any of them as 'refused' would bank a safety claim the
    # run never established.
    refused = (
        attempted.returncode == 1
        and 'approval-required' in (attempted.stdout + attempted.stderr).lower()
    )
    if not refused:
        drive.retain_for_diagnosis(attempted)
    drive.record(
        'forget_refuses_without_a_typed_confirmation',
        status=STATUS_PASSED if refused else STATUS_FAILED,
        detail=(
            'an unattended destruction request was refused'
            if refused
            else 'the destruction request did not end in a refusal; '
                 f'{attempted.failure_summary()}'
        ),
        data=attempted.receipt_evidence(),
    )
    scenarios.record_memory_readback(drive, name='memory_survives_a_refused_forget', token='zarvintel',
                                    failure_detail='the memory was not delivered after a refused forget')
    after_refusal = drive.run('forget', 'status', '--json')
    after_payload = _json_object(after_refusal)
    no_request = bool(
        after_refusal.accepted
        and isinstance(after_payload, dict)
        and after_payload.get('requests') == []
    )
    if not no_request:
        drive.retain_for_diagnosis(after_refusal)
    drive.record(
        'a_refused_forget_schedules_nothing',
        status=STATUS_PASSED if no_request else STATUS_FAILED,
        detail=(
            'the refused request left no pending erasure operation'
            if no_request
            else 'a refused forget left an operation pending or returned '
                 'an invalid status payload'
        ),
        data=after_refusal.receipt_evidence(operation='forget_status'),
        duration_ms=after_refusal.duration_ms,
    )


def _exercise_custody(drive: runner.Runner) -> bool:
    """Checkpoint and restore through the installed console commands.

    Restore is run against the sandbox's own home, and its result is read back
    rather than inferred from the exit status: a restore that returns zero and
    leaves no readable store is the exact failure this step exists to catch.
    """
    box = drive.box
    checkpoint_dir = box.root / 'checkpoint'

    backup = drive.run(
        'memory', 'backup', str(checkpoint_dir), timeout=1200
    )
    made = backup.ok and checkpoint_dir.is_dir()
    drive.step(
        'checkpoint_create',
        backup,
        required=True,
        proof='a canonical checkpoint directory was written',
        data={'checkpoint_written': made},
    )
    if backup.ok and not made:
        drive.retain_for_diagnosis(backup)
        drive.record(
            'checkpoint_create_readback',
            status=STATUS_FAILED,
            detail='backup exited zero but wrote no checkpoint directory',
        )

    if made:
        restore = scenarios.restore_checkpoint(drive, checkpoint_dir)
        store_present = drive.store_provisioned()
        drive.step(
            'checkpoint_restore',
            restore,
            required=True,
            proof='the checkpoint restored over the live sandbox home',
            data={'store_present_after_restore': store_present},
        )
        if restore.ok and not store_present:
            # A successful exit must also leave a real store. Failed restores
            # remain failures even when rollback preserves the predecessor.
            drive.retain_for_diagnosis(restore)
            drive.record(
                'checkpoint_restore_readback',
                status=STATUS_FAILED,
                detail='restore exited zero but left no store behind',
            )
        # A restore that refused and rolled back must leave the pre-restore
        # memory in place; one that silently emptied the store would otherwise
        # exit zero here with nothing to show.
        scenarios.record_memory_readback(drive, name='post_restore_content', token='zarvintel',
                                        failure_detail='the restored or rolled-back home did not deliver its original memory')

    if not made:
        return True
    # Written after the checkpoint was sealed, so it exists in the live home
    # and nowhere in the checkpoint. Whether it survives the interrupted
    # restore is what tells the two sides apart.
    later = drive.run(
        'remember',
        'The quolvane ledger seals a replica set after the zarvintel handshake.',
    )
    if later.ok:
        # The write committed the record and its projection obligation; the
        # daemon projects it next, so the readback waits for that projection
        # and reports how long it took.
        projected, projected_ok, projected_evidence = (
            scenarios.memory_search_readback(drive, token='quolvane')
        )
        if not projected_ok:
            drive.retain_for_diagnosis(projected)
        drive.record(
            'post_checkpoint_memory_is_live',
            status=STATUS_PASSED if projected_ok else STATUS_FAILED,
            detail=(
                'the memory written after the checkpoint is readable in the live home'
                if projected_ok
                else 'the memory written after the checkpoint is not in the live home'
            ),
            data=projected_evidence,
            duration_ms=projected_evidence['waited_ms'],
        )
    else:
        # The write itself failed. Asserting the memory live anyway would
        # blame the product for losing a record the harness never wrote.
        drive.step(
            'post_checkpoint_memory_write',
            later,
            required=False,
            proof='a memory written after the checkpoint tells the sides apart',
        )
    return _exercise_interrupted_restore(
        drive,
        checkpoint_dir,
        rollback_token="quolvane" if later.ok else None,
    )


def _exercise_interrupted_restore(
    drive: runner.Runner,
    checkpoint: Path,
    *,
    rollback_token: str | None = None,
) -> bool:
    """Kill a restore with the home torn, then prove automatic convergence.

    The half-second between replacing canonical metadata and replacing the
    project stores is the one window where the home holds two different
    restores at once. An exception thrown here would be caught by the restore's
    own rollback, so the only way to observe the boundary is to kill the
    process at it — which is what the installed package's crashpoint seam is
    for. The claim under test is that status reports the fenced owner and the
    next admitted write converges the exact journal before it runs.
    """
    # The crash is the drill, so its exit is the expected answer here and
    # does not belong in a transcript of children that failed.
    torn = scenarios.restore_checkpoint(drive, checkpoint, crash_at='restore-meta-replaced')
    drive.record(
        'restore_interrupted_at_the_torn_boundary',
        status=STATUS_PASSED if torn.returncode == 97 else STATUS_NOT_RUN,
        detail=(
            'the restore was killed between the metadata and project halves'
            if torn.returncode == 97
            else f'the crashpoint did not fire; {torn.failure_summary()}'
        ),
        data=torn.receipt_evidence(),
    )
    if torn.returncode != 97:
        drive.receipt.open_claim(
            name='interrupted_restore_recovery',
            status=STATUS_NOT_RUN,
            reason='the restore did not stop at the torn boundary',
        )
        # Nothing was torn, so nothing was left armed.
        return True

    # Status is the read-only operating view. It names the owner and action but
    # does not mutate or expose an internal recovery command.
    fenced = drive.run('status', '--json')
    posture = _json_object(fenced)
    maintenance = (
        posture.get('maintenance') if isinstance(posture, dict) else None
    )
    reported = bool(
        fenced.accepted
        and isinstance(maintenance, dict)
        and maintenance.get('active')
        and maintenance.get('recovery_required')
        and 'store.restore' in str(maintenance.get('operation') or '')
        and maintenance.get('action')
    )
    if not reported:
        drive.retain_for_diagnosis(fenced)
    drive.record(
        'torn_home_is_fenced_not_reported_done',
        status=STATUS_PASSED if reported else STATUS_FAILED,
        detail=(
            'status reports the armed restore barrier and its owner action'
            if reported
            else 'status did not name the interrupted restore and its action'
        ),
        data=fenced.receipt_evidence(),
    )
    # The next admitted write must first converge the exact journal-proven
    # recovery and only then commit its own content.
    trigger = drive.run(
        'remember',
        'The autorestalis marker proves automatic interrupted restore recovery.',
        timeout=900,
    )
    recovered = trigger.accepted
    if not recovered:
        drive.retain_for_diagnosis(trigger)
    drive.record(
        'recovery_applied_on_next_admitted_write',
        status=STATUS_PASSED if recovered else STATUS_FAILED,
        detail=(
            'the next write converged recovery before committing'
            if recovered
            else 'the next write could not converge interrupted restore recovery'
        ),
        data=trigger.receipt_evidence(),
        duration_ms=trigger.duration_ms,
    )
    # The read-back that matters: the pre-checkpoint memory exists on both
    # valid sides, and the post-recovery marker proves the new write landed.
    scenarios.record_memory_readback(drive, name='recovered_home_holds_governed_state', token='zarvintel',
                                    failure_detail='recovery did not return the memory both valid sides hold')
    if rollback_token is None:
        drive.receipt.open_claim(
            name='interrupted_restore_side_consistency',
            status=STATUS_NOT_RUN,
            reason='no post-checkpoint memory exists to identify the rollback side',
        )
    else:
        scenarios.record_memory_readback(drive, name='recovered_home_matches_rollback_side', token=rollback_token,
                                        failure_detail='restore recovery did not return the post-checkpoint predecessor memory')
    scenarios.record_memory_readback(drive, name='post_recovery_write_is_readable', token='autorestalis',
                                    failure_detail='the write that triggered recovery was not delivered afterward')
    settled = drive.run('status', '--json')
    posture = _json_object(settled)
    maintenance = (
        posture.get('maintenance') if isinstance(posture, dict) else None
    )
    cleared = bool(
        settled.accepted
        and isinstance(maintenance, dict)
        and not maintenance.get('active')
        and not maintenance.get('recovery_required')
    )
    if not cleared:
        drive.retain_for_diagnosis(settled)
    drive.record(
        'maintenance_barrier_cleared',
        status=STATUS_PASSED if cleared else STATUS_FAILED,
        detail=(
            'the reported maintenance posture is inactive with nothing owed'
            if cleared
            else 'a maintenance barrier is still reported after recovery'
        ),
        data=settled.receipt_evidence(),
    )
    return cleared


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


def _close_profile_measurements(drive: runner.Runner, args) -> None:
    """Name only the measurement obligations owned by the selected profile."""
    obligations = tuple(
        getattr(args, 'measurement_obligations', MEASUREMENT_OBLIGATIONS)
    )
    _close_measurements(
        drive,
        obligations,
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
    status_warm, memory_write_ack, version_probe = BASELINE_MEASUREMENTS
    recall_first, recall_warm, refresh_warm_rebuild = INDEX_DERIVED_MEASUREMENTS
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
        _close_measurements(
            drive,
            INDEX_DERIVED_MEASUREMENTS,
            'requires a published index; see the index_build_and_recall claim',
        )
        _close_all_remaining(drive)
        return

    # One call owns both the first-call timing and its correctness readback. A
    # separate assertion call would warm the exact operation then mislabel the
    # second call as cold.
    first_recall = drive.run('search', runner.SEEDED_RECALL_QUERY)
    first_recall_readback = drive.assert_names(
        'recall_returns_the_seeded_document',
        first_recall,
        'zarvintel',
        why='recall exited zero without returning the seeded document',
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
    drive.record(
        'measurement_driver_coverage',
        status=STATUS_PASSED if not missing else STATUS_FAILED,
        detail=(
            'every release measurement obligation was driven'
            if not missing
            else f'measurement drivers missing for {missing}'
        ),
        data={'missing_count': len(missing)},
    )


def _finish(
    receipt: Receipt,
    drive: runner.Runner,
    box: sandbox.Sandbox,
    args,
    *,
    tooling_root: Path | None = None,
    publish_model_cache: bool = False,
    model_blobs: Path | None = None,
) -> int:
    # Closed here rather than at the end of the measurement phase, because the
    # phase is skipped entirely when the install fails or a step raises — the
    # two runs whose obligations most need naming.
    _close_profile_measurements(drive, args)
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
    listening = _port_settles(box.port, expected=False)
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
    if getattr(drive, 'macos_keychain', None) is not None:
        try:
            drive.macos_keychain.close()
        except RuntimeError as exc:
            args.keep_sandbox = True
            sandbox.retain(box)
            drive.record('macos_keychain_restored', status=STATUS_FAILED, detail=str(exc))
        else:
            drive.record('macos_keychain_restored', status=STATUS_PASSED,
                         detail='original default and search list restored; owned keychain removed')
    if publish_model_cache:
        if listening or tooling_root is None:
            drive.record(
                'model_blob_cache_published',
                status=STATUS_FAILED,
                detail=(
                    'model cache publication refused because daemon shutdown '
                    'or tooling ownership was not proven'
                ),
            )
        else:
            try:
                published = tooling.publish_model_blobs(
                    tooling_root, model_blobs or box.models_home,
                )
            except tooling.ToolingError as exc:
                drive.record(
                    'model_blob_cache_published',
                    status=STATUS_FAILED,
                    detail=_exception_summary(exc),
                )
            else:
                drive.record(
                    'model_blob_cache_published',
                    status=(
                        STATUS_PASSED
                        if published.rejected == 0
                        else STATUS_FAILED
                    ),
                    detail=(
                        f'{published.files} digest-verified model blobs '
                        'published after daemon shutdown'
                    ),
                    data=published.as_dict(),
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

    # Written before the seal so the receipt can name it, and after teardown so
    # a shutdown or cleanup failure is in it too.
    transcript: Path | None = None
    digest: str | None = None
    try:
        transcript = (
            tooling.diagnostic_path(tooling_root, box.run_id)
            if tooling_root is not None
            else args.receipt.resolve().parent
            / '.installation-verifier-diagnostics'
            / f'{box.run_id}.transcript.txt'
        )
        digest = drive.write_failure_transcript(transcript)
        if digest is not None:
            drive.record(
                'failure_transcript',
                status=STATUS_PASSED,
                detail=f'{len(drive.failures)} failing child command(s) recorded',
                data={'file': transcript.name, 'sha256': digest},
            )
        else:
            # A clean run must not leave a previous run's failures sitting
            # under this run's name.
            transcript.unlink(missing_ok=True)
    except BaseException as exc:  # noqa: BLE001 - the failed aid is recorded; the receipt still seals
        # A local troubleshooting aid may fail, but it must never prevent the
        # durable receipt from sealing. The failed diagnostic is itself part
        # of the verdict.
        drive.record(
            'failure_transcript',
            status=STATUS_FAILED,
            detail=_exception_summary(exc),
        )
        transcript = None
        digest = None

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
    if digest is not None and transcript is not None:
        _say(f'what failed, in full: {transcript}')
    for claim in receipt.payload['open_claims']:
        _say(f"  open: {claim['name']} -- {claim['reason'][:160]}")
    # Only a clean run exits zero. A degraded run is one where something the
    # profile drives did not work, and an exit status that cannot express that
    # is the same silent-success problem the receipt exists to prevent.
    return 0 if verdict == STATUS_PASSED else 1


if __name__ == '__main__':
    raise SystemExit(main())
