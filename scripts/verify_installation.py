#!/usr/bin/env python3
"""Verify a built Daecore artifact as an installed system.

    python scripts/verify_installation.py --profile quick
    python scripts/verify_installation.py --profile update --baseline-manifest PATH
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
configuration, or keychain. The update profile moves the baseline into a managed runtime through its own
update, as installed, then forces a rollback at every switch boundary before
the update's decision and requires that runtime to be selected again and to
serve unchanged state. Its child environments are built from an allow-list
rather than inherited, its state lives under one sentinel-marked root, and it
blocks the operator's OS keychain. The explicit ``--macos-keychain`` lane is
restricted to a disposable GitHub-hosted Mac and restores its sandbox preferences
after using an owned keychain. The hosted Linux release run uses a private
D-Bus session and an isolated GNOME keyring. Quick and update may use the explicit
weak development fallback; release requires strong-key readback.
"""
from __future__ import annotations

import argparse
import dataclasses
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
    classifier_switch,
    daemon_lifecycle,
    document_reader,
    equivalence,
    lifecycle,
    measurements,
    memory_readback,
    profiles,
    published_update,
    removal,
    runner,
    sandbox,
    tooling,
    update_drills,
    update_exercise,
    update_pipeline,
)
from installation_verifier.receipt import (  # noqa: E402
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    Receipt,
)

from daecore.runtime_contracts import runtime_modes  # noqa: E402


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
    members = [Path(__file__).resolve(), root / 'scripts/build_release.py', root / document_reader.FIXTURES,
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
    wheel/sdist parity. A candidate may still be waiting for its Relay tests:
    a release compares its tested files with this run's receipt.
    """
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise SystemExit(f'custody manifest is unreadable: {exc}') from exc
    packages = manifest_path.parent / 'packages'
    problems = release_custody.verify_bundle(payload, packages, require_contents=not baseline, untested=not baseline)
    if problems:
        summary = '; '.join(problems[:8])
        if len(problems) > 8:
            summary += f'; and {len(problems) - 8} more problem(s)'
        raise SystemExit(f'custody manifest or artifact bundle is invalid: {summary}')
    if not baseline and payload.get('manifest_version') != 2:
        raise SystemExit('the candidate requires all three platform wheels and one source archive')
    artifacts = equivalence.local_artifacts(payload)
    wheel = _bound_artifact(packages, artifacts.get('wheel') or {}, 'wheel')
    sdist = _bound_artifact(packages, artifacts.get('sdist') or {}, 'source archive')
    return wheel, sdist, payload


def _artifact_digests(
    payload: dict,
    *,
    manifest_path: Path,
) -> dict[str, object]:
    """The custody facts the receipt must carry to be worth anything."""
    artifacts = equivalence.local_artifacts(payload)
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


def _argument_parser() -> argparse.ArgumentParser:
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
    parser.add_argument('--expected-corpus-additions', type=update_pipeline.load_expected_additions,
                        help='Forward update proof: JSON maps of expected passage and parent IDs to text digests.')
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
        '--update-crash-at', choices=update_drills.UPDATE_CRASH_BOUNDARIES,
        help='Interrupt the candidate at one durable boundary, then require normal update recovery in this fresh sandbox.',
    )
    parser.add_argument(
        '--after-crash', choices=published_update.AFTER_CRASH,
        help='After --update-crash-at, take this away before the next plain update must finish the job.',
    )
    parser.add_argument(
        '--accelerator', choices=runtime_modes(), default='cpu',
        help='Expected mode for release or update qualification (default: cpu).',
    )
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument('--macos-keychain', action='store_true',
                         help='Use an isolated strong keychain on a disposable GitHub-hosted Mac.')
    storage.add_argument('--linux-keyring', action='store_true',
                         help='Use a private GNOME keyring for release on GitHub-hosted Linux under dbus-run-session.')
    parser.add_argument(
        '--repeats',
        type=_positive_int,
        default=5,
        help='Samples per warm measurement.',
    )
    parser.add_argument(
        '--start-budget',
        type=_positive_int,
        help='Seconds a new service may take to become ready in every command the run starts, instead of '
             "the product's own budgets. It tells a slow first start from a stuck one; the receipt is then "
             'degraded and never proves a release.',
    )
    return parser


def _apply_start_budget(drive, budget: int | None) -> None:
    """Give every child the longer start budget a run asked for, and degrade its receipt for it."""
    if budget is None:
        return
    drive.start_budget = budget
    drive.record('start_budget_override', status=STATUS_DEGRADED,
                 detail=f'a new service could take {budget} seconds to become ready, not the product budget')


def _refuse_incoherent_options(parser, args, profile) -> None:
    if args.update_crash_at and not profile.accepts_crash_boundary:
        parser.error(f'--update-crash-at requires --profile {profiles.choices("accepts_crash_boundary")}')
    if args.after_crash and not (args.update_crash_at and profile.name == profiles.PUBLISHED):
        parser.error(f'--after-crash requires --update-crash-at and --profile {profiles.PUBLISHED}')
    if args.accelerator != 'cpu' and not profile.accepts_accelerator:
        parser.error(f'--accelerator requires --profile {profiles.choices("accepts_accelerator")} '
                     'for accelerated qualification')
    if args.macos_keychain:
        from installation_verifier.keychain import require_disposable_mac

        require_disposable_mac()
    if args.linux_keyring:
        from installation_verifier.keychain import require_linux_session

        if profile.name != profiles.RELEASE:
            parser.error('--linux-keyring requires --profile release')
        require_linux_session()
    baseline_profiles = profiles.choices('requires_baseline')
    if profile.requires_baseline and args.baseline_manifest is None:
        parser.error(f'--profile {profile.name} requires --baseline-manifest')
    if not profile.requires_baseline and args.baseline_manifest is not None:
        parser.error(f'--baseline-manifest is accepted only by --profile {baseline_profiles}')
    if not profile.requires_baseline and args.baseline_dependency_wheel:
        parser.error(f'--baseline-dependency-wheel is accepted only by --profile {baseline_profiles}')
    if args.baseline_dependency_wheel and not args.dependency_wheel:
        parser.error('--baseline-dependency-wheel requires --dependency-wheel for the candidate')


def _artifacts_under_test(args) -> tuple[Path, tuple[Path, Path, dict], tuple[Path, Path, dict] | None]:
    """The candidate manifest, its artifacts, and the baseline artifacts when the profile has one."""
    manifest = args.manifest.resolve()
    if not manifest.is_file():
        raise SystemExit(f'no custody manifest at {manifest}')
    candidate = _resolve_artifacts(manifest)
    baseline: tuple[Path, Path, dict] | None = None
    if args.baseline_manifest is not None:
        baseline_manifest = args.baseline_manifest.resolve()
        if not baseline_manifest.is_file():
            raise SystemExit(f'no baseline custody manifest at {baseline_manifest}')
        baseline = _resolve_artifacts(baseline_manifest, baseline=True)
        if args.profile == profiles.PUBLISHED:
            try:
                published_update.require_upgrade(baseline[2]['package']['version'], candidate[2]['package']['version'])
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
    return manifest, candidate, baseline


def _operator_roots(args, manifest: Path) -> list[str]:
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
    return operator_roots


def _open_receipt(args, profile, box, tooling_root: Path, operator_roots: list[str], *, explicit: bool) -> Receipt:
    return Receipt(
        path=args.receipt.resolve(),
        profile=args.profile,
        required_scenarios=profile.required_scenarios(
            crash_at=args.update_crash_at,
            after_crash=args.after_crash,
            macos_keychain=args.macos_keychain,
            linux_keyring=args.linux_keyring,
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
            if explicit
            else None
        ),
        path_is_unique=not explicit,
    )


def _record_artifacts(receipt, args, manifest: Path, candidate, baseline) -> None:
    wheel, sdist, payload = candidate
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


def _admit_test_support(drive, test_launch: ExitStack, box, args) -> None:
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
    if args.linux_keyring:
        from installation_verifier.keychain import start_linux_keyring

        drive.linux_keyring = start_linux_keyring(box.root, environment=drive.child_environment())


def _record_environment_policy(receipt, args, profile, box, installer_runtime, leaked) -> None:
    receipt.environment_policy(
        ambient_daecore_variables_dropped=leaked,
        key_storage=(
            'strong backend required; disposable macOS keychain'
            if args.macos_keychain else
            'strong backend required; private Linux keyring'
            if args.linux_keyring else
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


def _install_under_test(drive, receipt, args, profile, box, tooling_root: Path, candidate, baseline):
    """Install the baseline, or the candidate where the profile has none; returns the step, payload and role."""
    with tooling.ensure_installer(args.installer, tooling_root, args.pipx_python) as installer_runtime:
        leaked = sandbox.assert_no_ambient_leak()
        _record_environment_policy(receipt, args, profile, box, installer_runtime, leaked)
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
        install_wheel = baseline[0] if baseline is not None else candidate[0]
        install_payload = baseline[2] if baseline is not None else candidate[2]
        installed_role = 'baseline' if baseline is not None else 'candidate'
        installed = drive.install_exact_wheel(
            install_wheel,
            installer_runtime.python,
            artifact_role=installed_role,
            python_request=args.python_version,
        )
    return installed, install_payload, installed_role


def _prove_installed(drive, args, manifest: Path, baseline, *, expected_version: str, role: str) -> None:
    drive.verify_installed_distribution(artifact_role=role, expected_version=expected_version)
    drive.prove_not_shadowed(artifact_role=role, expected_python=args.python_version)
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


def _first_party_wheels(args, candidate, baseline) -> list[Path]:
    """What a package index would hold for this run: each release, and each core it needs."""
    releases = (candidate[0], *((baseline[0],) if baseline is not None else ()))
    cores = (*(args.baseline_dependency_wheel or ()), *args.dependency_wheel)
    return list({wheel.name: wheel for wheel in (*releases, *cores)}.values())


def _record_abort(drive, box, args, exc: BaseException) -> None:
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


def _record_finish_failure(receipt, drive, box, args, exc: BaseException) -> None:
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


def main(argv: list[str] | None = None) -> int:
    parser = _argument_parser()
    args = parser.parse_args(argv)
    explicit_receipt = args.receipt is not None
    profile = profiles.resolve(args.profile)
    _refuse_incoherent_options(parser, args, profile)
    args.measurement_obligations = profile.measurements
    manifest, candidate, baseline = _artifacts_under_test(args)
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
    operator_roots = _operator_roots(args, manifest)
    try:
        receipt = _open_receipt(args, profile, box, tooling_root, operator_roots, explicit=explicit_receipt)
    except BaseException:
        sandbox.remove(box)
        raise
    _record_artifacts(receipt, args, manifest, candidate, baseline)

    test_launch = ExitStack()
    drive = runner.Runner(
        box,
        receipt,
        allow_weak_encryption=profile.allow_weak_encryption and not args.macos_keychain,
    )
    _apply_start_budget(drive, args.start_budget)
    drive.failure_transcript_path = tooling.diagnostic_path(tooling_root, box.run_id)
    _say(f'sandbox: {box.root}')
    _say(f'receipt: {args.receipt}')

    exercised = _ExerciseResult()
    try:
        _admit_test_support(drive, test_launch, box, args)
        drive.bind_dependency_wheels(
            args.baseline_dependency_wheel or args.dependency_wheel,
            artifact_role='baseline' if args.baseline_dependency_wheel else 'candidate',
        )
        installed, install_payload, installed_role = _install_under_test(
            drive, receipt, args, profile, box, tooling_root, candidate, baseline,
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
            _prove_installed(drive, args, manifest, baseline, role=installed_role,
                             expected_version=str(install_payload['package']['version']))
            if candidate[2].get('manifest_version') == 2:
                releases = [(candidate[0], manifest)]
                if baseline:
                    releases.append((baseline[0], args.baseline_manifest.resolve()))
                drive.bind_releases(releases, source_update=profile.name == profiles.UPDATE)
            drive.open_package_index(_first_party_wheels(args, candidate, baseline))
            _EXERCISES[profile.name](
                drive, args, exercised, manifest=manifest, payload=candidate[2], baseline=baseline,
                tooling_root=tooling_root, candidate_wheel=candidate[0],
            )
    except BaseException as exc:
        _record_abort(drive, box, args, exc)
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
            _record_finish_failure(receipt, drive, box, args, exc)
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
        removal.exercise_full_removal(drive, installer_python=installer_runtime.python)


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
    passed = lifecycle.exercise_quick(drive)
    result.cacheable = passed
    if passed:
        result.model_blobs = _keep_model_blobs(drive.box)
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
    **_artifacts,
) -> None:
    if baseline is None:
        raise RuntimeError('update profile reached execution without its baseline')
    result.cacheable = update_exercise.exercise_update(
        drive,
        candidate_manifest=manifest,
        baseline_manifest=args.baseline_manifest,
        expected_additions=args.expected_corpus_additions,
        candidate_version=str(payload['package']['version']),
        candidate_source=args.candidate_source,
        crash_at=args.update_crash_at,
        accelerator=args.accelerator,
        candidate_dependency_wheels=args.dependency_wheel if args.baseline_dependency_wheel else None,
    )
    if result.cacheable:
        # The baseline this exercise seeded holds the promotaris memory. A
        # mapping that fails revokes the cache; one that raises leaves it.
        result.cacheable = (memory_readback.record_relevance_mapping(drive, mode=args.accelerator, token='promotaris')
                            and document_reader.exercise(drive))
    if result.cacheable:
        result.model_blobs = _keep_model_blobs(drive.box)
    _remove_completely(drive, args, tooling_root=tooling_root, passed=result.cacheable,
                       reason='the update exercise did not pass')


def _exercise_published(
    drive: runner.Runner,
    args: argparse.Namespace,
    result: _ExerciseResult,
    *,
    manifest: Path,
    baseline: tuple[Path, Path, dict] | None,
    tooling_root: Path,
    **_artifacts,
) -> None:
    if baseline is None:
        raise RuntimeError('published-update profile reached execution without its floor release')
    result.cacheable = published_update.exercise_published_update(
        drive,
        candidate_manifest=manifest,
        crash_at=args.update_crash_at,
        after_crash=args.after_crash,
        expected_additions=args.expected_corpus_additions,
        accelerator=args.accelerator,
    ) and document_reader.exercise(drive)
    if result.cacheable:
        result.model_blobs = _keep_model_blobs(drive.box)
    _remove_completely(drive, args, tooling_root=tooling_root, passed=result.cacheable,
                       reason='the published update did not pass')


def _exercise_release(
    drive: runner.Runner, args: argparse.Namespace, result: _ExerciseResult, *,
    tooling_root: Path, candidate_wheel: Path,
    **_artifacts,
) -> None:
    index_published = lifecycle.exercise_lifecycle(drive, args, candidate_wheel=candidate_wheel)
    if index_published is None or not document_reader.exercise(drive):
        reason = 'the release lifecycle could not verify the runtime, saved memory and document reader'
        measurements.close_measurements(drive, args.measurement_obligations, reason)
        _remove_completely(drive, args, tooling_root=tooling_root, passed=False, reason=reason)
        return
    measurements.measure_envelope(drive, args, index_published=index_published)
    if index_published:
        # The lifecycle wrote and indexed the zarvintel memory.
        memory_readback.record_relevance_mapping(drive, mode=args.accelerator, token='zarvintel')
    # After the measurements, which describe the default installation.
    switched = classifier_switch.exercise_classifier_switch(drive, index_published=index_published)
    adopted = switched and removal.exercise_removal(drive)
    _remove_completely(drive, args, tooling_root=tooling_root, passed=adopted,
                       reason='the release exercise did not prove the classifier switch or re-adopt its retained memory')


#: How each closed profile is driven. Each exercise records in its result
#: whether the run may publish its models to the warm cache (a release run
#: never does), then removes the installation completely if it passed.
_EXERCISES = {
    profiles.QUICK: _exercise_quick,
    profiles.UPDATE: _exercise_update,
    profiles.PUBLISHED: _exercise_published,
    profiles.RELEASE: _exercise_release,
}


def _stop_sandbox_daemon(drive, box) -> bool:
    """Stop the daemon; returns whether anything still listens on the run port."""
    # `install` readiness can start a daemon. Stop it through the installed
    # public lifecycle command, whose sandboxed home/control roots identify the
    # owned process. Never infer process ownership from the port and kill it.
    if box.daecore_exe.is_file() and drive.active_runtime_python() is not None:
        stopped = drive.run('disable', timeout=300)
        drive.step(
            'sandbox_daemon_shutdown',
            stopped,
            proof='the public lifecycle stopped and fenced the sandbox daemon',
        )

    # The independent read-back: even a successful lifecycle exit is not proof
    # that the listener is gone. A survivor also makes removal partial on
    # Windows, so it remains a hard failure.
    listening = daemon_lifecycle.port_settles(box.port, expected=False)
    runner.check(
        drive, 'no_daemon_left_listening', not listening,
        passed=f'nothing is listening on the run port {box.port}',
        failed=f'a process is still listening on the run port {box.port}; '
                 'stop it before reusing this host',
    )
    return listening


def _restore_macos_keychain(drive, box, args) -> None:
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


def _publish_model_cache(drive, box, *, listening: bool, tooling_root: Path | None, model_blobs: Path | None) -> None:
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


def _remove_or_retain_sandbox(drive, box, args) -> None:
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


def _write_failure_transcript(drive, box, args, tooling_root: Path | None) -> tuple[Path | None, str | None]:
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
    return transcript, digest


def _report_verdict(receipt, verdict: str, *, transcript: Path | None, digest: str | None) -> None:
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
    measurements.close_profile_measurements(drive, args)
    listening = _stop_sandbox_daemon(drive, box)
    _restore_macos_keychain(drive, box, args)
    if publish_model_cache:
        _publish_model_cache(drive, box, listening=listening, tooling_root=tooling_root, model_blobs=model_blobs)
    _remove_or_retain_sandbox(drive, box, args)
    transcript, digest = _write_failure_transcript(drive, box, args, tooling_root)

    # Sealed last, so teardown — the phase that can strand a live daemon or
    # leave debris on the operator's machine — is inside the verdict rather
    # than after it.
    verdict = receipt.finish(finished_at=runner.utc_stamp())
    _report_verdict(receipt, verdict, transcript=transcript, digest=digest)
    # Only a clean run exits zero. A degraded run is one where something the
    # profile drives did not work, and an exit status that cannot express that
    # is the same silent-success problem the receipt exists to prevent.
    return 0 if verdict == STATUS_PASSED else 1


if __name__ == '__main__':
    raise SystemExit(main())
