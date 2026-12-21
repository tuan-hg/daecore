"""Bind the installed Relay comparisons to one source archive, three app wheels and their Core builds."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import re
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass
from importlib import metadata, util
from pathlib import Path

import build_release
import lock_runtime
import relay_artifact
import relay_source
import relay_wheel
import release_run
from archive_safety import MAX_METADATA_BYTES, archive_identity
from installation_verifier.release_evidence import read_release_receipt

ROOT = build_release.ROOT
CONTRACT = ROOT / 'tests/relay/contract'
INSTALLATION_TESTS = ('installed.py', 'portable.py', 'managed.py', 'qualification.py')
TARGETS = {'Windows': 'win32', 'Darwin': 'darwin', 'Linux': 'linux'}
RECEIPT = 'receipt.json'
CONTRACT_NAME = 'daecore-release-custody/2'
# The same files before their Relay tests. Only the installed verifier accepts this
# bundle, so CI can run both at once. A release needs CONTRACT_NAME and its receipts.
CANDIDATE_CONTRACT = 'daecore-release-candidate/1'
CANDIDATE_FILENAME = 'release-candidate.json'


def write_json(path: Path, data: dict) -> str:
    with path.open('xb') as stream:
        stream.write((json.dumps(data, sort_keys=True, indent=2) + '\n').encode())
    return archive_identity(path)[1]


def runtime_digest(members: dict[str, str]) -> str:
    return build_release.runtime_identity([build_release.Member(k, v) for k, v in sorted(members.items())])


def required_tests() -> list[str]:
    """Record the required functions independently of pytest's selected cases."""
    required = set()
    paths = [*CONTRACT.glob('test_*.py'), *(CONTRACT / name for name in INSTALLATION_TESTS)]
    paths.append(ROOT / 'tests/filesystem/test_file_checker.py')
    for path in paths:
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
                required.add(f'{path.relative_to(ROOT).as_posix()}::{node.name}')
    return sorted(required)


def _check_case(name, phases, cases):
    if phases != [['setup', 'passed'], ['call', 'passed'], ['teardown', 'passed']]:
        raise ValueError(f'incomplete or unsuccessful Relay case: {name}')
    if Path(name.partition('::')[0]).name in {'test_bootstrap.py', *INSTALLATION_TESTS}:
        return
    _check_pair(name, cases)


def _check_pair(name, cases):
    match = re.fullmatch(r'(.+)\[(reference|candidate)(-.*)?\]', name)
    if not match:
        raise ValueError(f'missing paired Relay comparison: {name}')
    for arm in ('reference', 'candidate'):
        if f'{match[1]}[{arm}{match[3] or ""}]' not in cases:
            raise ValueError(f'missing paired Relay comparison: {name}')


def check_cases(result: dict, *, required: list[str] | None = None) -> None:
    """Check every function, paired comparison and pytest phase for this release."""
    cases = result.get('cases')
    if not isinstance(cases, dict) or result.get('collected') != sorted(cases):
        raise ValueError('test results differ from the collected Relay cases')
    _check_collection(cases, required_tests() if required is None else required)
    for name, phases in cases.items():
        _check_case(name, phases, cases)


def _check_collection(cases, required):
    functions = {name.partition('[')[0] for name in cases}
    if not required or sorted(functions) != required:
        raise ValueError('expected all comparison, installation and portability tests')


def installed_core() -> str:
    """Measure the active interpreter's actual Core package, including the native library."""
    spec = util.find_spec('daecore_core')
    package = Path(metadata.distribution('daecore-core').locate_file('daecore_core'))
    origin = getattr(spec, 'origin', None)
    if not origin or not (package / '__init__.py').samefile(origin):
        raise ValueError('the installed Core is shadowed')
    return runtime_digest({
        file.relative_to(package.parent).as_posix(): archive_identity(file)[1]
        for file in package.rglob('*') if file.is_file() and '__pycache__' not in file.parts
    })


def core_identity(path: Path, origin: str) -> dict:
    """Identify the selected Core even when another build has the same version."""
    digest = archive_identity(path)[1]
    members = {name: hashlib.sha256(data).hexdigest() for name, data in build_release.residue.wheel_members(path)
               if name.startswith('daecore_core/')}
    native = any(re.fullmatch(r'daecore_core/_native\.[^/]+\.(so|pyd)', name) for name in members)
    if 'daecore_core/__init__.py' not in members or not native:
        raise ValueError('missing or changed Core payload')
    if archive_identity(path)[1] != digest:
        raise ValueError('missing or changed Core payload')
    return {'origin': origin, 'filename': path.name, 'sha256': digest, 'runtime': runtime_digest(members)}


def read_json(path: Path, expected: str | None = None) -> dict:
    size, digest = archive_identity(path)
    mismatch = expected is not None and digest != expected
    if size > MAX_METADATA_BYTES or mismatch:
        raise ValueError('wrong Relay receipt size or digest')
    result = read_release_receipt(path)
    if not isinstance(result, dict) or archive_identity(path)[1] != digest:
        raise ValueError('invalid or changed Relay receipt')
    return result


def require_entries(folder: Path, names: set[str]) -> None:
    info = folder.lstat()
    plain = stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_reparse_tag', 0)
    if not plain or {p.name for p in folder.iterdir()} != names:
        raise ValueError(f'expected exactly {sorted(names)} in {folder.name}')


def wheel_name(version: str, target: str) -> str:
    return f'daecore-{version}-{relay_wheel.wheel_tag(target)}.whl'


def compare_run(result: dict, system: str, core: dict, wheel: build_release.ArchiveContents,
                *, required: list[str] | None = None) -> None:
    expected = {
        'system': system, 'wheel': wheel.filename, 'sha256': wheel.sha256, 'core': core['runtime'],
        'installed': build_release.runtime_identity(wheel.runtime),
    }
    if not isinstance(result, dict) or result.keys() != expected.keys() | {'collected', 'cases'}:
        raise ValueError('the installed app, Core or platform differs from the comparison')
    if any(result[key] != value for key, value in expected.items()):
        raise ValueError('the installed app, Core or platform differs from the comparison')
    check_cases(result, required=required)


def check_program(wheel: Path, target: str, version: str, native: str, crate: dict[str, bytes]) -> dict[str, bytes]:
    relay_wheel.verify_metadata(wheel, version, platform=target)
    files = {name: data for name, data in build_release.residue.wheel_members(wheel)
             if name.startswith(relay_wheel.DIRECTORY + '/')}
    relay_wheel.require_program(crate, files, native, target)
    relay_artifact.check_target(files[f'{relay_wheel.DIRECTORY}/{relay_wheel.program_name(target)}'], target)
    return files


def record(args: argparse.Namespace) -> str:
    """Seal the runner's evidence only after testing the installed wheel."""
    system, _ = release_run.PROFILE_RUNNERS[args.runner]
    if platform.system() != system or sys.platform != TARGETS[system]:
        raise ValueError('wrong runner for the installed comparison')
    core = core_identity(release_run.profile_wheel(args.cores, args.runner), args.core)
    version = build_release.package_version()
    name = wheel_name(version, sys.platform)
    require_entries(args.package, {name})
    path = args.package / name
    wheel = build_release.read_wheel(path, version)
    result = read_json(args.results)
    compare_run(result, system, core, wheel)
    check_program(path, sys.platform, version, args.native_sha256, relay_source.source_files(ROOT))
    if archive_identity(path)[1] != wheel.sha256:
        raise ValueError('the tested wheel changed')
    return write_json(args.package / RECEIPT, {
        'source_sha256': args.source_sha256, 'native_sha256': args.native_sha256,
        'core': core, 'comparison': result,
    })


def check_platform(folder: Path, pin: str, system: str, core: dict, manifest: dict, source: str) -> tuple[Path, dict]:
    """Check the separately pinned receipt and reproduce the build comparisons on the final runner."""
    version = manifest['package']['version']
    target = TARGETS[system]
    path = folder / wheel_name(version, target)
    require_entries(folder, {path.name, RECEIPT})
    receipt = read_json(folder / RECEIPT, pin)
    check_wheel(path, receipt, system, core, manifest, source)
    return path, receipt


def _baseline_inputs(path):
    inputs = {}
    size = 0
    # The archive reader rejects links, duplicate names and escaping paths.
    # Keep only the native build inputs, never extract or run older scripts.
    for name, data in build_release.residue.sdist_members(path):
        if name.startswith('relay/') or name in {
            'scripts/relay_artifact.py', 'scripts/relay_build_hook.py', 'scripts/relay_bundle.py',
            'src/daecore/_release/core.lock', 'src/daecore/relay.py', 'pyproject.toml',
        }:
            size += len(data)
            if size > MAX_METADATA_BYTES:
                raise ValueError('baseline Relay inputs exceed the size limit')
            inputs[name] = data
    return inputs


@dataclass(frozen=True)
class PreviousRelease:
    """Verify a baseline without executing its code or borrowing the candidate's files."""
    tests: list[str]
    inputs: dict[str, bytes]
    core_lock: str

    @classmethod
    def read(cls, path: Path, tests: list[str]) -> PreviousRelease:
        inputs = _baseline_inputs(path)
        if not {'relay/Cargo.toml', 'relay/Cargo.lock', 'relay/src/main.rs', 'scripts/relay_artifact.py',
                'scripts/relay_build_hook.py', 'scripts/relay_bundle.py', 'pyproject.toml'} <= inputs.keys():
            raise ValueError('incomplete baseline Relay sources')
        core_lock = inputs.pop('src/daecore/_release/core.lock').decode('utf-8')
        if inputs.pop('src/daecore/relay.py') != inputs['relay/mcp_relay.py']:
            raise ValueError('the baseline helper differs from its Relay source')
        return cls(tests, inputs, core_lock)

    def crate(self) -> dict[str, bytes]:
        return {key.removeprefix('relay/'): data for key, data in self.inputs.items() if key.startswith('relay/')}


def check_wheel(path: Path, receipt: dict, system: str, core: dict, manifest: dict, source: str,
                *, previous: PreviousRelease | None = None):
    """Recheck the platform against the common app, including when a tag reuses a CI build."""
    if receipt.keys() != {'source_sha256', 'core', 'native_sha256', 'comparison'}:
        raise ValueError('wrong shared source or Core in the Relay receipt')
    if receipt['source_sha256'] != source or receipt['core'] != core:
        raise ValueError('wrong shared source or Core in the Relay receipt')
    wheel = build_release.read_wheel(path, manifest['package']['version'])
    compare_run(receipt['comparison'], system, core, wheel, required=previous.tests if previous else None)
    check_build(path, wheel, TARGETS[system], receipt['native_sha256'], manifest, previous=previous)
    return wheel


def check_build(path: Path, wheel: build_release.ArchiveContents, target: str, native: str, manifest: dict,
                *, previous: PreviousRelease | None = None) -> None:
    """Check one platform's wheel against the common app and its own compiled program."""
    version = manifest['package']['version']
    build_release.require_clean_residue(wheel.residue)
    if previous is None:
        build_release.require_runtime_payload('Relay wheel', wheel.runtime)
    crate = previous.crate() if previous else relay_source.source_files(ROOT)
    files = check_program(path, target, version, native, crate)
    relay_wheel.compare_members(
        {item['path']: item['sha256'] for item in manifest['artifacts']['wheel']['members']},
        {item.path: item.sha256 for item in wheel.members}, version, files, platform=target,
    )


def _core_wheels(folder: Path, origin: str):
    wheels = {runner: release_run.profile_wheel(folder, runner) for runner in release_run.PROFILE_RUNNERS}
    expected = {wheel.name for wheel in wheels.values()}
    if len(expected) != len(wheels):
        raise ValueError('a Core wheel matched more than one platform')
    if origin == 'locked' and (folder / 'core-source.json').is_file():
        expected.add('core-source.json')
    require_entries(folder, expected)
    return wheels


def core_set(folder: Path, origin: str) -> dict[str, dict]:
    wheels = _core_wheels(folder, origin)
    identities = {runner: core_identity(path, origin) for runner, path in wheels.items()}
    lock = lock_runtime.core_lock_text(list(wheels.values()), lock_runtime.core_requirement(), require_all_platforms=True)
    if any(archive_identity(path)[1] != identities[runner]['sha256'] for runner, path in wheels.items()):
        raise ValueError('the Core wheels changed during verification')
    if origin == 'locked' and lock != lock_runtime.CORE_LOCK.read_text(encoding='utf-8'):
        raise ValueError('the supplied Core wheels differ from core.lock')
    return identities


def _manifest(control: dict, packages: Path) -> dict:
    """Keep the reference inventory private. Only the platform distributions go in packages."""
    version = control['package']['version']
    artifacts = {'sdist': control['artifacts']['sdist']}
    for target in TARGETS.values():
        path = packages / wheel_name(version, target)
        artifacts[target] = build_release.artifact_record(build_release.read_wheel(path, version))
    return {
        **control, 'manifest_version': 2, 'artifacts': artifacts,
        'reference': {'wheel': control['artifacts']['wheel'], 'release': control['release']},
    }


def _tested_manifest(control: dict, receipts: dict, packages: Path) -> dict:
    bundle = _manifest(control, packages)
    return {**bundle, 'builder_contract': CONTRACT_NAME, 'receipts': receipts,
            'reference': {**bundle['reference'], 'tests': required_tests()}}


def _candidate_manifest(control: dict, builds: dict, packages: Path) -> dict:
    return {**_manifest(control, packages), 'builder_contract': CANDIDATE_CONTRACT, 'builds': builds}


_FIELDS = frozenset({'builder_contract', 'manifest_version', 'source', 'package', 'release', 'artifacts',
                     'runtime_payload', 'reference'})


def _require_shape(bundle: dict, contract: str, evidence: str) -> None:
    """One source archive, all three platforms and the evidence this kind of bundle carries."""
    problem = 'expected one source archive and all three installed platforms'
    if bundle.keys() != _FIELDS | {evidence} or bundle['builder_contract'] != contract:
        raise ValueError(problem)
    if bundle['manifest_version'] != 2 or bundle['source']['dirty'] is not False:
        raise ValueError(problem)
    _require_platforms(bundle, evidence, problem)


def _require_platforms(bundle, evidence, problem):
    if set(bundle[evidence]) != set(TARGETS) or set(bundle['artifacts']) != {'sdist', *TARGETS.values()}:
        raise ValueError(problem)


def _control(bundle: dict) -> tuple[dict, str]:
    """Rebuild the shared source's own manifest, and return it with its digest."""
    reference, artifacts = bundle['reference'], bundle['artifacts']
    control = {
        'builder_contract': build_release.BUILDER_CONTRACT, 'manifest_version': build_release.MANIFEST_VERSION,
        'package': bundle['package'], 'source': bundle['source'], 'release': reference['release'],
        'artifacts': {'wheel': reference['wheel'], 'sdist': artifacts['sdist']},
        'runtime_payload': bundle['runtime_payload'],
    }
    for release in (reference['release'], bundle['release']):
        problems = build_release.validate_manifest({**control, 'release': release})
        if problems:
            raise ValueError('; '.join(problems))
    return control, hashlib.sha256(build_release.serialize_manifest(control).encode()).hexdigest()


def _verify_archive(control: dict, packages: Path, *, tests: list[str] | None = None):
    """Check the files present and the source archive. ``tests`` reads it as an earlier release."""
    import relay_distribution

    artifacts = control['artifacts']
    version = control['package']['version']
    archive = f'daecore-{version}.tar.gz'
    require_entries(packages, {archive, *(wheel_name(version, target) for target in TARGETS.values())})
    previous = None if tests is None else PreviousRelease.read(packages / archive, tests)
    inputs = previous.inputs if previous else relay_distribution.inputs(ROOT)
    sdist = build_release.read_sdist(packages / archive, version, relay_inputs=inputs)
    payload = control['runtime_payload']
    if build_release.artifact_record(sdist) != artifacts['sdist']:
        raise ValueError('source archive differs from the verified build')
    if len(sdist.runtime) != payload['member_count'] or build_release.runtime_identity(sdist.runtime) != payload['identity']:
        raise ValueError('source archive differs from the verified build')
    if previous is None:
        build_release.require_runtime_payload('source archive', sdist.runtime)
        build_release.require_sdist_build_inputs(sdist)
    build_release.require_clean_residue(sdist.residue)
    return sdist, previous


def _verify_platform(bundle: dict, system: str, wheel: build_release.ArchiveContents,
                     sdist: build_release.ArchiveContents) -> None:
    """The recorded inventory and the shared app files must match this platform's wheel."""
    target = TARGETS[system]
    if bundle['artifacts'][target] != build_release.artifact_record(wheel):
        raise ValueError(f'the {system} wheel differs from its verified inventory')
    build_release.require_version_identity(version=bundle['package']['version'], wheel=wheel, sdist=sdist)
    common = tuple(item for item in wheel.runtime if not item.path.startswith('daecore/_relay/'))
    expected = relay_wheel.platform_payload({item.path: item.sha256 for item in sdist.runtime}, target)
    if common != tuple(item for item in sdist.runtime if item.path in expected):
        raise ValueError(f'the {system} wheel differs from the source archive')


def _reference_tests(reference, baseline):
    problem = 'invalid reference for the shared build'
    if reference.keys() != {'wheel', 'release', 'tests'} or reference['release']['production_eligible'] is not False:
        raise ValueError(problem)
    tests = reference['tests']
    if not isinstance(tests, list) or not tests:
        raise ValueError(problem)
    if baseline:
        return tests
    if tests != required_tests():
        raise ValueError(problem)
    return None


def _require_locked_cores(receipts, previous):
    cores = [item['core'] for item in receipts.values()]
    if any(core['origin'] != 'locked' for core in cores):
        raise ValueError('a release requires the locked Core on all three platforms')
    core_lock = previous.core_lock if previous else lock_runtime.CORE_LOCK.read_text(encoding='utf-8')
    locked = release_run.CORE_HASH.findall(core_lock)
    if sorted(core['sha256'] for core in cores) != sorted(locked):
        raise ValueError('the installed Core wheels differ from core.lock')


def verify(bundle: dict, packages: Path, *, baseline: bool = False) -> None:
    """Reproduce the source and platform checks without rebuilding any distribution."""
    _require_shape(bundle, CONTRACT_NAME, 'receipts')
    tests = _reference_tests(bundle['reference'], baseline)
    control, source = _control(bundle)
    sdist, previous = _verify_archive(control, packages, tests=tests)
    if bundle['release']['production_eligible']:
        _require_locked_cores(bundle['receipts'], previous)
    collection = None
    for system, target in TARGETS.items():
        receipt = bundle['receipts'][system]
        path = packages / wheel_name(control['package']['version'], target)
        wheel = check_wheel(path, receipt, system, receipt['core'], control, source, previous=previous)
        _verify_platform(bundle, system, wheel, sdist)
        cases = receipt['comparison']['collected']
        if collection is not None and collection != cases:
            raise ValueError('the Relay suites differed across platforms')
        collection = cases


def verify_candidate(bundle: dict, packages: Path) -> None:
    """Check every build in an untested bundle, which can never become a release."""
    _require_shape(bundle, CANDIDATE_CONTRACT, 'builds')
    if bundle['reference'].keys() != {'wheel', 'release'} or any(
            part['release']['production_eligible'] is not False for part in (bundle, bundle['reference'])):
        raise ValueError('an untested bundle cannot be released')
    control, _ = _control(bundle)
    sdist, _ = _verify_archive(control, packages)
    for system, target in TARGETS.items():
        path = packages / wheel_name(control['package']['version'], target)
        wheel = build_release.read_wheel(path, control['package']['version'])
        check_build(path, wheel, target, bundle['builds'][system], control)
        _verify_platform(bundle, system, wheel, sdist)


def _write_bundle(output: Path, artifacts: dict[Path, str], filename: str, describe, check) -> Path:
    """Copy the checked files, then describe and verify the copies."""
    # Leave no partial package directory for a later upload to mistake for a complete run.
    root = relay_wheel.new_output(ROOT, output)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        packages = Path(temp) / build_release.PACKAGES_DIRNAME
        packages.mkdir()
        for file, digest in artifacts.items():
            copy = packages / file.name
            shutil.copyfile(file, copy)
            if archive_identity(copy)[1] != digest:
                raise ValueError('artifact changed during assembly')
        require_entries(packages, {file.name for file in artifacts})
        bundle = describe(packages)
        check(bundle, packages)
        write_json(root / filename, bundle)
        packages.rename(root / build_release.PACKAGES_DIRNAME)
    return root


def candidate(args: argparse.Namespace, revision: str) -> Path:
    """Bundle the three new wheels for the installed verifier while their Relay tests run."""
    manifest = build_release.verified_relay_source(args.source, args.source_sha256, revision)
    version = manifest['package']['version']
    runners = release_run.PROFILE_RUNNERS
    require_entries(args.builds, {f'native-build-{runner}' for runner in runners})
    archive = manifest['artifacts']['sdist']
    artifacts = {args.source / build_release.PACKAGES_DIRNAME / archive['filename']: archive['sha256']}
    builds = {}
    for runner, (system, _) in runners.items():
        path = args.builds / f'native-build-{runner}' / wheel_name(version, TARGETS[system])
        require_entries(path.parent, {path.name})
        artifacts[path], builds[system] = getattr(args, TARGETS[system]).split()
    return _write_bundle(args.output, artifacts, CANDIDATE_FILENAME,
                         lambda packages: _candidate_manifest(manifest, builds, packages), verify_candidate)


def assemble(args: argparse.Namespace, revision: str) -> Path:
    manifest = build_release.verified_relay_source(args.source, args.source_sha256, revision)
    cores = core_set(args.cores, args.core)
    require_entries(args.runs, {f'relay-check-{runner}' for runner in cores})
    archive = manifest['artifacts']['sdist']
    artifacts = {args.source / build_release.PACKAGES_DIRNAME / archive['filename']: archive['sha256']}
    receipts = {}
    collection = None
    for runner, core in cores.items():
        system, _ = release_run.PROFILE_RUNNERS[runner]
        wheel, receipt = check_platform(
            args.runs / f'relay-check-{runner}', getattr(args, TARGETS[system]), system,
            core, manifest, args.source_sha256,
        )
        comparison = receipt['comparison']
        if collection is not None and comparison['collected'] != collection:
            raise ValueError('the Relay suites differed across platforms')
        collection = comparison['collected']
        artifacts[wheel] = comparison['sha256']
        receipts[system] = receipt
    return _write_bundle(args.output, artifacts, build_release.MANIFEST_FILENAME,
                         lambda packages: _tested_manifest(manifest, receipts, packages), verify)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    untested = commands.add_parser('candidate')
    evidence = commands.add_parser('record')
    bundle = commands.add_parser('assemble')
    for command in (untested, evidence, bundle):
        command.add_argument('--source-sha256', required=True)
    for command in (evidence, bundle):
        command.add_argument('--core', choices=('locked', 'built'), required=True)
        command.add_argument('--cores', type=Path, required=True)
    evidence.add_argument('--runner', choices=release_run.PROFILE_RUNNERS, required=True)
    evidence.add_argument('--package', type=Path, required=True)
    evidence.add_argument('--results', type=Path, required=True)
    evidence.add_argument('--native-sha256', required=True)
    for target in TARGETS.values():
        untested.add_argument(f'--{target}', required=True, help='independent wheel and Relay build digests, in that order')
        bundle.add_argument(f'--{target}', required=True, help='independent installation receipt digest')
    for command in (untested, bundle):
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    untested.add_argument('--builds', type=Path, required=True)
    bundle.add_argument('--runs', type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if args.command == 'record':
        print(f'{sys.platform}={record(args)}')
    else:
        revision, _ = build_release.git_candidate_state()
        if args.command == 'candidate':
            print(f'Untested candidate: {candidate(args, revision)}')
        else:
            print(f'Non-publishable Relay rehearsal: {assemble(args, revision)}')


if __name__ == '__main__':
    main()
