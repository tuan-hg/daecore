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
from importlib import metadata, util
from pathlib import Path

import build_release
import lock_runtime
import relay_artifact
import relay_wheel
import release_run
from archive_safety import MAX_METADATA_BYTES, archive_identity
from installation_verifier.release_evidence import read_release_receipt

ROOT = build_release.ROOT
CONTRACT = ROOT / 'tests/relay/contract'
INSTALLATION_TESTS = ('installed.py', 'portable.py', 'managed.py', 'qualification.py')
TARGETS = {'Windows': 'win32', 'Darwin': 'darwin', 'Linux': 'linux'}
RECEIPT = 'receipt.json'


def write_json(path: Path, data: dict) -> str:
    with path.open('xb') as stream:
        stream.write((json.dumps(data, sort_keys=True, indent=2) + '\n').encode())
    return archive_identity(path)[1]


def runtime_digest(members: dict[str, str]) -> str:
    return build_release.runtime_identity([build_release.Member(k, v) for k, v in sorted(members.items())])


def check_cases(result: dict) -> None:
    """Independently require every test function, both arms and all three pytest phases."""
    cases = result.get('cases')
    if not isinstance(cases, dict) or result.get('collected') != sorted(cases):
        raise ValueError('test results differ from the collected Relay cases')
    required = set()
    for path in [*CONTRACT.glob('test_*.py'), *(CONTRACT / name for name in INSTALLATION_TESTS)]:
        for node in ast.parse(path.read_bytes()).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
                required.add(f'{path.relative_to(ROOT).as_posix()}::{node.name}')
    if not required or {name.partition('[')[0] for name in cases} != required:
        raise ValueError('expected all comparison, installation and portability tests')
    for name, phases in cases.items():
        if phases != [['setup', 'passed'], ['call', 'passed'], ['teardown', 'passed']]:
            raise ValueError(f'incomplete or unsuccessful Relay case: {name}')
        if Path(name.partition('::')[0]).name in {'test_bootstrap.py', *INSTALLATION_TESTS}:
            continue
        match = re.fullmatch(r'(.+)\[(reference|candidate)(-.*)?\]', name)
        if not match or any(f'{match[1]}[{arm}{match[3] or ""}]' not in cases for arm in ('reference', 'candidate')):
            raise ValueError(f'missing paired Relay comparison: {name}')


def installed_core() -> str:
    """Measure the active interpreter's actual Core package, including the native library."""
    spec = util.find_spec('daecore_core')
    package = Path(metadata.distribution('daecore-core').locate_file('daecore_core'))
    if spec is None or not spec.origin or not (package / '__init__.py').samefile(spec.origin):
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
    if ('daecore_core/__init__.py' not in members
            or not any(re.fullmatch(r'daecore_core/_native\.[^/]+\.(so|pyd)', name) for name in members)
            or archive_identity(path)[1] != digest):
        raise ValueError('missing or changed Core payload')
    return {'origin': origin, 'filename': path.name, 'sha256': digest, 'runtime': runtime_digest(members)}


def read_json(path: Path, expected: str | None = None) -> dict:
    size, digest = archive_identity(path)
    if size > MAX_METADATA_BYTES or (expected is not None and digest != expected):
        raise ValueError('wrong Relay receipt size or digest')
    result = read_release_receipt(path)
    if not isinstance(result, dict) or archive_identity(path)[1] != digest:
        raise ValueError('invalid or changed Relay receipt')
    return result


def require_entries(folder: Path, names: set[str]) -> None:
    info = folder.lstat()
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_reparse_tag', 0)
            or {p.name for p in folder.iterdir()} != names):
        raise ValueError(f'expected exactly {sorted(names)} in {folder.name}')


def wheel_name(version: str, target: str) -> str:
    return f'daecore-{version}-{relay_wheel.wheel_tag(target)}.whl'


def compare_run(result: dict, system: str, core: dict, wheel: build_release.ArchiveContents) -> None:
    expected = {
        'system': system, 'wheel': wheel.filename, 'sha256': wheel.sha256, 'core': core['runtime'],
        'installed': build_release.runtime_identity(wheel.runtime),
    }
    if (not isinstance(result, dict) or result.keys() != expected.keys() | {'collected', 'cases'}
            or any(result[key] != value for key, value in expected.items())):
        raise ValueError('the installed app, Core or platform differs from the comparison')
    check_cases(result)


def check_program(wheel: Path, target: str, version: str, native: str) -> dict[str, bytes]:
    relay_wheel.verify_metadata(wheel, version, platform=target)
    files = {name: data for name, data in build_release.residue.wheel_members(wheel)
             if name.startswith(relay_wheel.DIRECTORY + '/')}
    relay_wheel.require_build(ROOT, files, native, platform=target)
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
    check_program(path, sys.platform, version, args.native_sha256)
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
    if (receipt.keys() != {'source_sha256', 'core', 'native_sha256', 'comparison'}
            or receipt['source_sha256'] != source or receipt['core'] != core):
        raise ValueError('wrong shared source or Core in the Relay receipt')
    wheel = build_release.read_wheel(path, version)
    compare_run(receipt['comparison'], system, core, wheel)
    build_release.require_clean_residue(wheel.residue)
    build_release.require_runtime_payload('Relay wheel', wheel.runtime)
    files = check_program(path, target, version, receipt['native_sha256'])
    relay_wheel.compare_members(
        {item['path']: item['sha256'] for item in manifest['artifacts']['wheel']['members']},
        {item.path: item.sha256 for item in wheel.members}, version, files,
    )
    return path, receipt


def core_set(folder: Path, origin: str) -> dict[str, dict]:
    wheels = {runner: release_run.profile_wheel(folder, runner) for runner in release_run.PROFILE_RUNNERS}
    expected = {wheel.name for wheel in wheels.values()}
    if len(expected) != len(wheels):
        raise ValueError('a Core wheel matched more than one platform')
    if origin == 'locked' and (folder / 'core-source.json').is_file():
        expected.add('core-source.json')
    require_entries(folder, expected)
    identities = {runner: core_identity(path, origin) for runner, path in wheels.items()}
    lock = lock_runtime.core_lock_text(list(wheels.values()), lock_runtime.core_requirement(), require_all_platforms=True)
    if any(archive_identity(path)[1] != identities[runner]['sha256'] for runner, path in wheels.items()):
        raise ValueError('the Core wheels changed during verification')
    if origin == 'locked' and lock != lock_runtime.CORE_LOCK.read_text(encoding='utf-8'):
        raise ValueError('the supplied Core wheels differ from core.lock')
    return identities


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

    # Leave no partial package directory for a later upload to mistake for a complete run.
    root = relay_wheel.new_output(ROOT, args.output)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        packages = Path(temp) / build_release.PACKAGES_DIRNAME
        packages.mkdir()
        for file, digest in artifacts.items():
            copy = packages / file.name
            shutil.copyfile(file, copy)
            if archive_identity(copy)[1] != digest:
                raise ValueError('artifact changed during assembly')
        require_entries(packages, {file.name for file in artifacts})
        write_json(root / 'rehearsal.json', {
            'revision': revision, 'production_eligible': False, 'receipts': receipts,
            'packages': {file.name: digest for file, digest in artifacts.items()},
        })
        packages.rename(root / build_release.PACKAGES_DIRNAME)
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    evidence = commands.add_parser('record')
    bundle = commands.add_parser('assemble')
    for command in (evidence, bundle):
        command.add_argument('--source-sha256', required=True)
        command.add_argument('--core', choices=('locked', 'built'), required=True)
        command.add_argument('--cores', type=Path, required=True)
    evidence.add_argument('--runner', choices=release_run.PROFILE_RUNNERS, required=True)
    evidence.add_argument('--package', type=Path, required=True)
    evidence.add_argument('--results', type=Path, required=True)
    evidence.add_argument('--native-sha256', required=True)
    for target in TARGETS.values():
        bundle.add_argument(f'--{target}', required=True, help='independent installation receipt digest')
    bundle.add_argument('--source', type=Path, required=True)
    bundle.add_argument('--runs', type=Path, required=True)
    bundle.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'record':
        print(f'{sys.platform}={record(args)}')
    else:
        revision, _ = build_release.git_candidate_state()
        print(f'Non-publishable Relay rehearsal: {assemble(args, revision)}')


if __name__ == '__main__':
    main()
