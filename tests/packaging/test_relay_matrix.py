"""Exercise the cross-platform handoff without pretending to execute a foreign binary."""
import argparse
import base64
import copy
import csv
import hashlib
import io
import shutil
import subprocess
import sys
import zipfile

import pytest
import relay_artifact
import relay_distribution
import relay_matrix as matrix
import relay_source
import relay_wheel
import release_run

PROGRAMS = {
    'win32': b'MZ' + bytes(58) + b'\x40\0\0\0PE\0\0\x64\x86',
    'linux': b'\x7fELF\x02\x01' + bytes(12) + b'\x3e\0',
    'darwin': b'\xcf\xfa\xed\xfe\x0c\0\0\x01',
}
REVISION = 'a' * 40


def _cases(root):
    # Exercise the live collection, including the parametrized comparisons.
    paths = [*matrix.CONTRACT.glob('test_*.py'), *(matrix.CONTRACT / name for name in matrix.INSTALLATION_TESTS)]
    paths.append(matrix.ROOT / 'tests/filesystem/test_file_checker.py')
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-p', 'no:xdist', '--collect-only', '-q', f'--basetemp={root / "collect"}', *paths,
         '--relay-wheel=collect', '--relay-wheel-sha256=collect', '--relay-tools=collect'],
        cwd=matrix.ROOT, capture_output=True, text=True, timeout=90, check=True,
    )
    return {name: [['setup', 'passed'], ['call', 'passed'], ['teardown', 'passed']]
            for name in result.stdout.splitlines() if name.startswith(('tests/relay/contract/', 'tests/filesystem/')) and '::' in name}


# Every GPU file in the source archive, and the platforms whose wheels keep it.
GPU_FILES = {
    '_scoring/scorer.dll': {'win32'}, '_cuda/cufft64_11.dll': {'win32'},
    '_scoring/scorer.so': {'linux'}, '_cuda/libcufft.so': {'linux'}, '_cuda/libcurand.so': {'linux'},
    '_scoring/ettin.onnx': {'win32', 'linux'}, '_scoring/ettin-vulkan.onnx': {'win32', 'linux'},
    '_cuda/search.onnx': {'win32', 'linux'},
}


def _without_other_gpu_files(files, target):
    foreign = {f'daecore/inference/{name}' for name, platforms in GPU_FILES.items() if target not in platforms}
    assert foreign <= set(files)
    return {name: data for name, data in files.items() if name not in foreign}


def _platform_wheel(path, control, version, target):
    """Write real wheel metadata and hashes around inert target headers."""
    with zipfile.ZipFile(control) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    files = _without_other_gpu_files(files, target)
    info = f'daecore-{version}.dist-info'
    files.pop(f'{info}/RECORD')
    files[f'{info}/WHEEL'] = (
        f'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {relay_wheel.wheel_tag(target)}\n'
    ).encode()
    program = f'daecore/_relay/{relay_wheel.program_name(target)}'
    files[program] = PROGRAMS[target]
    checker = f'daecore/_relay/{relay_artifact.checker_name(target)}'
    files[checker] = PROGRAMS[target] + b'checker'
    files['daecore/_relay/THIRD-PARTY.txt'] = b'notices'
    records = io.StringIO()
    writer = csv.writer(records)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
            writer.writerow([name, f'sha256={digest}', len(data)])
            entry = zipfile.ZipInfo(name)
            entry.external_attr = (0o100755 if name in (program, checker) else 0o100644) << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        writer.writerow([f'{info}/RECORD', '', ''])
        archive.writestr(f'{info}/RECORD', records.getvalue())


@pytest.fixture(scope='module')
def trial(tmp_path_factory, build_release):
    root = tmp_path_factory.mktemp('platforms')
    source = root / 'source'
    cores = root / 'cores'
    runs = root / 'runs'
    packages = source / 'packages'
    packages.mkdir(parents=True)
    cores.mkdir()
    runs.mkdir()
    inputs = relay_distribution.inputs(matrix.ROOT)
    relay_distribution.build(matrix.ROOT, packages, inputs)
    control, archive = build_release.select_artifacts(packages)
    version = build_release.package_version()
    manifest = build_release.build_manifest(
        version=version, revision=REVISION, dirty=False, release_tag=None,
        wheel=build_release.read_wheel(control, version),
        sdist=build_release.read_sdist(archive, version, relay_inputs=inputs),
    )
    digest = matrix.write_json(source / build_release.MANIFEST_FILENAME, manifest)
    args = argparse.Namespace(source=source, source_sha256=digest, core='built', cores=cores, runs=runs)
    cases = _cases(root)
    crate = relay_source.source_files(matrix.ROOT)
    core_version = matrix.lock_runtime.core_requirement().split('==')[1]
    for runner, (system, _) in release_run.PROFILE_RUNNERS.items():
        target = matrix.TARGETS[system]
        folder = runs / f'relay-check-{runner}'
        folder.mkdir()
        path = folder / matrix.wheel_name(version, target)
        _platform_wheel(path, control, version, target)
        wheel = build_release.read_wheel(path, version)
        core = cores / f'daecore_core-{core_version}-cp314-cp314-{relay_wheel.PLATFORMS[target]}.whl'
        with zipfile.ZipFile(core, 'w') as archive:
            archive.writestr('daecore_core/__init__.py', b'')
            archive.writestr('daecore_core/_native.cp314.pyd' if system == 'Windows'
                             else 'daecore_core/_native.cp314.so', PROGRAMS[target])
        identity = matrix.core_identity(core, 'built')
        receipt = {
            'source_sha256': digest,
            'native_sha256': relay_artifact.build_identity(
                crate, PROGRAMS[target], b'notices', checker=PROGRAMS[target] + b'checker', platform=target,
            ),
            'core': identity,
            'comparison': {
                'system': system, 'wheel': path.name, 'sha256': wheel.sha256, 'core': identity['runtime'],
                'installed': build_release.runtime_identity(wheel.runtime), 'cases': cases, 'collected': sorted(cases),
            },
        }
        setattr(args, target, matrix.write_json(folder / matrix.RECEIPT, receipt))
    return args, manifest


def test_exact_union_excludes_control_wheel_and_preserves_installed_proof(trial, tmp_path):
    args = copy.copy(trial[0])
    args.output = tmp_path / 'complete'
    bundle = matrix.assemble(args, REVISION)
    record = matrix.read_json(bundle / matrix.build_release.MANIFEST_FILENAME)
    assert record['release']['production_eligible'] is False
    assert set(record['receipts']) == set(matrix.TARGETS)
    files = {p.name: matrix.archive_identity(p)[1] for p in (bundle / 'packages').iterdir()}
    assert {entry['filename']: entry['sha256'] for entry in record['artifacts'].values()} == files and len(files) == 4
    assert not matrix.build_release.verify_bundle(record, bundle / 'packages')
    verify = subprocess.run(
        [sys.executable, '-S', matrix.ROOT / 'scripts/build_release.py', '--verify-manifest',
         bundle / matrix.build_release.MANIFEST_FILENAME],
        capture_output=True, text=True, check=False,
    )
    assert verify.returncode == 0, verify.stdout + verify.stderr
    forged = copy.deepcopy(record)
    forged['release'] = {'production_eligible': True, 'release_tag': f"v{record['package']['version']}",
                         'ineligible_reason': None}
    assert 'locked Core' in matrix.build_release.verify_bundle(forged, bundle / 'packages')[0]
    for receipt in forged['receipts'].values():
        receipt['core']['origin'] = 'locked'
    assert 'core.lock' in matrix.build_release.verify_bundle(forged, bundle / 'packages')[0]
    damaged = copy.deepcopy(record)
    damaged['receipts']['Linux']['comparison']['collected'].pop()
    assert matrix.build_release.verify_bundle(damaged, bundle / 'packages')
    damaged = copy.deepcopy(record)
    damaged['artifacts']['win32']['members'].pop()
    assert matrix.build_release.verify_bundle(damaged, bundle / 'packages')
    assert sum(name.endswith('.tar.gz') for name in files) == 1
    assert not any(name.endswith('any.whl') for name in files)
    with pytest.raises(ValueError, match='clean candidate'):
        matrix.assemble(args, 'b' * 40)
    with pytest.raises(ValueError, match='core.lock'):
        matrix.core_set(args.cores, 'locked')


def test_installer_checks_the_complete_bundle_and_selects_its_platform(trial, tmp_path):
    import verify_installation
    from installation_verifier import equivalence, relay_install

    args = copy.copy(trial[0])
    args.output = tmp_path / 'installer'
    bundle = matrix.assemble(args, REVISION)
    manifest = bundle / matrix.build_release.MANIFEST_FILENAME
    wheel, sdist, payload = verify_installation._resolve_artifacts(manifest)
    assert wheel.name == matrix.wheel_name(matrix.build_release.package_version(), sys.platform)
    evidence = verify_installation._artifact_digests(payload, manifest_path=manifest)
    assert matrix.archive_identity(wheel)[1] == evidence['wheel_sha256']
    assert matrix.archive_identity(sdist)[1] == evidence['sdist_sha256']
    expected = relay_install.RelayWheel.from_bundle(wheel, manifest)
    shared = _without_other_gpu_files(equivalence.manifest_payload(manifest, 'sdist'), sys.platform)
    assert equivalence.common_payload(manifest, expected.members) == shared
    tools = tmp_path / 'update'
    assert expected.build_settings(tools).is_file()
    assert (tools / relay_wheel.program_name()).read_bytes() == PROGRAMS[sys.platform]
    assert (tools / relay_artifact.checker_name()).read_bytes() == PROGRAMS[sys.platform] + b'checker'
    assert (tools / relay_wheel.NOTICES).read_bytes() == b'notices'
    damaged = expected.members.copy()
    del damaged[f'{relay_wheel.DIRECTORY}/{relay_wheel.program_name()}']
    with pytest.raises(KeyError):
        equivalence.common_payload(manifest, damaged)
    foreign = next(file for file in wheel.parent.glob('*.whl') if file != wheel)
    foreign.unlink()
    with pytest.raises(SystemExit, match='bundle is invalid'):
        verify_installation._resolve_artifacts(manifest)
    wheel.write_bytes(b'changed')
    with pytest.raises(ValueError, match='wheel changed'):
        expected.build_settings(tmp_path / 'changed')


def _untested(trial, folder):
    """The same wheels as the tested bundle, named by the digests each build job reports."""
    args = copy.copy(trial[0])
    args.builds = folder / 'builds'
    args.output = folder / 'untested'
    for runner, (system, _) in release_run.PROFILE_RUNNERS.items():
        receipt = matrix.read_json(args.runs / f'relay-check-{runner}' / matrix.RECEIPT)
        wheel = receipt['comparison']['wheel']
        build = args.builds / f'native-build-{runner}'
        build.mkdir(parents=True)
        shutil.copyfile(args.runs / f'relay-check-{runner}' / wheel, build / wheel)
        setattr(args, matrix.TARGETS[system], f"{receipt['comparison']['sha256']} {receipt['native_sha256']}")
    return args


def test_the_verifier_can_start_before_the_relay_tests_but_a_release_cannot(trial, tmp_path):
    import verify_installation

    builder = matrix.build_release
    folder = matrix.candidate(_untested(trial, tmp_path), REVISION)
    manifest, packages = folder / matrix.CANDIDATE_FILENAME, folder / 'packages'
    wheel, sdist, payload = verify_installation._resolve_artifacts(manifest)
    assert wheel.name == matrix.wheel_name(builder.package_version(), sys.platform)

    # Publishing compares these digests with the tested bundle's files.
    args = copy.copy(trial[0])
    args.output = tmp_path / 'tested'
    tested = matrix.assemble(args, REVISION)
    evidence = verify_installation._artifact_digests(payload, manifest_path=manifest)
    for file, key in ((wheel, 'wheel_sha256'), (sdist, 'sdist_sha256')):
        assert matrix.archive_identity(tested / 'packages' / file.name)[1] == evidence[key]

    assert builder.verify_bundle(payload, packages)
    assert builder.verify_bundle(payload, packages, require_contents=False)
    with pytest.raises(SystemExit, match='bundle is invalid'):
        verify_installation._resolve_artifacts(manifest, baseline=True)
    renamed = manifest.rename(folder / builder.MANIFEST_FILENAME)
    checked = subprocess.run(
        [sys.executable, '-S', matrix.ROOT / 'scripts/build_release.py', '--verify-manifest', renamed],
        capture_output=True, text=True, check=False,
    )
    assert checked.returncode != 0 and 'invalid platform bundle' in checked.stdout + checked.stderr
    version = builder.package_version()
    with pytest.raises(builder.ReleaseError, match='tested three-platform bundle'):
        builder._tag_verified_bundle(folder, REVISION, version, f'v{version}')
    # Claiming the release contract does not supply the missing test receipts.
    claimed = {**payload, 'builder_contract': matrix.CONTRACT_NAME}
    assert builder.verify_bundle(claimed, packages, untested=True)
    renamed.unlink()
    matrix.write_json(renamed, claimed)
    with pytest.raises(builder.ReleaseError, match='installed platforms'):
        builder._tag_verified_bundle(folder, REVISION, version, f'v{version}')


@pytest.mark.parametrize('defect', ['program', 'wheel', 'missing', 'swapped', 'extra', 'inventory', 'release', 'receipts'])
def test_an_untested_bundle_still_proves_each_build(trial, tmp_path, defect):
    args = _untested(trial, tmp_path)
    windows = args.builds / 'native-build-windows-latest'
    if defect == 'program':
        args.win32 = f"{args.win32.split()[0]} {'0' * 64}"
    elif defect == 'wheel':
        with next(windows.iterdir()).open('ab') as stream:
            stream.write(b'changed')
    elif defect == 'missing':
        shutil.rmtree(windows)
    elif defect == 'swapped':
        shutil.rmtree(windows)
        shutil.copytree(args.builds / 'native-build-macos-latest', windows)
    elif defect == 'extra':
        (windows / 'other.whl').touch()
    else:
        folder = matrix.candidate(args, REVISION)
        bundle = matrix.read_json(folder / matrix.CANDIDATE_FILENAME)
        assert not matrix.build_release.verify_bundle(bundle, folder / 'packages', untested=True)
        if defect == 'inventory':
            bundle['artifacts']['win32']['members'].pop()
        elif defect == 'release':
            bundle['release'] = {'production_eligible': True, 'release_tag': f"v{bundle['package']['version']}",
                                 'ineligible_reason': None}
        else:
            bundle['receipts'] = {}
        assert matrix.build_release.verify_bundle(bundle, folder / 'packages', untested=True)
        return
    with pytest.raises(ValueError):
        matrix.candidate(args, REVISION)
    assert not (args.output / matrix.CANDIDATE_FILENAME).exists()


def test_an_older_platform_release_uses_its_own_sources_and_evidence(trial, tmp_path, monkeypatch):
    import verify_installation

    args = copy.copy(trial[0])
    args.output = tmp_path / 'previous'
    bundle = matrix.assemble(args, REVISION)
    manifest = bundle / matrix.build_release.MANIFEST_FILENAME
    packages = bundle / 'packages'
    # A new checkout has different build inputs and an extra required test.
    # None of those can furnish evidence for the earlier release.
    checkout = tmp_path / 'other'
    tests = checkout / 'tests/relay/contract'
    shutil.copytree(matrix.CONTRACT, tests, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(matrix.ROOT / 'tests/filesystem', checkout / 'tests/filesystem', ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.setattr(matrix, 'ROOT', checkout)
    monkeypatch.setattr(matrix, 'CONTRACT', tests)
    (tests / 'test_added.py').write_text('def test_new_requirement(): pass\n', encoding='utf-8')
    with pytest.raises(SystemExit, match='invalid reference'):
        verify_installation._resolve_artifacts(manifest)
    wheel, _, recorded = verify_installation._resolve_artifacts(manifest, baseline=True)
    assert wheel.name == matrix.wheel_name(recorded['package']['version'], sys.platform)
    for defect in ('native', 'case', 'helper', 'inventory'):
        bad = copy.deepcopy(recorded)
        receipt = bad['receipts']['Windows']
        if defect == 'native':
            receipt['native_sha256'] = '0' * 64
        elif defect == 'case':
            result = receipt['comparison']
            del result['cases'][result['collected'].pop()]
        elif defect == 'helper':
            bad['artifacts']['sdist']['sha256'] = '0' * 64
        else:
            bad['reference']['tests'].pop()
        assert matrix.build_release.verify_bundle(bad, packages, require_contents=False), defect


def test_relay_results_alone_cannot_qualify_the_app(trial):
    args, _ = trial
    receipt = matrix.read_json(args.runs / 'relay-check-windows-latest' / matrix.RECEIPT)
    result = receipt['comparison']
    checker = {name for name in result['cases'] if name.startswith('tests/filesystem/')}
    assert checker
    for name in checker:
        result['cases'].pop(name)
        result['collected'].remove(name)
    with pytest.raises(ValueError, match='expected all comparison'):
        matrix.check_cases(result)


def test_record_requires_the_installed_core_and_pins_the_matching_receipt(trial, tmp_path):
    args = copy.copy(trial[0])
    args.runner, = [key for key, (system, _) in release_run.PROFILE_RUNNERS.items()
                    if system == matrix.platform.system()]
    args.package = shutil.copytree(args.runs / f'relay-check-{args.runner}', tmp_path / 'package')
    receipt = args.package / matrix.RECEIPT
    data = matrix.read_json(receipt)
    receipt.unlink()
    args.results = tmp_path / 'results.json'
    args.native_sha256 = data['native_sha256']
    matrix.write_json(args.results, {**data['comparison'], 'core': '1' * 64})
    with pytest.raises(ValueError, match='installed'):
        matrix.record(args)
    assert not receipt.exists()
    args.results.unlink()
    matrix.write_json(args.results, data['comparison'])
    assert matrix.record(args) == getattr(args, sys.platform)
    assert matrix.read_json(receipt) == data


def test_missing_extra_and_swapped_platforms_cannot_supply_a_bundle(trial, tmp_path):
    args = copy.copy(trial[0])
    args.output = tmp_path / 'complete'
    args.runs = tmp_path / 'runs'
    args.runs.mkdir()
    for runner in ('windows-latest', 'ubuntu-latest'):
        name = f'relay-check-{runner}'
        shutil.copytree(trial[0].runs / name, args.runs / name)
    with pytest.raises(ValueError, match='exactly'):
        matrix.assemble(args, REVISION)
    shutil.copytree(args.runs / 'relay-check-windows-latest', args.runs / 'relay-check-macos-latest')
    with pytest.raises(ValueError, match='exactly'):
        matrix.assemble(args, REVISION)
    (args.runs / 'extra').mkdir()
    with pytest.raises(ValueError, match='exactly'):
        matrix.assemble(args, REVISION)
    assert not args.output.exists()


def test_all_platforms_must_run_the_same_parameters(trial, tmp_path):
    args = copy.copy(trial[0])
    args.output = tmp_path / 'complete'
    args.runs = shutil.copytree(args.runs, tmp_path / 'runs')
    path = args.runs / 'relay-check-macos-latest' / matrix.RECEIPT
    data = matrix.read_json(path)
    result = data['comparison']
    for name in list(result['collected']):
        if name.endswith('-closed1]'):
            result['collected'].remove(name)
            result['cases'].pop(name)
    path.unlink()
    args.darwin = matrix.write_json(path, data)
    with pytest.raises(ValueError, match='differed'):
        matrix.assemble(args, REVISION)
    assert not args.output.exists()


@pytest.mark.parametrize('field', [
    'source_sha256', 'native_sha256', 'core', 'system', 'wheel', 'sha256', 'installed', 'untrusted', 'changed-core',
    'skipped', 'partial', 'omit-installed', 'omit-managed', 'omit-qualification', 'arm', 'duplicate', 'teardown', 'wrong-pin',
    'extra-file', 'other-wheel',
])
def test_inconsistent_receipt_is_rejected_even_after_rehash(trial, tmp_path, field):
    args, manifest = trial
    folder = shutil.copytree(args.runs / 'relay-check-windows-latest', tmp_path / 'one')
    path = folder / matrix.RECEIPT
    data = matrix.read_json(path)
    core = dict(data['core'])
    result = data['comparison']
    name = next(name for name in result['cases'] if '[candidate-' in name)
    if field in ('source_sha256', 'native_sha256'):
        data[field] = '0' * 64
    elif field == 'changed-core':
        data['core']['sha256'] = '0' * 64
    elif field == 'skipped':
        result['cases'][name][1][1] = 'skipped'
    elif field == 'teardown':
        result['cases'][name].pop()
    elif field == 'duplicate':
        result['collected'].append(name)
    elif field in ('partial', 'arm'):
        result['cases'].pop(name)
        if field == 'arm':
            result['collected'].remove(name)
    elif field.startswith('omit-'):
        missing = next(n for n in result['cases'] if f'/{field.removeprefix("omit-")}.py::' in n)
        result['cases'].pop(missing)
        result['collected'].remove(missing)
    elif field == 'extra-file':
        (folder / 'other.whl').touch()
    elif field == 'other-wheel':
        with (folder / result['wheel']).open('ab') as stream:
            stream.write(b'changed')
    elif field != 'wrong-pin':
        result[field] = '0' * 64
    path.unlink()
    pin = matrix.write_json(path, data)
    with pytest.raises(ValueError):
        matrix.check_platform(folder, args.linux if field == 'wrong-pin' else pin, 'Windows',
                              core, manifest, args.source_sha256)


def test_binary_headers_and_build_hashes_cannot_be_relabelled():
    for target, program in PROGRAMS.items():
        matrix.relay_artifact.check_target(program, target)
        for other in set(PROGRAMS) - {target}:
            with pytest.raises(ValueError):
                matrix.relay_artifact.check_target(program, other)
            assert (relay_artifact.build_identity({}, program, b'text', checker=b'checker', platform=target)
                    != relay_artifact.build_identity({}, program, b'text', checker=b'checker', platform=other))
