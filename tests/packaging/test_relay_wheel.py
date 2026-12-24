"""Relay rehearsals must leave the universal release contract intact."""
import copy
import hashlib
import sys
import zipfile
from pathlib import Path

import pytest
import relay_artifact
import relay_source
import relay_wheel

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('platform', ['win32', 'linux', 'darwin'])
def test_gpu_inventory_includes_the_graphs_and_only_the_target_library(platform):
    libraries = {'win32': ['_scoring/scorer.dll', '_cuda/cufft64_11.dll'],
                 'linux': ['_scoring/scorer.so', '_cuda/libcufft.so', '_cuda/libcurand.so'], 'darwin': []}
    graphs = ['_scoring/ettin.onnx', '_scoring/ettin-vulkan.onnx', '_cuda/search.onnx']
    paths = [f'daecore/inference/{name}' for name in (*libraries['win32'], *libraries['linux'], *graphs)]
    info = 'daecore-1.0.dist-info'
    original = {**dict.fromkeys(paths, 'pinned'), f'{info}/WHEEL': 'old', f'{info}/RECORD': 'old'}
    expected = {f'{info}/WHEEL': 'new', f'{info}/RECORD': 'new'}
    if libraries[platform]:
        expected |= {f'daecore/inference/{name}': 'pinned' for name in (*libraries[platform], *graphs)}
    relay_wheel.compare_members(original, expected, '1.0', {}, platform=platform)
    for path in paths:
        with pytest.raises(ValueError, match='differences'):
            relay_wheel.compare_members(original, {**expected, path: 'wrong'}, '1.0', {}, platform=platform)
        if path in expected:
            missing = expected.copy()
            del missing[path]
            with pytest.raises(ValueError, match='differences'):
                relay_wheel.compare_members(original, missing, '1.0', {}, platform=platform)


def test_rehearsal_requires_all_inputs_and_never_accepts_a_release_tag(build_release, tmp_path):
    options = ['--relay-wheel', str(tmp_path / 'trial'), '--relay-build', str(tmp_path),
               '--relay-sha256', 'a' * 64]
    assert build_release.parse_args(options).relay_wheel == tmp_path / 'trial'
    for invalid in (options[:2], options[2:], options[:-2], [*options, '--release-tag', 'v9.9.9'],
                    [*options, '--packages-dir', 'packages'], [*options, '--verify-manifest', 'm.json']):
        with pytest.raises(SystemExit):
            build_release.parse_args(invalid)
    assert not (tmp_path / 'trial').exists()


def test_relay_destination_refuses_existing_or_in_tree_output(tmp_path):
    (tmp_path / 'keep').write_bytes(b'keep')
    for path in (tmp_path, tmp_path / 'dry-run'):
        with pytest.raises(ValueError, match='fresh'):
            relay_wheel.new_output(tmp_path, path)
    assert (tmp_path / 'keep').read_bytes() == b'keep'


def test_relay_build_refuses_changed_files_before_opening_a_program(tmp_path):
    binary = tmp_path / relay_wheel.program_name()
    checker = tmp_path / relay_artifact.checker_name()
    checker.write_bytes(b'checker')
    notices = tmp_path / 'THIRD-PARTY.txt'
    binary.write_bytes(b'not an executable')
    binary.chmod(0o700)
    notices.write_bytes(b'notices')
    files = relay_source.source_files(ROOT)
    expected = relay_artifact.build_identity(files, binary.read_bytes(), notices.read_bytes(),
                                             checker=checker.read_bytes())
    for path in (binary, checker, notices):
        data = path.read_bytes()
        path.write_bytes(data + b'!')
        with pytest.raises(ValueError, match='digest'):
            relay_wheel.verified_files(ROOT, tmp_path, expected)
        path.write_bytes(data)
    stale = relay_artifact.build_identity({**files, 'Cargo.lock': b'other'}, binary.read_bytes(), notices.read_bytes(),
                                             checker=checker.read_bytes())
    with pytest.raises(ValueError, match='digest'):
        relay_wheel.verified_files(ROOT, tmp_path, stale)


def test_only_the_named_native_files_and_their_wheel_metadata_may_differ():
    info = 'daecore-1.0.dist-info'
    original = {'daecore/relay.py': 'a', f'{info}/METADATA': 'b', f'{info}/WHEEL': 'c', f'{info}/RECORD': 'd'}
    files = {f'daecore/_relay/{relay_wheel.program_name()}': b'exe', 'daecore/_relay/THIRD-PARTY.txt': b'licenses'}
    added = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    actual = {**original, **added, f'{info}/WHEEL': 'e', f'{info}/RECORD': 'f'}
    relay_wheel.compare_members(original, actual, '1.0', files)
    for key in (*files, 'daecore/relay.py', f'{info}/METADATA', 'daecore/_relay/unknown.dll'):
        with pytest.raises(ValueError, match='differences'):
            relay_wheel.compare_members(original, {**actual, key: 'changed'}, '1.0', files)
        if key in actual:
            with pytest.raises(ValueError, match='differences'):
                relay_wheel.compare_members(original, {k: v for k, v in actual.items() if k != key}, '1.0', files)
    with pytest.raises(ValueError, match='overwrite'):
        relay_wheel.compare_members({**original, 'daecore/_RELAY/tool': 'f'}, actual, '1.0', files)


def test_platform_tag_and_metadata_are_checked_independently(tmp_path):
    tag = relay_wheel.wheel_tag()
    wheel = tmp_path / f'daecore-1.0-{tag}.whl'
    exe = relay_wheel.program_name()
    assert tag == {'win32': 'py3-none-win_amd64', 'linux': 'py3-none-manylinux_2_28_x86_64',
                   'darwin': 'py3-none-macosx_11_0_arm64'}[sys.platform]
    expected = {f'daecore/_relay/{exe}': b'program', 'daecore/_relay/THIRD-PARTY.txt': b'notices'}
    expected[f'daecore/_relay/{relay_artifact.checker_name()}'] = b'checker'
    relay_wheel.build(ROOT, expected, tmp_path / 'out')
    built, = (tmp_path / 'out').glob('*.whl')
    version = built.name.split('-')[1]
    relay_wheel.verify_metadata(built, version)
    info = f'daecore-{version}.dist-info'
    with zipfile.ZipFile(built) as original:
        metadata = original.read(info + '/WHEEL')
        assert all(original.read(path) == data for path, data in expected.items())
        assert original.read('daecore/relay.py') == relay_source.source_files(ROOT)['mcp_relay.py']
        for change, replacement in (
            ('WHEEL', metadata.replace(b'false', b'true')),
            ('WHEEL', metadata.replace(tag.encode(), b'py3-none-any')),
            ('WHEEL', metadata + b'Tag: py3-none-any\n'),
            ('RECORD', b''),
        ):
            candidate = tmp_path / built.name
            with zipfile.ZipFile(candidate, 'w') as changed:
                for member in original.infolist():
                    value = replacement if member.filename == f'{info}/{change}' else original.read(member)
                    changed.writestr(copy.copy(member), value)
            with pytest.raises(ValueError, match=change):
                relay_wheel.verify_metadata(candidate, version)
    built.rename(wheel)
    with pytest.raises(ValueError, match='filename'):
        relay_wheel.verify_metadata(wheel, version)
