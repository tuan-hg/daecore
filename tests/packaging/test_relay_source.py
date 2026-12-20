"""Qualification of the exact standalone source carried between Relay jobs."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest
import relay_artifact
import relay_build
import relay_source

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def exported():
    return relay_source.source_archive(ROOT)


def extract(tmp_path, exported):
    archive = tmp_path / 'relay.tar'
    archive.write_bytes(exported)
    return relay_source.unpack(ROOT, archive, hashlib.sha256(exported).hexdigest(), tmp_path / 'stage')


def test_archive_generates_the_same_wire_and_launcher_without_a_checkout(tmp_path, exported):
    crate = extract(tmp_path, exported)
    assert {p.name for p in crate.iterdir()} == {
        'Cargo.toml', 'Cargo.lock', 'build.rs', 'rust-toolchain.toml', 'contract.py',
        'bootstrap.py', 'src', 'filesystem', 'mcp_relay.py', 'LICENSE', 'NOTICE',
    }
    for name, data in relay_build.inputs(ROOT).items():
        if name not in {'relay/Cargo.toml', 'src/daecore/relay.py'}:
            assert (crate / name.removeprefix('relay/')).read_bytes() == data
    script = crate / 'mcp_relay.py'
    assert script.read_bytes() == (ROOT / 'src/daecore/relay.py').read_bytes()
    command = [sys.executable, '-I', '-S', str(crate / 'contract.py'), str(tmp_path / 'wire.rs')]
    subprocess.run(command, cwd=tmp_path, check=True)
    relay_source.compare(ROOT, tmp_path)
    for file in ('wire.rs', 'launcher.bin'):
        path = tmp_path / file
        contents = path.read_bytes()
        path.write_bytes(contents[:-1])
        with pytest.raises(ValueError, match=file):
            relay_source.compare(ROOT, tmp_path)
        path.write_bytes(contents)

    # No fallback to a neighboring checkout when the exported launcher is damaged.
    neighbor = crate.parent / 'src/daecore/relay.py'
    neighbor.parent.mkdir(parents=True)
    neighbor.write_bytes(script.read_bytes())
    script.write_bytes(b'raise Exception("should never execute")')
    refusal = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert refusal.returncode and b'differs from the pinned source' in refusal.stderr
    script.unlink()
    assert subprocess.run(command, cwd=tmp_path, capture_output=True).returncode


def test_partial_extra_and_unbound_archives_never_reach_extraction(tmp_path, exported):
    archive = tmp_path / 'relay.tar'
    dest = tmp_path / 'crate'
    digest = hashlib.sha256(exported).hexdigest()
    for content, expected in ((exported, '0' * 64), (exported[:-1], digest), (exported + b'x', digest),
                              (exported.replace(b'Cargo.lock', b'Cargo.lost'), digest)):
        archive.write_bytes(content)
        with pytest.raises(ValueError, match='Relay'):
            relay_source.unpack(ROOT, archive, expected, dest)
        assert not dest.exists()


def test_native_handoff_binds_the_export_to_the_program_and_notices(tmp_path, exported):
    crate = extract(tmp_path, exported)
    files = relay_artifact.crate_files(crate)
    assert files == relay_source.source_files(ROOT)

    def identify(sources, program, notices):
        return relay_artifact.build_identity(sources, program, notices, checker=b'checker')

    expected = identify(files, b'program', b'notices')
    assert identify(dict(reversed(files.items())), b'program', b'notices') == expected
    assert identify(files, b'program!', b'notices') != expected
    assert identify(files, b'program', b'notices!') != expected
    with pytest.raises(ValueError, match='missing file checker'):
        relay_artifact.build_identity(files, b'program', b'notices')
    assert relay_artifact.build_identity(files, b'program', b'notices', checker=b'changed') != expected
    for name in ('src/main.rs', 'mcp_relay.py', 'Cargo.lock', 'rust-toolchain.toml',
                 'filesystem/src/main.rs', 'filesystem/Cargo.lock'):
        assert identify({**files, name: files[name] + b'\n'}, b'program', b'notices') != expected
    (crate / 'other.rs').write_bytes(b'')
    assert identify(relay_artifact.crate_files(crate), b'program', b'notices') != expected
    (crate / 'alias').hardlink_to(crate / 'Cargo.toml')
    with pytest.raises(ValueError, match='regular'):
        relay_artifact.crate_files(crate)


def test_floor_checks_reject_a_newer_libc_or_unexpected_dependencies():
    dynamic = '(NEEDED) Shared library: [libc.so.6]'
    versions = 'Name: GLIBC_2.2.5\nName: GLIBC_2.28'
    assert relay_artifact.check_linux(dynamic, versions) == ['libc.so.6']
    for changed in ('', 'Name: GLIBC_2.39', 'Name: GLIBC_PRIVATE'):
        with pytest.raises(ValueError, match='glibc'):
            relay_artifact.check_linux(dynamic, changed)
    for changed in ('(RUNPATH) search path: [/tmp]', '(NEEDED) Shared library: [libssl.so]'):
        with pytest.raises(ValueError, match='dependencies'):
            relay_artifact.check_linux(dynamic + '\n' + changed, versions)
    libs = 'relay:\n\t/usr/lib/libSystem.B.dylib (current version 1)'
    assert relay_artifact.check_macos('  minos 11.0', libs)
    for header, imports in [('  minos 12.0', libs), ('  minos 11.0', libs.replace('/usr/lib', '@rpath'))]:
        with pytest.raises(ValueError, match='macOS'):
            relay_artifact.check_macos(header, imports)


def test_binary_scan_covers_rust_and_native_diagnostics(tmp_path):
    for value in (str(tmp_path), tmp_path.as_posix()):
        for encoding in ('utf-8', 'utf-16le'):
            with pytest.raises(ValueError, match='private build path'):
                relay_artifact.check_paths(b'prefix' + value.encode(encoding) + b'/aws-lc/foo.c', [tmp_path])
