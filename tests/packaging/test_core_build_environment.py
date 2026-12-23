"""The storage phase uses the same cached Rust environment as wheel packaging."""
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def backend(monkeypatch, tmp_path):
    # Packaging dependencies belong to pip's isolated build environment, not
    # Daecore's runtime. Only the native backend's orchestration is under test.
    monkeypatch.setitem(sys.modules, 'maturin', SimpleNamespace(
        get_requires_for_build_wheel=lambda *_a, **_kw: [],
        prepare_metadata_for_build_wheel=lambda *_a, **_kw: None,
    ))
    path = Path(__file__).resolve().parents[2] / 'core/build_backend.py'
    spec = importlib.util.spec_from_file_location('core_build_backend', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv('CARGO_TARGET_DIR', str(tmp_path / 'build'))
    monkeypatch.delenv('MATURIN_NO_INSTALL_RUST', raising=False)
    return module


class PreparedRust(Exception):
    """Stop before downloads and C compilation once their prerequisites hold."""


@pytest.mark.parametrize('installed', [False, True])
def test_rust_is_ready_before_any_storage_download_or_compilation(backend, monkeypatch, tmp_path, installed):
    calls = []
    cached_bin = str(tmp_path / 'cached-rust')
    original_path = os.environ.get('PATH', '')

    def bootstrap():
        calls.append('bootstrap')
        return {'PATH': cached_bin + os.pathsep + original_path, 'CARGO_HOME': str(tmp_path / 'cargo')}

    def which(name):
        assert Path(name).is_absolute() and Path(name).name == 'cargo'
        return str(tmp_path / 'cargo.exe') if installed or os.environ['PATH'].startswith(cached_bin) else None

    def run(command, **_kwargs):
        assert command == [str(tmp_path / 'cargo.exe'), '--version']
        calls.append('version')
        return 'cargo 1.98.1'

    def download(*_args):
        assert calls == (['version'] if installed else ['bootstrap', 'version'])
        raise PreparedRust

    monkeypatch.setitem(sys.modules, 'puccinialin', SimpleNamespace(setup_rust=bootstrap))
    monkeypatch.setenv('PATH', original_path)  # Restore the build-process environment after this test.
    monkeypatch.delenv('CARGO_HOME', raising=False)
    monkeypatch.setattr(backend.shutil, 'which', which)
    monkeypatch.setattr(backend, '_run', run)
    monkeypatch.setattr(backend, '_source', download)
    with pytest.raises(PreparedRust):
        backend.build_wheel('.')


def test_disabled_rust_bootstrap_refuses_before_expensive_work(backend, monkeypatch):
    monkeypatch.setenv('MATURIN_NO_INSTALL_RUST', '1')
    monkeypatch.setattr(backend.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(backend, '_source', lambda *_args: pytest.fail('download started without Rust'))
    with pytest.raises(RuntimeError, match='Rust.*MATURIN_NO_INSTALL_RUST'):
        backend.build_wheel('.')


def test_unusable_pinned_toolchain_fails_before_storage_work(backend, monkeypatch):
    failure = subprocess.CalledProcessError(1, ['cargo', '--version'])
    monkeypatch.setattr(backend.shutil, 'which', lambda _name: 'cargo')

    def unavailable(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(backend, '_run', unavailable)
    monkeypatch.setattr(backend, '_source', lambda *_args: pytest.fail('download started with an unusable toolchain'))
    with pytest.raises(subprocess.CalledProcessError) as caught:
        backend.build_wheel('.')
    assert caught.value is failure


@pytest.mark.skipif(sys.platform != 'win32', reason='only the Windows build runs nmake')
def test_the_storage_makefile_may_start_the_helper_it_has_just_built(backend, monkeypatch, tmp_path):
    tools, root = tmp_path / 'tools', tmp_path / 'root'
    tools.mkdir()
    root.mkdir()
    (tools / 'nmake.cmd').write_text('@echo @echo generated^>sqlite3.c>helper.cmd\n@helper.cmd\n', encoding='ascii')
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('NoDefaultCurrentDirectoryInExePath', '1')
    built = backend._amalgamation(root, tmp_path / 'source')
    assert (built / 'sqlite3.c').read_text(encoding='ascii').strip() == 'generated'


def _resolve_crypto(backend, monkeypatch, root, package_folder):
    """Drive ``_crypto`` with Conan stubbed out, returning its command log."""
    commands = []

    def run(command, *, cwd=None, capture=False):
        commands.append(command)
        if 'install' in command:
            return json.dumps({'graph': {'nodes': {
                '1': {'name': 'openssl', 'package_folder': str(package_folder)}}}})
        return ''

    monkeypatch.setattr(backend, '_run', run)
    root.mkdir(parents=True, exist_ok=True)  # _prepare creates the build root first
    return commands, backend._crypto(root)


def test_owned_openssl_cache_outlives_one_source_identity(backend, monkeypatch, tmp_path):
    # A cache inside the staging identity starts empty after any source change,
    # which recompiles OpenSSL for a dependency that did not change.
    monkeypatch.setenv('CONAN_HOME', 'replaced by the backend')  # restored on teardown
    monkeypatch.delenv('CONAN_HOME')
    identity = tmp_path / 'storage-build' / 'cpython-312-AMD64-0123456789abcdef'
    package = tmp_path / 'openssl'
    commands, resolved = _resolve_crypto(backend, monkeypatch, identity, package)
    home = Path(os.environ['CONAN_HOME'])
    assert home == identity.parent / f'conan-{platform.machine()}'
    assert identity not in home.parents
    assert resolved == package
    # The backend owns this cache, so its profile must track the current host.
    assert commands[0][-3:] == ['profile', 'detect', '--force']
    # A second build in this process finds the variable it set itself and
    # still owns the cache.
    commands, _ = _resolve_crypto(backend, monkeypatch, identity, package)
    assert commands[0][-3:] == ['profile', 'detect', '--force']


def test_supplied_openssl_cache_keeps_its_own_profile(backend, monkeypatch, tmp_path):
    supplied = tmp_path / 'operator-conan'
    monkeypatch.setenv('CONAN_HOME', str(supplied))
    identity = tmp_path / 'storage-build' / 'cpython-312-AMD64-0123456789abcdef'
    commands, _ = _resolve_crypto(backend, monkeypatch, identity, tmp_path / 'openssl')
    assert Path(os.environ['CONAN_HOME']) == supplied
    assert commands[0][-3:] == ['profile', 'detect', '--exist-ok']


@pytest.mark.parametrize('platform_name', ['win32', 'linux'])
def test_openssl_parallel_build_is_bounded_and_windows_only(backend, monkeypatch, tmp_path, platform_name):
    monkeypatch.setattr(backend.sys, 'platform', platform_name)
    monkeypatch.setattr(backend.os, 'cpu_count', lambda: 32)
    monkeypatch.setenv('CONAN_HOME', str(tmp_path / 'conan'))
    commands, _ = _resolve_crypto(backend, monkeypatch, tmp_path / 'stage', tmp_path / 'openssl')
    command = commands[1]
    windows = platform_name == 'win32'
    assert ('--conf=user.openssl:windows_use_jom=True' in command) == windows
    assert ('--conf=tools.build:jobs=4' in command) == windows
    assert '--options=openssl/*:shared=False' in command
    assert '--options=openssl/*:no_zlib=True' in command
    # Conan applies tool replacements from the host profile; the recipe itself
    # accepts any JOM version.
    pins = [argument.split('=', 1)[1] for argument in command if argument.startswith('--profile:host=')]
    assert bool(pins) == windows
    if windows:
        assert pins[0] == 'default'
        assert Path(pins[1]).read_text(encoding='utf-8') == '[replace_tool_requires]\njom/*: jom/1.1.4\n'


def test_update_key_covers_every_file_the_backend_stages(backend, monkeypatch, tmp_path):
    """Reusing a compiled core is sound only while no staged file escapes the update's key."""
    from daecore import package_build

    source = tmp_path / 'core'
    for name in ('README.md', 'CHANGELOG.md', 'src/lib.rs', 'src/nested/mod.rs', 'src/.DS_Store',
                 'src/__pycache__/stale.cpython-314.pyc'):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(name, encoding='utf-8')
    (source / 'pyproject.toml').write_text(
        '[tool.daecore-core]\nbuild-inputs = ["pyproject.toml", "README.md", "src/"]\n', encoding='utf-8')
    monkeypatch.setattr(backend, 'ROOT', source)
    keyed = sorted(path.relative_to(source).as_posix() for path in package_build.core_build_files(source))
    assert sorted(backend._declared_inputs()) == keyed
    assert 'src/.DS_Store' in keyed and 'CHANGELOG.md' not in keyed, 'staged noise counts; undeclared files do not'


_DECLARATION = '''[tool.daecore-core]
build-inputs = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "pyproject.toml", "build_backend.py",
                "LICENSE", "NOTICE", "PYPI.md", "python/daecore_core/__init__.py", "src/"]
'''


@pytest.fixture
def staged_build(backend, monkeypatch, tmp_path):
    """Run the wheel entry point with compilers, downloads and probes replaced."""
    source = tmp_path / 'source'
    for name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml',
                 'build_backend.py', 'LICENSE', 'NOTICE', 'PYPI.md',
                 'python/daecore_core/__init__.py', 'src/lib.rs'):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(name, encoding='utf-8')
    (source / 'pyproject.toml').write_text(_DECLARATION, encoding='utf-8')
    monkeypatch.setattr(backend, 'ROOT', source)
    monkeypatch.setattr(backend, '_rust_environment', lambda: None)
    monkeypatch.setattr(backend, '_compiler_environment', lambda: None)
    monkeypatch.setattr(backend, '_source', lambda root, label, _declaration: root / label)
    monkeypatch.setattr(backend, '_crypto', lambda root: root / 'crypto')
    monkeypatch.setattr(backend, '_amalgamation', lambda root, _cipher: root / 'amalgamation')
    monkeypatch.setattr(backend, '_licenses', lambda *_args: None)
    monkeypatch.setattr(backend.subprocess, 'run', lambda *_args, **_kwargs: None)
    stages = []

    def driver(root, _wrapper, _amalgamation, _crypto, package):
        path = package / 'driver.bin'
        path.write_bytes(b'driver fixture')
        return path

    def wheel(*_args):
        stage = Path.cwd()
        assert Path(os.environ['CARGO_TARGET_DIR']) == stage.parent / 'rust-target'
        stages.append(stage.parent)
        return 'core.whl'

    monkeypatch.setattr(backend, '_driver', driver)
    monkeypatch.setattr(backend.maturin, 'build_wheel', wheel, raising=False)

    def build(revision='first'):
        (source / 'src/lib.rs').write_text(revision, encoding='utf-8')
        previous = os.environ['CARGO_TARGET_DIR']
        previous_cwd = Path.cwd()
        assert backend.build_wheel(str(tmp_path / 'wheels')) == 'core.whl'
        assert os.environ['CARGO_TARGET_DIR'] == previous
        assert Path.cwd() == previous_cwd
        return stages[-1]

    return build


_CURRENT_TAG = f'{sys.implementation.cache_tag}-{platform.machine()}'


def _completed_build(backend, cache, number, *, completed=None, tag=_CURRENT_TAG):
    # The running interpreter's builds share one retention group with the build under test.
    root = cache / f'{tag}-{number:016x}'
    root.mkdir(parents=True)
    (root / 'retained.txt').write_text('build fixture', encoding='utf-8')
    marker = root / backend._COMPLETED
    marker.touch()
    stamp = (number if completed is None else completed) * 1_000_000_000
    os.utime(marker, ns=(stamp, stamp))
    return root


def test_wheel_prunes_by_completion_and_preserves_other_cache_entries(backend, staged_build, tmp_path):
    cache = tmp_path / 'build/storage-build'
    old = [_completed_build(backend, cache, i) for i in range(1, 6)]
    # Directory activity is not completion recency.
    os.utime(old[0], ns=(9_000_000_000, 9_000_000_000))
    unrelated = []
    for name in ('conan-AMD64', 'other-cache', 'cpython-312-AMD64-ffffffffffffffff'):
        root = cache / name
        root.mkdir()
        (root / 'keep').write_bytes(b'unchanged')
        unrelated.append(root)
    # Even a marker in an unrelated directory cannot make it an identity.
    (unrelated[0] / backend._COMPLETED).touch()
    current = staged_build()
    assert [root.exists() for root in old] == [False, False, False, True, True]
    assert (current / backend._COMPLETED).is_file()
    assert all((root / 'keep').read_bytes() == b'unchanged' for root in unrelated)


def test_each_interpreter_keeps_its_own_newest_builds(backend, staged_build, tmp_path):
    cache = tmp_path / 'build/storage-build'
    other = [_completed_build(backend, cache, i, tag='cpython-399-other') for i in range(1, 4)]
    same = [_completed_build(backend, cache, i) for i in range(4, 7)]
    staged_build()
    # Three builds per interpreter survive: the other interpreter's are not evicted by this one's.
    assert all(root.exists() for root in other)
    assert [root.exists() for root in same] == [False, True, True]


def test_retention_orders_equal_completion_times_by_identity(backend, staged_build, tmp_path):
    cache = tmp_path / 'build/storage-build'
    old = [_completed_build(backend, cache, i, completed=1) for i in range(1, 5)]
    staged_build()
    assert [root.exists() for root in old] == [False, False, True, True]


def test_every_build_has_fresh_executable_inputs_and_a_separate_cargo_target(backend, staged_build):
    roots = [staged_build(str(i)) for i in range(3)]
    assert len(set(roots)) == 3
    # Even the same declared source must not reuse attacker-editable build output.
    os.utime(roots[0] / backend._COMPLETED, ns=(1_000_000_000, 1_000_000_000))
    poison = roots[0] / 'package' / 'injected.py'
    poison.write_bytes(b'foreign executable cache contents')
    repeated = staged_build('0')
    assert repeated != roots[0]
    assert repeated.name.rsplit('-', 1)[0] == roots[0].name.rsplit('-', 1)[0]
    assert not (repeated / 'package' / 'injected.py').exists()
    fourth = staged_build('3')
    assert repeated.is_dir() and fourth.is_dir()
    assert sum(root.is_dir() for root in roots) == 1


@pytest.mark.parametrize('phase', ['prepare', 'wheel'])
def test_build_failure_leaves_no_prunable_marker_even_after_a_retry(
    backend, staged_build, monkeypatch, tmp_path, phase,
):
    current = staged_build()
    driver, wheel = backend._driver, backend.maturin.build_wheel
    failure = RuntimeError('simulated build failure')
    failures = []

    def fail(*args):
        failures.append(args[0] if phase == 'prepare' else Path.cwd().parent)
        raise failure

    if phase == 'prepare':
        monkeypatch.setattr(backend, '_driver', fail)
    else:
        monkeypatch.setattr(backend.maturin, 'build_wheel', fail)
    with pytest.raises(RuntimeError) as caught:
        backend.build_wheel(str(tmp_path / 'wheels'))
    assert caught.value is failure
    failed = failures[0]
    assert failed != current
    assert not (failed / backend._COMPLETED).exists()
    assert (current / backend._COMPLETED).exists()
    assert Path(os.environ['CARGO_TARGET_DIR']) == tmp_path / 'build'
    monkeypatch.setattr(backend, '_driver', driver)
    monkeypatch.setattr(backend.maturin, 'build_wheel', wheel)
    assert staged_build() != failed
    assert not (failed / backend._COMPLETED).exists(), 'a retry cannot prove an older compiler stopped'
    for i in range(4):
        staged_build(str(i))
    assert failed.is_dir()


def test_cached_extracted_source_is_never_accepted_as_archive_identity(backend, tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        info = tarfile.TarInfo('source/configure')
        info.size = 4
        archive.addfile(info, io.BytesIO(b'good'))
    payload = stream.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    (tmp_path / f'cipher-{digest[:16]}.tar.gz').write_bytes(payload)
    extracted = tmp_path / f'cipher-{digest[:16]}' / 'source'
    extracted.mkdir(parents=True)
    (extracted / 'configure').write_bytes(b'unverified executable')
    monkeypatch.setattr(backend.urllib.request, 'urlopen', lambda *_a, **_k: pytest.fail('unexpected download'))
    with pytest.raises(FileExistsError):
        backend._source(tmp_path, 'cipher', ('https://example.invalid/source', digest))
    assert (extracted / 'configure').read_bytes() == b'unverified executable'


def test_generated_amalgamation_cannot_skip_generation(backend, tmp_path, monkeypatch):
    output = tmp_path / 'amalgamation'
    output.mkdir()
    (output / 'sqlite3.c').write_bytes(b'foreign generated code')
    monkeypatch.setattr(backend, '_run', lambda *_a, **_k: pytest.fail('stale generation reached a compiler'))
    with pytest.raises(FileExistsError):
        backend._amalgamation(tmp_path, tmp_path / 'source')


def test_new_build_is_private_before_driver_input_is_written(backend, staged_build, monkeypatch):
    from daecore.private_files import control_directory

    original = backend._driver

    def inspected(root, *args):
        with control_directory(root, private=True):
            return original(root, *args)

    monkeypatch.setattr(backend, '_driver', inspected)
    assert (staged_build() / backend._COMPLETED).exists()


@pytest.mark.parametrize('valid', [True, False])
def test_downloaded_source_is_verified_before_extraction(backend, tmp_path, monkeypatch, valid):
    import hashlib
    import io
    import tarfile

    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        info = tarfile.TarInfo('source/configure')
        info.size = 4
        archive.addfile(info, io.BytesIO(b'good'))
    payload = stream.getvalue()
    digest = hashlib.sha256(payload).hexdigest() if valid else '0' * 64
    monkeypatch.setattr(backend.urllib.request, 'urlopen', lambda *_a, **_k: io.BytesIO(payload))
    if valid:
        result = backend._source(tmp_path, 'cipher', ('https://example.invalid/source', digest))
        assert (result / 'configure').read_bytes() == b'good'
    else:
        with pytest.raises(RuntimeError, match='checksum'):
            backend._source(tmp_path, 'cipher', ('https://example.invalid/source', digest))
        assert not (tmp_path / f'cipher-{digest[:16]}').exists()


def test_pruning_rechecks_completion_after_acquiring_the_identity(backend, staged_build, monkeypatch, tmp_path):
    from contextlib import contextmanager

    cache = tmp_path / 'build/storage-build'
    old = [_completed_build(backend, cache, i) for i in range(1, 5)]
    acquire = backend._build_lock

    @contextmanager
    def completed_between_census_and_lock(root):
        with acquire(root) as acquired:
            if root == old[0]:
                (root / backend._COMPLETED).touch()
            yield acquired

    monkeypatch.setattr(backend, '_build_lock', completed_between_census_and_lock)
    staged_build()
    assert old[0].is_dir(), 'a new completion invalidates the pruning snapshot'
    assert not old[1].exists()


def test_pruning_skips_a_held_identity_even_with_an_old_completion_marker(backend, staged_build, tmp_path):
    cache = tmp_path / 'build/storage-build'
    old = [_completed_build(backend, cache, i) for i in range(1, 5)]
    with backend._build_lock(old[0]) as held:
        assert held
        staged_build()
        assert (old[0] / 'retained.txt').read_text() == 'build fixture'
        assert not old[1].exists()
    staged_build('next')
    assert not old[0].exists()


def test_pruning_errors_are_reported_without_losing_the_finished_wheel(
    backend, staged_build, monkeypatch, tmp_path, capsys,
):
    cache = tmp_path / 'build/storage-build'
    old = [_completed_build(backend, cache, i) for i in range(1, 5)]
    remove = backend.shutil.rmtree

    def stops_partway(root):
        if Path(root).name.startswith(f'{backend._TOMBSTONE}{old[0].name}-'):
            (Path(root) / backend._COMPLETED).unlink()
            raise PermissionError('fixture file held open')
        remove(root)

    monkeypatch.setattr(backend.shutil, 'rmtree', stops_partway)
    staged_build()
    tombstones = [root for root in cache.iterdir() if root.name.startswith(backend._TOMBSTONE)]
    # The identity left its path before removal began, so no later build of it can reuse a partial tree.
    assert not old[0].exists() and not old[1].exists() and len(tombstones) == 1
    assert 'Could not remove pruned native build' in capsys.readouterr().err

    monkeypatch.setattr(backend.shutil, 'rmtree', remove)
    staged_build('second')
    assert not any(root.name.startswith(backend._TOMBSTONE) for root in cache.iterdir())


@pytest.mark.parametrize('placement', ['root', 'nested'])
def test_pruning_does_not_follow_directory_links(backend, staged_build, tmp_path, placement):
    cache = tmp_path / 'build/storage-build'
    outside = _completed_build(backend, tmp_path / 'outside', 1)
    cache.mkdir(parents=True)
    linked = cache / f'{_CURRENT_TAG}-0000000000000001'
    if placement == 'nested':
        linked = _completed_build(backend, cache, 1) / 'external'
    if sys.platform == 'win32':
        # A junction needs no symlink privilege on developer or CI Windows.
        import _winapi

        _winapi.CreateJunction(str(outside), str(linked))
    else:
        linked.symlink_to(outside, target_is_directory=True)
    for i in range(2, 6):
        _completed_build(backend, cache, i)
    staged_build()
    assert (outside / 'retained.txt').read_text() == 'build fixture'
    if placement == 'root':
        assert linked.is_dir()
    else:
        assert not linked.parent.exists()


def test_identity_lock_spans_preparation_and_wheel_in_another_process(
    backend, staged_build, monkeypatch,
):
    # The child only tries the OS lock; it never invokes a compiler or imports
    # Daecore. The build fixture stubs run(), so this probe uses Popen directly.
    source = Path(__file__).resolve().parents[2] / 'core/build_backend.py'
    probe = """
import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
sys.modules['maturin'] = SimpleNamespace(get_requires_for_build_wheel=None, prepare_metadata_for_build_wheel=None)
spec = importlib.util.spec_from_file_location('backend', sys.argv[1])
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)
with backend._build_lock(Path(sys.argv[2])) as acquired:
    print(acquired)
"""
    phases = []

    def check(root, phase):
        with subprocess.Popen(
            [sys.executable, '-B', '-c', probe, str(source), str(root)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            **({'creationflags': subprocess.CREATE_NO_WINDOW} if sys.platform == 'win32' else {}),
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        assert process.returncode == 0, stderr
        assert stdout.strip() == 'False'
        phases.append(phase)

    driver, wheel = backend._driver, backend.maturin.build_wheel

    def checked_driver(root, *args):
        check(root, 'prepare')
        return driver(root, *args)

    def checked_wheel(*args):
        check(Path.cwd().parent, 'wheel')
        return wheel(*args)

    monkeypatch.setattr(backend, '_driver', checked_driver)
    monkeypatch.setattr(backend.maturin, 'build_wheel', checked_wheel)
    root = staged_build()
    assert phases == ['prepare', 'wheel']
    with backend._build_lock(root) as acquired:
        assert acquired, 'normal completion releases the OS lock'


def test_completion_marker_failure_preserves_the_finished_wheel(
    backend, staged_build, monkeypatch, capsys,
):
    touch = Path.touch

    def unavailable(path, *args, **kwargs):
        if path.name == backend._COMPLETED:
            raise PermissionError('fixture completion marker unavailable')
        return touch(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'touch', unavailable)
    root = staged_build()
    assert root.is_dir() and not (root / backend._COMPLETED).exists()
    assert 'Could not record native build completion' in capsys.readouterr().err


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows directory ACL substitution')
def test_fresh_build_rechecks_the_opened_directory_permissions(backend, tmp_path, monkeypatch):
    import ntsecuritycon
    import win32file
    import win32security

    root, original = tmp_path / 'fresh-build', tmp_path / 'original-build'
    create = win32file.CreateDirectory
    replaced = []

    def substitute(path, attributes):
        create(path, attributes)
        if Path(path) == root:
            root.rename(original)
            root.mkdir()
            descriptor = win32security.GetFileSecurity(str(root), win32security.DACL_SECURITY_INFORMATION)
            acl = descriptor.GetSecurityDescriptorDacl()
            acl.AddAccessAllowedAce(win32security.ACL_REVISION, ntsecuritycon.FILE_ALL_ACCESS,
                                    win32security.ConvertStringSidToSid('S-1-1-0'))
            descriptor.SetSecurityDescriptorDacl(True, acl, False)
            win32security.SetFileSecurity(str(root), win32security.DACL_SECURITY_INFORMATION, descriptor)
            replaced.append(True)

    monkeypatch.setattr(win32file, 'CreateDirectory', substitute)
    with pytest.raises(RuntimeError, match='private'):
        with backend._private_build_directory(root):
            pytest.fail('replacement directory reached compiler input preparation')
    assert replaced and original.is_dir()
    assert list(root.iterdir()) == []
