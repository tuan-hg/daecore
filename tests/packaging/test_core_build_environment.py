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
    path = Path(__file__).resolve().parents[2] / 'native/build_backend.py'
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
        assert name == 'cargo'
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


@pytest.fixture
def staged_build(backend, monkeypatch, tmp_path):
    """Run the wheel entry point with compilers, downloads and probes replaced."""
    source = tmp_path / 'source'
    for name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'pyproject.toml',
                 'build_backend.py', 'LICENSE', 'NOTICE', 'README.md',
                 'python/daecore_core/__init__.py', 'src/lib.rs'):
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(name, encoding='utf-8')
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


def test_new_inputs_keep_separate_cargo_targets_and_repeated_inputs_refresh_recency(backend, staged_build):
    roots = [staged_build(str(i)) for i in range(3)]
    assert len(set(roots)) == 3
    # Make the first identity observably oldest before reusing it.
    os.utime(roots[0] / backend._COMPLETED, ns=(1_000_000_000, 1_000_000_000))
    assert staged_build('0') == roots[0]
    fourth = staged_build('3')
    assert roots[0].is_dir() and fourth.is_dir()
    assert sum(root.is_dir() for root in roots) == 2


@pytest.mark.parametrize('phase', ['prepare', 'wheel'])
def test_build_failure_leaves_no_prunable_marker_even_after_a_retry(
    backend, staged_build, monkeypatch, tmp_path, phase,
):
    current = staged_build()
    driver, wheel = backend._driver, backend.maturin.build_wheel
    failure = RuntimeError('simulated build failure')

    def fail(*_args):
        raise failure

    if phase == 'prepare':
        monkeypatch.setattr(backend, '_driver', fail)
    else:
        monkeypatch.setattr(backend.maturin, 'build_wheel', fail)
    with pytest.raises(RuntimeError) as caught:
        backend.build_wheel(str(tmp_path / 'wheels'))
    assert caught.value is failure
    assert not (current / backend._COMPLETED).exists()
    assert Path(os.environ['CARGO_TARGET_DIR']) == tmp_path / 'build'
    monkeypatch.setattr(backend, '_driver', driver)
    monkeypatch.setattr(backend.maturin, 'build_wheel', wheel)
    assert staged_build() == current
    assert not (current / backend._COMPLETED).exists(), 'a retry cannot prove an older compiler stopped'
    for i in range(4):
        staged_build(str(i))
    assert current.is_dir()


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
    source = Path(__file__).resolve().parents[2] / 'native/build_backend.py'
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
