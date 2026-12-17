"""Managed runtimes leave out package files no served model loads, and can take them back.

The real installer runs offline on small stand-in packages that carry the listed file names.
"""
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import package_install
from daecore._exclusive_lock import acquire_lease
from daecore.runtime_contracts import unused_package_files
from daecore.subprocesses import no_window_kwargs

KEPT = 'kept.bin'
RECORD = 'daecore-left-out.json'


def _locked_versions():
    lists = package_install.RELEASE_LISTS
    entries = [line for lock in (lists / 'runtime.lock', *lists.glob('overlay-*.lock'))
               for line in lock.read_text(encoding='utf-8').splitlines()]
    return dict(match.groups() for line in entries if (match := re.match(r'([\w.-]+)==([^\s;\\]+)', line)))


def _wheel(directory, name, version, files):
    stem = f'{name.replace("-", "_")}-{version}'
    info = f'{stem}.dist-info'
    files = {**files, f'{info}/METADATA': f'Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n',
             f'{info}/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
    files[f'{info}/RECORD'] = ''.join(f'{path},,\n' for path in [*files, f'{info}/RECORD'])
    wheel = directory / f'{stem}-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        for path, value in files.items():
            archive.writestr(path, value)
    return wheel


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release whose locked packages are stand-ins with every listed file and one that stays."""
    from daecore.daemon.runtime import enroll_runtime

    if package_install.uv_executable(sys.executable) is None:
        pytest.skip('prepared runtime has no uv')
    home, wheels, lists = tmp_path / 'home', tmp_path / 'wheels', tmp_path / 'lists'
    wheels.mkdir()
    lists.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_FIND_LINKS', str(wheels))
    monkeypatch.delenv('UV_CACHE_DIR', raising=False)
    versions, entries = _locked_versions(), {'runtime.lock': [], 'overlay-cuda.lock': []}
    for package, names in unused_package_files().items():
        files = {(f'{name}module.py' if name.endswith('/') else name): f'x = {name!r}\n' for name in names}
        wheel = _wheel(wheels, package, versions[package], {**files, f'{package}-data/{KEPT}': package})
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        entries['overlay-cuda.lock' if package.startswith('nvidia-') else 'runtime.lock'].append(
            f'{package}=={versions[package]} \\\n    --hash=sha256:{digest}\n')
    for name, locked in entries.items():
        (lists / name).write_text(''.join(locked), encoding='utf-8')
    (lists / 'core.lock').write_text('', encoding='utf-8')
    monkeypatch.setattr(package_install, 'RELEASE_LISTS', lists)
    own = _wheel(wheels, 'daecore', '9.9.9', {'daecore/__init__.py': ''})

    def install(name, environment=None, overlay=True):
        runtime = environment or home / 'runtime' / f'daecore-{name}'
        package_install.create_runtime(runtime, initialize=None if environment else enroll_runtime)
        python = str(package_install.runtime_executable(runtime, 'python'))
        package_install.install_runtime(python, wheels=(own,), lists=lists)
        if overlay and entries['overlay-cuda.lock']:
            package_install.install_overlay(python, 'cuda')
        return runtime

    return SimpleNamespace(home=home, install=install, cache=home / 'runtime' / package_install.PACKAGE_CACHE_NAME)


def _names():
    return [name for names in unused_package_files().values() for name in names]


def _site(runtime):
    [kept] = [path for path in runtime.rglob(f'sympy-data/{KEPT}') if 'lib64' not in path.parts]
    return kept.parent.parent


def _cached(cache):
    """The listed files in the cache's unpacked packages."""
    return sorted(name for name in _names() if any(cache.glob(f'archive-v*/*/{name.rstrip("/")}')))


def _whole(site):
    return all((site / name / 'module.py' if name.endswith('/') else site / name).read_text(encoding='utf-8')
               == f'x = {name!r}\n' for name in _names())


def _collected(home):
    return [(item.status, item.reason.split(' left')[0]) for item in package_install.collect_package_cache(home)
            if 'Daecore builds' not in item.reason]


TRIMMED = ('changed', 'package files Daecore does not load')


def test_a_managed_runtime_leaves_out_the_listed_files_and_can_take_them_back(release):
    runtime = release.install('new')
    site = _site(runtime)
    assert [name for name in _names() if (site / name).exists()] == []
    assert all((site / f'{package}-data' / KEPT).read_text() == package for package in unused_package_files())
    assert not package_install.holds_unused_files(runtime)
    # The installer still sees every package, so a later install or check does not bring the files back.
    python = str(package_install.runtime_executable(runtime, 'python'))
    subprocess.run([package_install.require_uv(python), 'pip', 'check', '--python', python], check=True,
                   capture_output=True, **no_window_kwargs())
    package_install.install_overlay(python, 'cpu')
    assert not package_install.holds_unused_files(runtime)

    assert package_install.restore_unused_files(runtime)
    assert _whole(site) and package_install.holds_unused_files(runtime)
    assert not package_install.restore_unused_files(runtime), 'nothing was missing the second time'


def test_an_install_without_an_accelerator_leaves_its_files_out_too(release):
    runtime = release.install('cpu', overlay=False)
    assert (_site(runtime) / 'mpmath-data' / KEPT).is_file()
    assert not package_install.holds_unused_files(runtime)


def test_an_environment_someone_else_made_keeps_its_packages_whole(release, tmp_path, monkeypatch):
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'operator-cache'))
    environment = release.install('own', environment=tmp_path / 'elsewhere/environment')
    assert _whole(_site(environment))
    assert not package_install.holds_unused_files(environment)
    assert not package_install.restore_unused_files(environment)


def test_cached_copies_go_once_no_runtime_uses_them_and_come_back_when_needed(release, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr(package_install, 'unused_package_files', dict)
        old = release.install('old')
    assert _whole(_site(old))
    release.install('new')
    if sys.platform != 'darwin':  # uv clones files there, so a runtime never shares one with the cache
        assert _collected(release.home) == [], 'the older runtime still uses them'
        assert _cached(release.cache) == sorted(_names())
    assert _whole(_site(old))
    shutil.rmtree(old)
    (release.home / 'runtime-update.json').write_text('{}', encoding='utf-8')
    assert _collected(release.home) == [], 'nothing is judged while an update is pending'
    (release.home / 'runtime-update.json').unlink()
    if sys.platform != 'darwin':
        assert _collected(release.home) == [TRIMMED]
    else:
        _collected(release.home)
    assert _cached(release.cache) == []
    assert len(list(release.cache.rglob(KEPT))) == len(unused_package_files()), 'the rest of each package stays cached'
    assert _collected(release.home) == []

    # The trimmed copies install as before, and a device that needs the files gets the packages whole.
    later = release.install('later')
    assert not package_install.holds_unused_files(later)
    assert package_install.restore_unused_files(later)
    assert _whole(_site(later))


def test_a_release_that_uses_a_file_again_gets_it_despite_the_trimmed_cache(release, monkeypatch):
    release.install('new')
    assert _collected(release.home) == [TRIMMED]
    needed = 'mpmath/'
    monkeypatch.setattr(package_install, 'unused_package_files', lambda: {
        package: tuple(name for name in names if name != needed) for package, names in unused_package_files().items()})
    later = release.install('later')
    assert [name for name in _names() if (_site(later) / name).exists()] == [needed]
    # Only that package was fetched again, and cleanup has nothing more to say about it.
    assert 'mpmath' not in json.loads((release.cache / RECORD).read_text(encoding='utf-8'))
    assert _collected(release.home) == [] and _cached(release.cache) == [needed]


def test_an_unreadable_record_of_trimmed_packages_fetches_everything_again(release):
    release.install('new')
    assert _collected(release.home) == [TRIMMED]
    record = release.cache / RECORD
    record.write_text('{"mpmath": 1}', encoding='utf-8')
    assert _collected(release.home) == []
    release.install('later')
    assert not record.exists() and _cached(release.cache) == sorted(_names())


def test_cleanup_waits_for_an_install_that_is_reading_the_cache(release):
    release.install('new')
    # uv holds this lock while it runs; a separate check showed it waits for ours.
    with acquire_lease(release.cache / '.lock', exclusive=True, create=False, offset=0, others_may_write=True):
        assert [status for status, _reason in _collected(release.home)] == ['deferred']
        assert _cached(release.cache) == sorted(_names())
    assert _collected(release.home) == [TRIMMED]


def test_the_list_is_checked_again_when_a_package_or_model_changes():
    """Run every served model without the listed files before updating these versions.

    Compare its output with a full install on an NVIDIA GPU, on Windows and on Linux, and look for a
    newly loaded library. A file the new versions need leaves the list.
    """
    from daecore import model_ids

    versions = _locked_versions()
    checked = {
        'onnxruntime': '1.24.4', 'onnxruntime-gpu': '1.24.4', 'sympy': '1.14.0', 'mpmath': '1.3.0',
        'nvidia-cublas-cu12': '12.9.2.10', 'nvidia-cuda-nvrtc-cu12': '12.9.86', 'nvidia-cuda-runtime-cu12': '12.9.79',
        'nvidia-cudnn-cu12': '9.28.1.4', 'nvidia-cufft-cu12': '11.4.1.4', 'nvidia-curand-cu12': '10.3.10.19',
        'nvidia-nvjitlink-cu12': '12.9.86',
    }
    assert {package: versions.get(package) for package in checked} == checked
    assert {package for package in versions if package.startswith('nvidia-')} <= set(checked)
    assert (model_ids.EMBEDDER_MODEL_ID, model_ids.RERANKER_MODEL_ID) == (
        'daecore/embeddinggemma-300m-memory-ft-v2', 'daecore/ettin-150m-memory-reranker-ft-v1')


def test_each_listed_file_is_one_the_locked_package_installs():
    """A misspelled name would leave a file in place unnoticed. Covers the packages this environment holds."""
    versions, checked = _locked_versions(), 0
    for package, names in unused_package_files().items():
        try:
            distribution = importlib.metadata.distribution(package)
        except importlib.metadata.PackageNotFoundError:
            continue
        if distribution.version != versions[package]:
            continue
        installed = {path.as_posix() for path in distribution.files or ()}
        for name in names:
            assert name in installed or any(name.endswith('/') and path.startswith(name) for path in installed), name
        checked += 1
    assert checked, 'the base packages are always installed'


def test_a_model_runs_without_the_packages_left_out_of_every_platform(tmp_path):
    """ONNX Runtime requires them by name only: hide both and run a graph through the serving imports."""
    script = (
        'import sys\n'
        'sys.modules.update({name: None for name in ("sympy", "mpmath")})\n'
        'import numpy, onnxruntime, fastembed, tokenizers\n'
        'from onnxruntime.datasets import get_example\n'
        'from daecore.inference import providers\n'
        'from daecore.inference.roles import classifier, embedding, lora_reranker\n'
        'from daecore.inference.sessions import model_worker\n'
        'session = onnxruntime.InferenceSession(get_example("sigmoid.onnx"), providers=["CPUExecutionProvider"])\n'
        'assert session.run(None, {session.get_inputs()[0].name: numpy.zeros((3, 4, 5), numpy.float32)})\n'
    )
    subprocess.run([sys.executable, '-c', script], check=True, cwd=tmp_path, timeout=120, **no_window_kwargs())


def test_every_platform_names_only_its_own_files():
    everywhere = {'sympy', 'mpmath'}
    windows, linux, mac = (unused_package_files(platform=name) for name in ('win32', 'linux', 'darwin'))
    assert set(mac) == everywhere < set(linux) < set(windows)
    # The Linux CUDA provider does not load at all without cuRAND.
    assert set(windows) - set(linux) == {'nvidia-curand-cu12'}
    for names, suffix in ((windows, '.dll'), (linux, '.so')):
        files = [Path(name).name for rows in names.values() for name in rows if not name.endswith('/')]
        assert files and all(suffix in name for name in files)
        # These three do load.
        assert not {'cudnn64_9.dll', 'cudnn_ops64_9.dll', 'cudnn_graph64_9.dll', 'libcudnn.so.9', 'libcudnn_ops.so.9',
                    'libcudnn_graph.so.9'} & set(files)
