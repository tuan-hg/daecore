"""The storage phase uses the same cached Rust environment as wheel packaging."""
import importlib.util
import os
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
        backend._prepare()


def test_disabled_rust_bootstrap_refuses_before_expensive_work(backend, monkeypatch):
    monkeypatch.setenv('MATURIN_NO_INSTALL_RUST', '1')
    monkeypatch.setattr(backend.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(backend, '_source', lambda *_args: pytest.fail('download started without Rust'))
    with pytest.raises(RuntimeError, match='Rust.*MATURIN_NO_INSTALL_RUST'):
        backend._prepare()


def test_unusable_pinned_toolchain_fails_before_storage_work(backend, monkeypatch):
    failure = subprocess.CalledProcessError(1, ['cargo', '--version'])
    monkeypatch.setattr(backend.shutil, 'which', lambda _name: 'cargo')

    def unavailable(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(backend, '_run', unavailable)
    monkeypatch.setattr(backend, '_source', lambda *_args: pytest.fail('download started with an unusable toolchain'))
    with pytest.raises(subprocess.CalledProcessError) as caught:
        backend._prepare()
    assert caught.value is failure
