"""The two source builds use the same pinned Rust discovery, only when compiling."""
import os
import sys

import pytest

from daecore import source_build

TARGET = {'win32': 'x86_64-pc-windows-msvc', 'linux': 'x86_64-unknown-linux-gnu',
          'darwin': 'aarch64-apple-darwin'}[sys.platform]


def _tools(folder, *tools):
    folder.mkdir(parents=True, exist_ok=True)
    for name in tools:
        path = folder / (name + '.exe' if os.name == 'nt' else name)
        path.write_bytes(b'for discovery only')
        path.chmod(0o700)
    return folder


def _first_build(tree, monkeypatch):
    """Observe the first actual environment handed to uv, before it installs anything."""
    class Started(Exception):
        pass

    def run(command, **options):
        assert command[:3] == ['uv', 'build', '--wheel']
        assert command[-1] == str(tree / 'core' if (tree / 'core').is_dir() else tree)
        raise Started(options['env'])

    monkeypatch.setattr(source_build.subprocess, 'run', run)
    try:
        source_build.build_wheels(tree, tree, uv='uv', python=sys.executable, say=lambda _: None)
    except Started as started:
        return started.args[0]
    pytest.fail('no build started')


@pytest.mark.parametrize('name', ['daecore', 'daecore-core'])
def test_each_source_build_selects_its_own_pin_only_for_the_child(tmp_path, name, monkeypatch):
    project = tmp_path / name
    crate = project / ('relay' if name == 'daecore' else 'core')
    crate.mkdir(parents=True)
    if name == 'daecore-core':
        (crate / 'pyproject.toml').write_text('[tool.daecore-core]\nbuild-inputs=["rust-toolchain.toml"]\n')
    (crate / 'rust-toolchain.toml').write_text('[toolchain]\nchannel = "1.98.1"\n')
    root = tmp_path / 'Rust home'
    binaries = _tools(root / 'toolchains' / f'1.98.1-{TARGET}' / 'bin', 'rustc', 'cargo')
    monkeypatch.setenv('RUSTUP_HOME', str(root))
    monkeypatch.setenv('PATH', str(tmp_path / 'unrelated'))
    monkeypatch.setenv('MATURIN_NO_INSTALL_RUST', '1')
    original = os.environ['PATH']
    assert _first_build(project, monkeypatch)['PATH'] == str(binaries) + os.pathsep + original
    assert os.environ['PATH'] == original


def test_relay_refuses_partial_wrong_and_relative_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'rust'
    _tools(root / 'toolchains' / f'1.98.0-{TARGET}' / 'bin', 'cargo', 'rustc')
    _tools(root / 'toolchains' / f'1.98.1-{TARGET}' / 'bin', 'cargo')
    _tools(tmp_path / 'relative', 'cargo', 'rustc')
    _tools(tmp_path, 'cargo', 'rustc')
    crate = tmp_path / 'relay'
    crate.mkdir()
    (crate / 'rust-toolchain.toml').write_text('[toolchain]\nchannel = "1.98.1"\n')
    monkeypatch.setenv('PATH', 'relative')
    monkeypatch.setenv('RUSTUP_HOME', str(root))
    monkeypatch.setenv('CARGO_HOME', str(tmp_path / 'empty'))
    with pytest.raises(RuntimeError, match=r'Rust 1\.98\.1.*rustc.*cargo'):
        _first_build(tmp_path, monkeypatch)
    assert os.environ['PATH'] == 'relative'


def test_relay_can_find_cores_build_cache_without_changing_cargo_home(tmp_path, monkeypatch):
    for key in ('HOME', 'USERPROFILE'):
        monkeypatch.setenv(key, str(tmp_path))
    crate = tmp_path / 'relay'
    crate.mkdir()
    (crate / 'rust-toolchain.toml').write_text('[toolchain]\nchannel = "1.98.1"\n')
    cache = {'win32': 'puccinialin/puccinialin/Cache', 'linux': 'puccinialin',
             'darwin': 'Library/Caches/puccinialin'}[sys.platform]
    pair = _tools(tmp_path / cache / 'rustup/toolchains' / f'1.98.1-{TARGET}/bin', 'rustc', 'cargo')
    monkeypatch.delenv('RUSTUP_HOME', raising=False)
    monkeypatch.setenv('PATH', '')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    monkeypatch.setenv('CARGO_HOME', str(tmp_path / 'registry'))
    env = _first_build(tmp_path, monkeypatch)
    assert env['PATH'] == str(pair)
    assert env['CARGO_HOME'] == str(tmp_path / 'registry')
