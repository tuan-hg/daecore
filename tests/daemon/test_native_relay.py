"""Exercise real private files and platform links through runtime publication."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

import _daecore_entry
from daecore import held_lock, managed_pythons, relay_payload
from daecore.daemon import runtime
from daecore.paths import relay_script_path
from tests._helpers.relay_install import bundled_runtime


@pytest.fixture
def apps(tmp_path, runtime_replacement_authority, monkeypatch):
    for key in ('LOCALAPPDATA', 'XDG_DATA_HOME', 'HOME'):
        monkeypatch.setenv(key, str(tmp_path))
    a, b = [bundled_runtime(tmp_path / name, program=b'program ' + name.encode(), helper=name.encode(),
                            notices=b'notices') for name in ('first', 'second')]
    binary, flag, folder = runtime.native_relay_command()
    assert Path(binary).is_relative_to(tmp_path) and flag == '--managed'
    assert Path(folder).parent == relay_script_path().parent
    assert not Path(folder).exists()
    runtime.publish_relay(a)
    return a, b, Path(binary)


def test_a_private_copy_alone_cannot_enable_managed_setup(apps, monkeypatch, tmp_path):
    _, _, program = apps
    assert program.is_file()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'unconfigured'))
    assert runtime.selected_native_relay() is None


def _private_python(app, tmp_path):
    root = _daecore_entry.managed_python_root()
    assert root.is_relative_to(tmp_path)
    folder = root / 'cpython-3.14.10-test-x86_64-none'
    binary = folder if os.name == 'nt' else folder / 'bin'
    binary.mkdir(parents=True)
    python = binary / ('python.exe' if os.name == 'nt' else 'python3.14')
    python.write_bytes(b'private interpreter')
    if os.name == 'nt':
        python = binary / 'pythonw.exe'
        python.write_bytes(b'windowless interpreter')
    python.chmod(0o700)
    (app / 'pyvenv.cfg').write_text(f'home = {binary}\nversion = 3.14.10\n', encoding='utf-8')
    return folder, python


def test_retire_python_only_after_the_last_relay_releases_it(apps, tmp_path):
    old, current, program = apps
    folder, python = _private_python(old, tmp_path)
    runtime.publish_relay(old)
    slot = program.resolve(strict=True).parent
    # Neither the old app nor a Python process needs to be present. Rust
    # still needs this exact interpreter if the background service stops.
    home = tmp_path / 'empty'
    with (slot / 'install.json').open('rb') as pin, held_lock.hold_file_lock(pin):
        runtime.publish_relay(current)
        runtime.publish_relay(current)
        assert slot.is_dir() and program.resolve().parent != slot
        assert managed_pythons.retire_unused_pythons(home, ()) == []
        assert python.is_file()
    assert managed_pythons.retire_unused_pythons(home, ()) == []
    runtime.publish_relay(current)
    assert not slot.exists()
    assert managed_pythons.retire_unused_pythons(home, ()) == [folder.name]
    assert not folder.exists()


def test_damaged_relay_metadata_postpones_python_cleanup(apps, tmp_path):
    old, current, program = apps
    _, python = _private_python(old, tmp_path)
    runtime.publish_relay(old)
    manifest = program.resolve(strict=True).with_name('install.json')
    runtime.publish_relay(current)
    manifest.write_bytes(b'{}')
    assert managed_pythons.retire_unused_pythons(tmp_path / 'empty', ()) == []
    assert python.is_file()


def test_only_the_enrolled_interpreter_pair_is_eligible(apps, tmp_path):
    app, _, program = apps
    folder, python = _private_python(app, tmp_path)
    binary = python.parent
    alias = binary / relay_payload.PROGRAM
    # Windows normally labels a copy. A signed interpreter uses a hard link.
    alias.hardlink_to(python)
    runtime.publish_relay(app)
    assert runtime.artifact_currency(app).relay.current
    original = program.resolve(strict=True)

    other = tmp_path / 'extra-link'
    other.hardlink_to(python)
    for extra in (True, False):
        if not extra:
            alias.unlink()
            alias.write_bytes(python.read_bytes())
        with pytest.raises(runtime.RuntimeCustodyError, match='multiple links'):
            runtime.publish_relay(app)
        assert not runtime.artifact_currency(app).relay.current
        assert program.resolve(strict=True) == original
    if os.name != 'nt':
        alias.unlink()
        alias.symlink_to(python.name)
        with pytest.raises(runtime.RuntimeCustodyError, match='multiple links'):
            runtime.publish_relay(app)
    alias.unlink()
    other.unlink()
    alias.hardlink_to(python)
    moved = tmp_path / 'unmanaged'
    folder.rename(moved)
    binary = moved / binary.relative_to(folder)
    (app / 'pyvenv.cfg').write_text(f'home = {binary}\nversion = 3.14.10\n', encoding='utf-8')
    with pytest.raises(runtime.RuntimeCustodyError, match='multiple links'):
        runtime.publish_relay(app)


def test_switches_complete_pairs_and_reuses_the_original_on_rollback(apps):
    a, b, program = apps
    first = program.resolve(strict=True)
    command = runtime.native_relay_command()
    for app, name in ((b, 'second'), (a, 'first')):
        runtime.publish_relay(app)
        assert runtime.native_relay_command() == command
        assert program.read_bytes() == b'program ' + name.encode()
        assert program.with_name('mcp_relay.py').read_text() == name
        assert runtime.artifact_currency(app).relay.current
        assert first.is_file()
    assert program.resolve(strict=True) == first


@pytest.mark.parametrize('name', [relay_payload.PROGRAM, relay_payload.NOTICES, 'mcp_relay.py', 'install.json'])
def test_repair_never_patches_a_running_or_damaged_copy_in_place(apps, name):
    a, _, program = apps
    old = program.resolve().with_name(name)
    expected = old.read_bytes()
    old.write_bytes(b'?' * len(expected))
    report = runtime.artifact_currency(a)
    assert report.stale == ('relay',) and old in report.inputs
    runtime.publish_relay(a)
    assert old.read_bytes() != expected
    actual = program.with_name(name).read_bytes()
    if name == 'install.json':
        assert hashlib.sha256(actual).hexdigest() == program.resolve().parent.name
        manifest = json.loads(actual)
        assert len(manifest.pop('instance')) == 32
        assert manifest == json.loads(expected)
    else:
        assert actual == expected
    assert runtime.artifact_currency(a).relay.current


def test_broken_update_and_competing_publisher_leave_the_first_command_intact(apps):
    a, b, program = apps
    lock = held_lock.acquire_held_lock(program.parent.parent / 'publish.lock')
    assert lock
    with lock, pytest.raises(runtime.RuntimeCustodyError, match='in progress'):
        runtime.publish_relay(b)
    (runtime.relay_source(b).parent / '_relay' / relay_payload.PROGRAM).write_bytes(b'damaged')
    with pytest.raises(runtime.RuntimeCustodyError, match='installed relay'):
        runtime.publish_relay(b)
    assert runtime.artifact_currency(a).relay.current
    assert program.read_bytes() == b'program first'


def _link(path, target):
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize('attack', ['foreign', 'indirect', 'regular', 'linked-root', 'linked-slot'])
def test_never_follows_or_replaces_foreign_commands(apps, tmp_path, attack):
    a, b, program = apps
    active, folder = program.parent, program.parent.parent
    original = active.resolve(strict=True)
    if attack == 'linked-slot':
        original.rename(folder / 'saved')
    elif os.name == 'nt':
        active.rmdir()
    else:
        active.unlink()
    foreign = tmp_path / 'unrelated'
    foreign.mkdir()
    untouched = foreign / relay_payload.PROGRAM
    untouched.write_bytes(b'leave this alone')
    if attack == 'linked-slot':
        _link(original, foreign)
    elif attack == 'linked-root':
        folder.rename(folder.with_name('saved'))
        _link(folder, foreign)
    elif attack == 'regular':
        active.mkdir()
    elif attack == 'indirect':
        _link(folder / 'alias', original)
        _link(active, folder / 'alias')
    else:
        _link(active, foreign)
    assert not runtime.artifact_currency(a).relay.current
    with pytest.raises(runtime.RuntimeCustodyError):
        runtime.publish_relay(b)
    assert untouched.read_bytes() == b'leave this alone' and list(foreign.iterdir()) == [untouched]
    if attack != 'linked-root':
        assert active.is_dir() and original.is_dir()


def test_collection_preserves_unknown_directories_links_and_hardlinked_files(apps, tmp_path):
    a, b, program = apps
    first = program.resolve(strict=True)
    root = program.parent.parent
    foreign = tmp_path / 'unrelated'
    foreign.mkdir()
    marker = foreign / 'install.json'
    marker.write_bytes(b'sentinel')
    _link(root / ('a' * 64), foreign)
    (root / ('b' * 64)).mkdir()
    (root / ('b' * 64) / 'other').touch()
    alias = tmp_path / 'alias'
    alias.hardlink_to(first)
    assert not runtime.artifact_currency(a).relay.current
    runtime.publish_relay(b)
    runtime.publish_relay(b)
    assert first.samefile(alias) and marker.read_bytes() == b'sentinel'
    assert (root / ('b' * 64) / 'other').is_file()


def test_rolling_back_to_python_retires_only_the_command(apps, tmp_path):
    a, _, program = apps
    first = program.resolve(strict=True)
    old = tmp_path / 'old'
    script = old / 'Lib/site-packages/daecore/relay.py'
    script.parent.mkdir(parents=True)
    script.write_bytes(b'old')
    runtime.publish_relay(old)
    assert not program.parent.exists()
    assert first.exists() and relay_script_path().read_bytes() == b'old'
    runtime.publish_relay(a)
    assert program.samefile(first)


def test_managed_python_purge_never_descends_into_a_substituted_relay_target(apps, tmp_path):
    _, _, program = apps
    python = _daecore_entry.managed_python_root() / 'runtime'
    assert python.is_relative_to(tmp_path)
    python.mkdir(parents=True)
    foreign = tmp_path / 'unrelated'
    foreign.mkdir()
    marker = foreign / 'keep'
    marker.write_bytes(b'leave this alone')
    if os.name == 'nt':
        program.parent.rmdir()
    else:
        program.parent.unlink()
    _link(program.parent, foreign)
    assert _daecore_entry.remove_managed_python(python) is None
    assert not python.exists() and not program.parent.parent.exists()
    assert marker.read_bytes() == b'leave this alone'
