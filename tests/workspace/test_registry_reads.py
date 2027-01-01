"""Registry snapshots remain readable while Windows replaces their pathname."""
import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from daecore import file_read
from daecore.workspace.registry import (
    RegistryError,
    WorkspaceEntry,
    load_registry,
    load_registry_cached,
    registry_path,
)
from tests._helpers.workspace_registry import damage_beyond_repair, register_workspace


@pytest.fixture
def registered(tmp_path, monkeypatch, absorb_authority):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    register_workspace(WorkspaceEntry(workspace_id='ws-reader01', display_name='old', root_path=str(workspace)))
    return registry_path()


@pytest.mark.skipif(os.name != 'nt', reason='Windows sharing contract')
def test_registry_reader_shares_the_native_rename_handle(registered):
    import win32con
    import win32file

    expected = load_registry()
    handle = win32file.CreateFile(str(registered), win32con.DELETE,
        win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
        None, win32con.OPEN_EXISTING, win32con.FILE_ATTRIBUTE_NORMAL, None)
    try:
        assert load_registry() == expected
    finally:
        handle.Close()


def test_registry_replacement_preserves_the_open_snapshot_and_refreshes_cache(registered, monkeypatch):
    from daecore.file_replace import replace_file

    replacement = registered.with_name('replacement.toml')
    replacement.write_text(registered.read_text(encoding='utf-8').replace('display_name = "old"',
                                                                       'display_name = "new"'), encoding='utf-8')
    opened, replace = file_read.open_shared_read, os.replace
    attempted = threading.Event()
    replacements = []

    def publish(*args, **kwargs):
        try:
            return replace(*args, **kwargs)
        finally:
            attempted.set()

    monkeypatch.setattr(os, 'replace', publish)

    @contextmanager
    def replaced_during_read(path):
        with opened(path) as stream:
            if replacements:
                yield stream
                return
            prefix = stream.read(13)
            # Windows may defer replacement until this reader closes. Use the
            # real publisher's bounded retry, with its first attempt overlapping
            # the read; POSIX may replace immediately without changing held bytes.
            replacements.append(writer.submit(replace_file, replacement, registered))
            assert attempted.wait(2), 'publication never reached its rename'
            yield io.BytesIO(prefix + stream.read())

    monkeypatch.setattr(file_read, 'open_shared_read', replaced_during_read)
    with ThreadPoolExecutor(1) as writer:
        assert load_registry_cached().workspaces[0].display_name == 'old'
        replacements[0].result(2)
    assert load_registry_cached().workspaces[0].display_name == 'new'
    assert len(replacements) == 1


def test_registry_keeps_existing_file_link_semantics(registered):
    target = registered.with_name('linked-registry.toml')
    expected = load_registry()
    target.write_bytes(registered.read_bytes())
    registered.unlink()
    try:
        registered.symlink_to(target)
    except OSError as exc:
        pytest.skip(f'host cannot create symbolic links: {exc}')
    assert load_registry() == expected


def test_reading_a_damaged_registry_closes_the_native_descriptors(registered, monkeypatch):
    damage_beyond_repair(b'[invalid')
    opened, descriptors = file_read.open_shared_read, []

    @contextmanager
    def recorded(path):
        with opened(path) as stream:
            descriptors.append(stream.fileno())
            yield stream

    monkeypatch.setattr(file_read, 'open_shared_read', recorded)
    with pytest.raises(RegistryError, match='is damaged'):
        load_registry()
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


@pytest.mark.skipif(os.name != 'nt', reason='Windows sharing contract')
def test_registry_permission_failure_stays_visible(registered):
    import win32con
    import win32file

    handle = win32file.CreateFile(str(registered), win32con.GENERIC_READ, 0,
        None, win32con.OPEN_EXISTING, win32con.FILE_ATTRIBUTE_NORMAL, None)
    try:
        with pytest.raises(RegistryError, match='cannot be read') as failure:
            load_registry()
        assert isinstance(failure.value.__cause__, OSError)
    finally:
        handle.Close()
