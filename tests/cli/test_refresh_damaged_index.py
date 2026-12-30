"""`daecore refresh` replaces a search index that is proven damaged, and no other.

Real: adding a folder, saving a memory, the encrypted index files, the refresh command and Doctor's index check.
The embedding model is a double.
"""
from __future__ import annotations

import json
import sqlite3
from argparse import Namespace
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.retrieval import damaged_index, rebuild
from daecore.storage.index import connections
from daecore.storage.index.pointer import pointer_path

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'controlled_embedder', 'index_and_store_write_authority')

PAGE = 4096
VERIFIED = 'retrieval_generation_verified'


def _refresh(folder=None, **options):
    from daecore.cli.commands.retrieval.refresh import cmd_refresh

    return cmd_refresh(Namespace(workspace_root=folder and str(folder), rebuild_global=folder is None, **options))


@pytest.fixture
def index(tmp_path, isolated_daecore_home):
    """An index over one file and one saved memory, with what a test needs to damage and read it."""
    from daecore.cli.commands.add import cmd_add
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore

    folder = tmp_path / 'repo'
    (folder / 'docs').mkdir(parents=True)
    (folder / 'docs' / 'note.md').write_text('# Note\n\nOne lesson worth finding.\n', encoding='utf-8')
    isolated_daecore_home.mkdir(exist_ok=True)
    assert cmd_add(Namespace(path=str(folder), yes=True)) == 0
    config = load_config()
    with closing(MemoryStore(config)) as store:
        memory = store.remember('A lesson about turbines that must survive.').record
    assert _refresh() == 0
    pointer = pointer_path(config.index_path)
    served = config.index_path.with_name(json.loads(pointer.read_text(encoding='utf-8'))['filename'])
    for suffix in ('-wal', '-shm'):
        served.with_name(served.name + suffix).unlink(missing_ok=True)
    return SimpleNamespace(config=config, folder=folder, memory=memory.id, pointer=pointer, served=served)


def _doctor() -> str:
    """What a whole Doctor run says about the index."""
    from daecore.doctor.session import run_doctor
    from daecore.paths import home

    [record] = [row for row in run_doctor(home_dir=home()).scan.providers if row.provider_id == 'index.retrieval.provider']
    return record.reason_code


def _rows(index) -> list[tuple[str | None, int]]:
    with closing(connections.open_db_readonly(index.config.index_path, allow_wal=True)) as conn:
        return [tuple(row) for row in conn.execute('SELECT memory_id, COUNT(*) FROM chunks GROUP BY memory_id')]


def _overwrite(path) -> None:
    path.write_bytes(b'not a database ' * PAGE)


def _cut_short(path) -> None:
    path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])


def _lose_one_page(path) -> None:
    """The file still opens, so only a read of that page finds the damage."""
    content = bytearray(path.read_bytes())
    content[2 * PAGE:3 * PAGE] = bytes(PAGE)
    path.write_bytes(content)


@pytest.mark.parametrize('damage', [
    _overwrite, _cut_short, _lose_one_page, lambda path: path.write_bytes(b''), lambda path: path.unlink(),
], ids=['overwritten', 'cut short', 'one page lost', 'emptied', 'deleted'])
def test_one_refresh_builds_a_new_index_from_the_files_and_memories(index, capsys, damage):
    before = _rows(index)
    damage(index.served)
    # Doctor's fix for this is the refresh below.
    assert _doctor() == 'retrieval_index_unusable'
    assert _refresh() == 0
    assert 'The search index is damaged' in capsys.readouterr().err
    assert _rows(index) == before == [(None, 1), (index.memory, 1)]
    assert _doctor() == VERIFIED


def _started():
    """The service after its real first steps: the settings, the key and the index check, before it listens."""
    from daecore.daemon_process.start import DaemonStartup
    from daecore.paths import home
    from daecore.security import lock_state

    startup = DaemonStartup('127.0.0.1', 0, str(home() / 'daemon.pid'), None)
    startup.pin_configuration()
    try:
        startup._bootstrap_key()
        return SimpleNamespace(locked=lock_state.snapshot(), key=startup.master_key, ready=startup._configuration_ready())
    finally:
        startup.unpin_configuration()
        lock_state.clear_locked()


@pytest.mark.parametrize('damage', [
    lambda index: _overwrite(index.served), lambda index: _cut_short(index.served), lambda index: index.served.write_bytes(b''),
    lambda index: index.served.unlink(), lambda index: index.pointer.unlink(),
    lambda index: _overwrite(index.served.with_name('index.db.gen-0001')),
], ids=['overwritten', 'cut short', 'emptied', 'deleted', 'pointer deleted', 'an old index that nothing serves'])
def test_the_service_starts_with_a_damaged_index_and_never_blames_the_key(index, damage):
    healthy = _started()
    damage(index)
    started = _started()
    assert not started.locked.locked, started.locked.reason
    assert started.key == healthy.key and started.ready is healthy.ready is True


def test_the_service_still_locks_when_the_memory_store_is_damaged(index):
    from daecore.paths import home

    [store] = home().glob('projects/*/store.enc')
    for suffix in ('-wal', '-shm'):
        store.with_name(store.name + suffix).unlink(missing_ok=True)
    _overwrite(store)
    assert _started().locked.locked


def test_a_healthy_index_for_other_settings_still_stops_the_start(index, monkeypatch):
    monkeypatch.setattr('daecore.config.startup_refresh_required', lambda _config: True)
    started = _started()
    assert not started.locked.locked and started.ready is False


def test_a_served_index_whose_build_never_finished_is_replaced(index):
    """Version 0.3.14 could start a build under the name of a lost index file, and serve it half built. Every refresh
    then refused, because each build first completes the one before it."""
    with closing(connections.open_db(index.served)) as conn:
        assert conn.execute("UPDATE build_handoff SET phase = 'building'").rowcount == 1
        conn.commit()
    assert _doctor() != VERIFIED
    assert _refresh() == 0
    assert _rows(index) == [(None, 1), (index.memory, 1)] and _doctor() == VERIFIED


def test_adding_a_folder_after_the_index_file_was_lost_serves_no_unfinished_index(index, tmp_path, monkeypatch):
    """The pointer names the lost file until the new index is complete, so nothing may be built under that name."""
    from daecore import exit_codes
    from daecore.cli.commands.add import cmd_add
    from daecore.storage.index import pointer
    from daecore.storage.index.generations import publication

    assert pointer.generation_path(index.config.index_path, 1).is_file(), 'the index before the served one is still there'
    index.served.unlink()
    second = tmp_path / 'second'
    (second / 'docs').mkdir(parents=True)
    (second / 'docs' / 'other.md').write_text('# Other\n\nAnother lesson.\n', encoding='utf-8')
    commit, refused = publication.commit_generation, []

    def before_the_switch(base, built, **options):
        with pytest.raises(pointer.GenerationActivationError):
            pointer.read_pointer(base)
        refused.append(built)
        return commit(base, built, **options)

    with monkeypatch.context() as patch:
        patch.setattr(publication, 'commit_generation', before_the_switch)
        # The first folder's files went with the lost index, so the command names the refresh that brings them back.
        assert cmd_add(Namespace(path=str(second), yes=True)) == exit_codes.PARTIAL
    assert refused
    assert _refresh() == 0
    assert sorted(count for _memory, count in _rows(index)) == [1, 2] and _doctor() == VERIFIED


@pytest.mark.parametrize('how', ['cold', 'one folder'])
def test_every_kind_of_refresh_repairs_a_page_the_index_lost(index, how):
    _lose_one_page(index.served)
    assert (_refresh(cold=True) if how == 'cold' else _refresh(index.folder)) == 0
    assert _rows(index) == [(None, 1), (index.memory, 1)] and _doctor() == VERIFIED


def test_a_reader_that_still_holds_the_damaged_file_does_not_stop_the_repair(index):
    """As a running service does; on Windows the open file cannot be deleted."""
    _lose_one_page(index.served)
    with closing(connections.open_db_readonly(index.served, allow_wal=True, metadata_only=True)):
        assert _refresh() == 0
    assert _doctor() == VERIFIED


def test_a_healthy_index_is_never_called_damaged(index, capsys):
    selected = index.pointer.read_bytes()
    assert not damaged_index.unselect_if_damaged(index.config, every_page=True)
    assert index.pointer.read_bytes() == selected
    assert _refresh() == 0 and 'damaged' not in capsys.readouterr().err


@pytest.mark.parametrize('code', ['SQLITE_BUSY', 'SQLITE_LOCKED', 'SQLITE_IOERR', 'SQLITE_NOMEM', 'SQLITE_CANTOPEN'])
def test_a_busy_file_or_a_failing_machine_is_no_damage(index, monkeypatch, code):
    from daecore.storage.database import DB_ERRORS

    fault = DB_ERRORS[0](code)
    fault.sqlite_errorcode = getattr(sqlite3, code)

    def fails(_connection):
        raise fault

    # In this order: naming the second module loads it, and it would keep a fault that the first already holds.
    monkeypatch.setattr('daecore.retrieval.assurance_provider.full_inspection.require_database_integrity', fails)
    monkeypatch.setattr('daecore.sqlite_identity.require_database_integrity', fails)
    assert not damaged_index.is_damaged(index.config, every_page=True)
    assert _doctor() == 'provider_crashed'


def test_a_wrong_key_leaves_the_index_alone(index, monkeypatch):
    """To the database a wrong key looks just like a damaged file; the memory store tells them apart."""
    from daecore.security import key_material
    from daecore.storage.index.key import clear_index_key_cache

    selected, resolve = index.pointer.read_bytes(), key_material.resolve_master
    with monkeypatch.context() as wrong:
        wrong.setattr(key_material, 'resolve_master', lambda **given: replace(resolve(**given), key=b'x' * 32))
        clear_index_key_cache()
        assert not damaged_index.unselect_if_damaged(index.config, every_page=True)
    clear_index_key_cache()
    assert index.pointer.read_bytes() == selected and _doctor() == VERIFIED


def test_another_failure_of_the_build_keeps_the_index_and_its_own_error(index, monkeypatch):
    from daecore.storage.database import DB_ERRORS

    selected, builds = index.pointer.read_bytes(), []

    def fails(*_args, **_options):
        builds.append(1)
        raise DB_ERRORS[0]('the new index could not be written')

    monkeypatch.setattr(rebuild, 'rebuild_index', fails)
    with pytest.raises(DB_ERRORS[0], match='could not be written'):
        _refresh()
    assert builds == [1] and index.pointer.read_bytes() == selected


def test_the_service_never_replaces_a_damaged_index_by_itself(index):
    """It must show the fault; only a command a person runs repairs it."""
    from daecore.storage.index.generations.lease import generation_lease
    from daecore.workspace.registry import load_registry

    _overwrite(index.served)
    selected = index.pointer.read_bytes()
    with generation_lease(index.config.index_path):
        assert rebuild.rebuild_while_leased(index.config, load_registry())['publication_incomplete']
    assert index.pointer.read_bytes() == selected


@pytest.mark.parametrize('damage', [lambda index: _lose_one_page(index.served), lambda index: index.pointer.unlink()],
                         ids=['one page lost', 'no pointer'])
def test_a_refresh_that_needs_daecore_stopped_says_why_it_cannot_repair(index, capsys, monkeypatch, damage):
    from daecore.inference.residency import ResidencyMode

    monkeypatch.setattr('daecore.daemon.refresh.refresh_offline', lambda *_args, **_options: pytest.fail('it paused'))
    damage(index)
    stopped = SimpleNamespace(mode=ResidencyMode.OFFLINE_REQUIRED)
    assert _refresh(_daecore_residency_decision=stopped) != 0
    said = capsys.readouterr().err
    assert 'needs more free memory' in said and 'close other programs' in said
