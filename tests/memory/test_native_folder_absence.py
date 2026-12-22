"""A connected memory folder that is gone follows the workspace rule."""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory import native_folders
from daecore.memory.consent import consent_state
from daecore.memory.native_import import (
    consented_native_memory_routes,
    discover_native_memory_sources,
    import_native_memory_sources,
    refresh_consented_native_memory_sources,
    refresh_native_memory_source,
)
from daecore.memory.store import MemoryStore
from daecore.server.watch.change_queue import QueueOutcome
from daecore.server.watch.native_sync import NativeSync
from daecore.sync import catchup
from daecore.sync.consent import iter_disconnection_errors
from daecore.sync.snapshot import load_source_snapshot
from daecore.workspace.availability import MISSING_GRACE_SECONDS
from daecore.workspace.filesystem import RootObservation
from daecore.workspace.identity import root_key
from tests._helpers.native_import import (
    _config,
    _grant_consent,
    _select_consented_sources,
    _wire_home,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

CODEX = 'imported:codex'
OLD_FOLDER_FILE, NEW_FOLDER_FILE = 'MEMORY.md', 'memory_summary.md'


def _connected(monkeypatch, tmp_path, *, only_old=False):
    home = _wire_home(monkeypatch, tmp_path)
    old, new = home / '.codex' / 'memories', home / '.codex' / 'memories_v2'
    old.mkdir(parents=True)
    (old / OLD_FOLDER_FILE).write_text('Kept in the older folder.', encoding='utf-8')
    if not only_old:
        new.mkdir()
        (new / NEW_FOLDER_FILE).write_text('Kept in the newer folder.', encoding='utf-8')
    sources = discover_native_memory_sources(home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)
    return home, cfg, old, new


def _sync(home, cfg):
    return import_native_memory_sources(cfg, _select_consented_sources(home))


def _probes_see(monkeypatch, state):
    """Every folder asked about observes ``state``, without a helper process."""
    monkeypatch.setattr(
        'daecore.workspace.probes.probe_workspaces',
        lambda entries, **_options: {
            entry.workspace_id: RootObservation(state, entry.root_path) for entry in entries
        },
    )


def _waited_out(folder):
    """Move a running countdown past the wait, as a week of absence would."""
    path = native_folders.folders_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    started = time.time() - MISSING_GRACE_SECONDS - 60
    payload['folders'][root_key(folder)]['missing_since'] = started
    path.write_text(json.dumps(payload), encoding='utf-8')
    return started


def _kept(cfg):
    store = MemoryStore(cfg)
    try:
        return {Path(record.metadata['_daecore_source_path']).name for record in store.list_records()}
    finally:
        store.close()


def _countdown(folder):
    return native_folders.read_folder_states()[root_key(folder)].missing_since


def test_a_vanished_folder_waits_with_its_memory_and_fails_nothing(tmp_path, monkeypatch):
    home, cfg, old, new = _connected(monkeypatch, tmp_path)
    shutil.rmtree(old)
    (new / 'rollout_summaries').mkdir()
    (new / 'rollout_summaries' / 'recap.md').write_text('A recap saved meanwhile.', encoding='utf-8')
    before = time.time()

    report = _sync(home, cfg)  # The real helper process proves the absence here.

    assert report.errors == [] and report.unreadable_folders == 0
    assert report.records_withdrawn == 0 and report.gone_sources == []
    assert list(report.waiting_folders) == [old]
    assert report.waiting_folders[old] >= before + MISSING_GRACE_SECONDS
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE, 'recap.md'}
    # The folder that is gone does not hold back the rest of the source.
    assert consent_state()[CODEX]['imported_count'] == 3


def test_a_second_look_keeps_the_first_date(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    first = _sync(home, cfg).waiting_folders[old]

    assert _sync(home, cfg).waiting_folders[old] == first


def test_an_outage_neither_starts_the_countdown_nor_passes_as_absence(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'inaccessible')
    shutil.rmtree(old)

    report = _sync(home, cfg)

    assert report.unreadable_folders == 1 and report.waiting_folders == {}
    assert _countdown(old) == 0.0
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE}


def test_a_probe_that_cannot_run_is_an_outage(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    shutil.rmtree(old)

    def cannot_start(_entries, **_options):
        raise OSError('no helper process')

    monkeypatch.setattr('daecore.workspace.probes.probe_workspaces', cannot_start)
    report = _sync(home, cfg)

    assert report.unreadable_folders == 1 and report.waiting_folders == {}
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE}


def test_a_folder_that_vanished_before_it_was_ever_identified_still_counts_down(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    shutil.rmtree(old)
    native_folders.folders_path().unlink()

    report = _sync(home, cfg)  # The real probe: what is left above the folder stands in.

    assert report.unreadable_folders == 0 and report.errors == []
    assert list(report.waiting_folders) == [old]


def test_a_linked_folder_takes_its_memory_with_it(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    real, new = tmp_path / 'elsewhere', home / '.codex' / 'memories_v2'
    real.mkdir()
    new.mkdir(parents=True)
    (real / OLD_FOLDER_FILE).write_text('Kept behind a link.', encoding='utf-8')
    (new / NEW_FOLDER_FILE).write_text('Kept in the newer folder.', encoding='utf-8')
    link = home / '.codex' / 'memories'
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(real), str(link))
    else:
        link.symlink_to(real, target_is_directory=True)
    sources = discover_native_memory_sources(home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE}

    _probes_see(monkeypatch, 'missing')
    link.rmdir() if os.name == 'nt' else link.unlink()
    assert list(_sync(home, cfg).waiting_folders) == [link]
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE}
    _waited_out(link)

    report = _sync(home, cfg)

    assert report.records_withdrawn == 1 and report.left_folders == [link]
    assert _kept(cfg) == {NEW_FOLDER_FILE}


def test_a_folder_back_inside_the_wait_clears_its_countdown(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    assert _sync(home, cfg).waiting_folders

    old.mkdir()
    (old / OLD_FOLDER_FILE).write_text('Kept in the older folder.', encoding='utf-8')
    report = _sync(home, cfg)

    assert report.waiting_folders == {} and report.records_withdrawn == 0
    assert _countdown(old) == 0.0
    assert native_folders.waiting_folders([str(old)]) == {}


def test_expiry_needs_a_fresh_proof_and_an_outage_holds_the_date(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    started = _waited_out(old)
    _probes_see(monkeypatch, 'inaccessible')

    report = _sync(home, cfg)

    assert report.unreadable_folders == 1 and report.records_withdrawn == 0
    assert _countdown(old) == started
    assert _kept(cfg) == {OLD_FOLDER_FILE, NEW_FOLDER_FILE}


def test_a_folder_leaves_after_the_wait_and_its_sibling_stays(tmp_path, monkeypatch):
    home, cfg, old, new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)

    report = _sync(home, cfg)

    assert report.records_withdrawn == 1 and report.gone_sources == [] and report.waiting_folders == {}
    assert _kept(cfg) == {NEW_FOLDER_FILE}
    entry = consent_state()[CODEX]
    assert entry['source_paths'] == [str(new)] and list(entry['source_segments']) == [str(new)]
    assert entry['imported_count'] == 1 and entry['lifecycle'] == 'current'

    # The connection no longer holds the folder, so nothing asks about it again.
    after = _sync(home, cfg)
    assert after.errors == [] and after.unreadable_folders == 0
    assert root_key(old) not in native_folders.read_folder_states()


def test_the_file_watcher_alone_can_finish_a_folders_wait(tmp_path, monkeypatch):
    home, cfg, old, new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    route = next(item for item in consented_native_memory_routes() if item.path == old)

    report = import_native_memory_sources(
        cfg, [refresh_native_memory_source(route)], complete_source_set=False,
    )

    # One folder of two left, so the source stays and only that path goes.
    assert report.gone_sources == [] and report.records_withdrawn == 1
    assert consent_state()[CODEX]['source_paths'] == [str(new)]


def test_the_last_folder_leaving_disconnects_its_source(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)

    report = _sync(home, cfg)

    assert report.gone_sources == [CODEX] and report.records_withdrawn == 0
    assert list(iter_disconnection_errors(report.gone_sources)) == []
    entry = consent_state()[CODEX]
    assert entry['enabled'] is False and entry['lifecycle'] == 'disconnected'
    assert _kept(cfg) == set()

    # A disconnection is a decision: the folder coming back reads nothing until
    # someone connects it again.
    old.mkdir()
    (old / OLD_FOLDER_FILE).write_text('Back again.', encoding='utf-8')
    assert _select_consented_sources(home) == []


def test_a_new_folder_keeps_the_source_when_the_old_one_leaves(tmp_path, monkeypatch):
    home, cfg, old, new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    new.mkdir()
    (new / NEW_FOLDER_FILE).write_text('Kept in the newer folder.', encoding='utf-8')

    report = _sync(home, cfg)

    assert report.gone_sources == [] and report.records_withdrawn == 1
    assert _kept(cfg) == {NEW_FOLDER_FILE}
    assert consent_state()[CODEX]['source_paths'] == [str(new)]


def test_a_stale_report_cannot_disconnect_a_source_that_came_back(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    gone = _sync(home, cfg).gone_sources

    # Another sync reads the returned folder before this one acts on its report.
    old.mkdir()
    (old / OLD_FOLDER_FILE).write_text('Back again.', encoding='utf-8')
    _sync(home, cfg)

    assert list(iter_disconnection_errors(gone)) == []
    entry = consent_state()[CODEX]
    assert entry['enabled'] is True and entry['lifecycle'] == 'current'
    assert _kept(cfg) == {OLD_FOLDER_FILE}


def _disconnect_stops_partway(monkeypatch, gone):
    def store_busy(*_arguments):
        raise OSError('the store is busy')

    with monkeypatch.context() as interrupted:
        interrupted.setattr('daecore.memory.native_import.remove_native_mirror', store_busy)
        return list(iter_disconnection_errors(gone))


def test_a_disconnection_that_stopped_partway_finishes_at_the_next_sync(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    gone = _sync(home, cfg).gone_sources

    assert _disconnect_stops_partway(monkeypatch, gone)
    assert consent_state()[CODEX]['lifecycle'] == 'disconnecting'

    lanes = catchup._catch_up_native()

    assert all(lane.ok for lane in lanes)
    assert consent_state()[CODEX]['lifecycle'] == 'disconnected'
    assert _kept(cfg) == set()


def test_the_daemon_finishes_a_disconnection_that_stopped_partway(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    gone = _sync(home, cfg).gone_sources

    assert _disconnect_stops_partway(monkeypatch, gone)

    # Nothing is left to select, and the daemon still has to come back to it.
    assert _daemon(cfg).sync_sources(cfg, []) is True

    assert consent_state()[CODEX]['lifecycle'] == 'disconnected'
    assert _kept(cfg) == set()


def test_a_busy_disconnection_keeps_errors_from_other_sources(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.memory.consent import source_transition_guard
    from daecore.sync import consent

    home = _wire_home(monkeypatch, tmp_path)
    for name in ('.codex/memories/MEMORY.md', '.claude/projects/-tmp-project/memory/feedback_a.md'):
        path = home / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b'Keep this preference.')
    _grant_consent(*discover_native_memory_sources(home))
    cfg = _config(tmp_path)
    sync = _daemon(cfg)

    entries = consent_state()

    def unavailable(_config, consent_key, _record_ids):
        raise OSError(f"could not remove {entries[consent_key]['source_ref']}")

    with monkeypatch.context() as patch:
        patch.setattr('daecore.memory.native_import.remove_native_mirror', unavailable)
        for entry in entries.values():
            assert consent.apply_disconnect(consent.plan_disconnect(entry['source_ref'])).errors
        first, second = consent.unfinished_disconnections()
        with ThreadPoolExecutor(max_workers=1) as pool:
            # Stop at the second source after the first has failed, then at the
            # first before any work. Neither partial pass proves it recovered.
            for busy in (second, first):
                with source_transition_guard(consent.plan_disconnect(busy).source_id):
                    assert pool.submit(sync.sync_sources, cfg, []).result(timeout=10) is False
                shown, count = sync.sync_failures()
                assert count == 1 and f'could not remove {first}' in shown[0]
    assert sync.sync_sources(cfg, []) is True
    assert sync.sync_failures() == ([], 0)


def test_a_file_where_the_folder_stood_waits_and_leaves_like_any_gone_folder(tmp_path, monkeypatch):
    _home, cfg, old, new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    route = next(item for item in consented_native_memory_routes() if item.path == old)
    shutil.rmtree(old)
    old.write_text('not a folder', encoding='utf-8')

    waiting = import_native_memory_sources(
        cfg, [refresh_native_memory_source(route)], complete_source_set=False,
    )
    assert waiting.errors == [] and list(waiting.waiting_folders) == [old]
    _waited_out(old)

    leaving = import_native_memory_sources(
        cfg, [refresh_native_memory_source(route)], complete_source_set=False,
    )

    assert leaving.errors == [] and leaving.records_withdrawn == 1
    assert consent_state()[CODEX]['source_paths'] == [str(new)]


@pytest.mark.parametrize('saved', [
    b'not json',
    b'[]',
    b'{"schema_version": 99, "folders": {}}',
    b'{"schema_version": 1, "folders": []}',
    b'{"schema_version": 1, "folders": {"folder": {"identity": 3, "missing_since": 0}}}',
    b'{"schema_version": 1, "folders": {"folder": {"identity": "", "missing_since": -1}}}',
    b'{"schema_version": 1, "folders": {"folder": {"identity": "", "missing_since": true}}}',
])
def test_a_damaged_record_only_restarts_a_countdown(tmp_path, monkeypatch, saved):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    native_folders.folders_path().write_bytes(saved)

    assert native_folders.read_folder_states() == {}


def test_sources_show_the_wait_and_ask_for_nothing(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    leaves_at = _sync(home, cfg).waiting_folders[old]

    snapshot = load_source_snapshot()

    record = next(item for item in snapshot.sources if item.consent == 'consented')
    assert record.lifecycle == 'missing' and record.availability == 'unavailable'
    assert record.repair is None and record.imported_count == 1
    assert record.missing_folders == [{'path': str(old), 'leaves_at': leaves_at}]
    assert 'missing' not in {item.lifecycle for item in snapshot.sources if item is not record}


def test_a_source_with_one_folder_waiting_stays_connected(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    # Discovery looks first, so it reports the folder short before the wait is on record.
    catchup._catch_up_native()

    record = next(item for item in load_source_snapshot().sources if item.consent == 'consented')

    assert record.lifecycle == 'current' and record.repair is None
    assert [item['path'] for item in record.missing_folders] == [str(old)]


def test_a_source_owes_no_catch_up_once_its_folder_has_left(tmp_path, monkeypatch):
    _home, _cfg, old, new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    catchup._catch_up_native()
    catchup._catch_up_native()  # The next look at the folders sees the wait on record.
    _waited_out(old)
    catchup._catch_up_native()

    record = next(item for item in load_source_snapshot().sources if item.consent == 'consented')

    assert consent_state()[CODEX]['source_paths'] == [str(new)]
    assert record.lifecycle == 'current' and record.repair is None and record.missing_folders == []


def test_sync_names_the_wait_without_failing_the_lane(tmp_path, monkeypatch):
    _home, _cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)

    lane, = catchup._catch_up_native()

    assert lane.ok and lane.detail == 'current' and lane.repair is None
    from daecore.sync.result import SyncResult

    leaving_note = native_folders.leaving_note
    assert lane.warnings == ()
    (path, at), = lane.leaving
    assert path == str(old)
    # A screen shows the day and time as people read dates; --json keeps the exact moment.
    shown = leaving_note(path, at)
    assert shown.startswith(f'folder missing: {old}; its memory leaves after ')
    leaves = shown.rpartition('leaves after ')[2]
    assert leaves[:1].isdigit() and leaves.split()[1].isalpha() and 'T' not in leaves
    exact, = SyncResult(mode='manual', ok=True, exit_code=0, summary='', lanes=[lane]).payload()['lanes'][0]['warnings']
    assert exact == leaving_note(path, at, exact=True) and 'T' in exact.rpartition('leaves after ')[2]


def test_sync_disconnects_a_source_whose_last_folder_left(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)

    lanes = catchup._catch_up_native()

    said = 'disconnected: every folder stayed missing past the wait, and their memory has left'
    assert [lane.detail for lane in lanes if lane.applicable] == [said]
    assert [warning for lane in lanes for warning in lane.warnings] == [said]
    assert all(lane.ok for lane in lanes)
    assert consent_state()[CODEX]['lifecycle'] == 'disconnected'


def test_sync_says_when_one_folder_of_a_source_left(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)

    lanes = catchup._catch_up_native()

    assert [warning for lane in lanes for warning in lane.warnings] == [f'folder gone: {old}; its memory has left']


def _daemon(cfg):
    serving = SimpleNamespace(
        memory_store=lambda: None,
        config=lambda: SimpleNamespace(**vars(cfg), live_reindex=SimpleNamespace(quiet_window_ms=0)),
    )
    return NativeSync(serving, threading.Event())


def test_a_folder_that_cannot_be_read_is_named_by_the_daemon_and_by_sync_until_it_can(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: cfg)
    _probes_see(monkeypatch, 'inaccessible')
    aside = old.rename(tmp_path / 'aside')
    daemon = _daemon(cfg)

    assert daemon.sync_sources(cfg, _select_consented_sources(home)) is False
    # Health and Doctor read this list, and a pass that retries must say what it retries for.
    [named], count = daemon.sync_failures()
    assert count == 1 and named.startswith(f'{old}: ')
    [lane] = [lane for lane in catchup._catch_up_native() if lane.applicable]
    assert (lane.ok, lane.detail, lane.repair) == (False, named, 'daecore sync')

    aside.rename(old)
    assert daemon.sync_sources(cfg, _select_consented_sources(home)) is True
    assert daemon.sync_failures() == ([], 0)


def test_the_daemon_stops_retrying_a_folder_that_is_gone(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    sources = _select_consented_sources(home)

    assert _daemon(cfg).sync_sources(cfg, sources) is True


def test_a_daemon_start_reads_a_gone_folder_from_consent_and_passes(tmp_path, monkeypatch):
    _home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)

    assert _daemon(cfg).sync_sources(cfg, refresh_consented_native_memory_sources()) is True
    assert native_folders.waiting_folders([str(old)])


def test_a_file_event_in_a_waiting_folder_is_not_retried(tmp_path, monkeypatch):
    _home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'missing')
    route = next(item for item in consented_native_memory_routes() if item.path == old)
    shutil.rmtree(old)

    assert _daemon(cfg).apply_event(old, (route,)) is QueueOutcome.APPLIED


def test_the_daemon_keeps_retrying_an_outage(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path)
    _probes_see(monkeypatch, 'inaccessible')
    shutil.rmtree(old)
    sources = _select_consented_sources(home)

    assert _daemon(cfg).sync_sources(cfg, sources) is False


def test_the_daemon_disconnects_a_source_whose_last_folder_left(tmp_path, monkeypatch):
    home, cfg, old, _new = _connected(monkeypatch, tmp_path, only_old=True)
    _probes_see(monkeypatch, 'missing')
    shutil.rmtree(old)
    _sync(home, cfg)
    _waited_out(old)
    sources = _select_consented_sources(home)

    assert _daemon(cfg).sync_sources(cfg, sources) is True

    assert consent_state()[CODEX]['lifecycle'] == 'disconnected'
    assert _kept(cfg) == set()
