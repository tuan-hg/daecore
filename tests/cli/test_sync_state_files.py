"""Daecore's own two files about agent memory: what happens when one is damaged, or busy for a moment."""
from __future__ import annotations

import json

import pytest

from daecore.memory.store import MemoryStore
from daecore.sync import catchup
from daecore.sync.discovery import (
    DamagedDiscoveryError,
    NativeDiscoveryError,
    discovery_path,
    persist_native_discovery,
    read_native_discovery,
    read_native_discovery_state,
)
from daecore.sync.reattach import import_native_sources
from tests._helpers.native_import import _config, _wire_home
from tests._helpers.scanner import only_windows_refuses
from tests.cli.test_sync_reattach import _connect, _memory_folder

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')

DAMAGE = {
    'cut short': lambda text: text[:40],
    'not text': lambda text: '\udcff\udcfe',
    'another shape': lambda text: json.dumps({'schema_version': json.loads(text)['schema_version']}),
}


def _damage(path, how):
    path.write_bytes(DAMAGE[how](path.read_text(encoding='utf-8')).encode('utf-8', 'surrogateescape'))


@pytest.fixture
def connected(tmp_path, monkeypatch):
    """One connected and imported memory folder."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    config = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda *_, **__: config)
    import_native_sources(config, _connect(fake_home))
    return fake_home, config


def _memories(config):
    store = MemoryStore(config)
    try:
        return {record.content: record.id for record in store.list_records()}
    finally:
        store.close()


def _sync():
    return [(lane.ok, lane.detail, lane.repair) for lane in catchup.catch_up_all(refresh=lambda *_: 0)]


@pytest.mark.parametrize('how', DAMAGE)
def test_the_next_sync_replaces_a_damaged_scan_record(connected, how):
    """The record holds only what a scan finds again, so nobody has to repair it by hand."""
    _fake_home, config = connected
    before, kept = read_native_discovery(), _memories(config)
    _damage(discovery_path(), how)
    with pytest.raises(DamagedDiscoveryError, match='run `daecore sync`'):
        read_native_discovery()

    assert _sync() == [(True, 'current', None)]

    [row], [earlier] = read_native_discovery(), before
    assert (row.source_id, row.source_ref, row.paths) == (earlier.source_id, earlier.source_ref, earlier.paths)
    assert _memories(config) == kept


def test_a_scan_of_part_of_the_folders_leaves_a_damaged_record(connected):
    """It would drop every source it did not visit."""
    from daecore.memory.native_import import refresh_consented_native_memory_sources

    _damage(discovery_path(), 'cut short')
    damaged = discovery_path().read_bytes()

    with pytest.raises(DamagedDiscoveryError):
        persist_native_discovery(refresh_consented_native_memory_sources(), complete_scan=False)

    assert discovery_path().read_bytes() == damaged


def test_a_record_that_cannot_be_opened_is_not_called_damaged(connected, monkeypatch):
    before = discovery_path().read_bytes()

    def refuse(_path):
        raise PermissionError(13, 'Access is denied')

    with monkeypatch.context() as patch:
        patch.setattr('daecore.sync.discovery.read_while_replaced', refuse)
        with pytest.raises(NativeDiscoveryError, match='cannot be read at') as refused:
            persist_native_discovery((), complete_scan=True)
    assert not isinstance(refused.value, DamagedDiscoveryError)
    assert discovery_path().read_bytes() == before


@only_windows_refuses
def test_a_scan_record_that_is_busy_for_a_moment_is_read_after_it(connected, scanner):
    """Windows refuses to open a file while another process puts a new one in its place."""
    scanner.open(discovery_path(), lets='')

    assert len(read_native_discovery_state().sources) == 1


def test_every_command_names_the_fix_for_damaged_connections(connected, monkeypatch, capsys):
    """Only the user knows what they chose, so another sync could never help."""
    from types import SimpleNamespace

    from daecore.cli.commands.sources import cmd_sources
    from daecore.memory.consent import SourceConsentError, consent_path
    from daecore.sync.consent import plan_connect

    monkeypatch.setattr('daecore.daemon.status.build_snapshot', lambda: {'alive': False})
    _damage(consent_path(), 'cut short')
    damaged = consent_path().read_bytes()

    [(ok, detail, repair)] = _sync()
    assert (ok, repair) == (False, 'daecore setup')
    assert detail.startswith('the agent memory connections are damaged at ')
    with pytest.raises(SourceConsentError, match='are damaged at') as refused:
        plan_connect('claude')
    assert refused.value.repair == 'daecore setup'
    cmd_sources(SimpleNamespace(json=False))
    assert 'run `daecore setup`' in ' '.join(capsys.readouterr().out.split())
    assert consent_path().read_bytes() == damaged


def test_the_service_reports_damaged_connections_only_while_they_last(connected):
    from daecore.memory.consent import consent_path
    from tests.memory.test_native_import_refusals import _service

    _fake_home, config = connected
    service, saved = _service(config), consent_path().read_bytes()
    _damage(consent_path(), 'cut short')

    assert service.synchronize(config, startup=False) is False
    [failure], count = service.sync_failures()
    assert count == 1 and failure.endswith('run `daecore setup`')

    consent_path().write_bytes(saved)
    assert service.sync_failures() == ([], 0)


@only_windows_refuses
def test_connections_that_are_busy_for_a_moment_are_read_after_it(connected, scanner):
    from daecore.memory.consent import consent_path, consent_state

    scanner.open(consent_path(), lets='')

    assert len(consent_state()) == 1
