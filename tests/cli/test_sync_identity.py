from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory.native_import import NativeMemorySource
from daecore.source_identity import SOURCE_ID_PREFIX, is_native_source_id
from daecore.sync.identity import consent_identity_fields, mint_native_source_ref
from daecore.workspace.identity import (
    mint_workspace_source_ref,
    reject_workspace_source_ref_collisions,
    reject_workspace_suffix_collisions,
    short_suffix,
)


def test_workspace_source_ref_is_name_at_suffix():
    workspace_id = 'ws-zveyj3fxan6cedtwkp4ppksmay'
    assert mint_workspace_source_ref('daecore', workspace_id) == (
        f'daecore@{short_suffix(workspace_id)}'
    )


@pytest.mark.parametrize('value', ['', 'src_keep', 'src_' + 'g' * 32, 'src_' + '0' * 31])
def test_invalid_persisted_source_identity_is_refused(value):
    with pytest.raises(ValueError, match='persisted native source identity'):
        consent_identity_fields(kind='codex', consent_key='imported:codex', existing={'source_id': value})


def test_a_new_local_source_identity_cannot_match_another_installation():
    first = consent_identity_fields(kind='codex', consent_key='imported:codex')
    another = consent_identity_fields(kind='codex', consent_key='imported:codex')
    assert first['source_id'] != another['source_id']
    assert first['source_id'].startswith(SOURCE_ID_PREFIX)
    assert is_native_source_id(first['source_id'])
    assert first['source_ref'] == another['source_ref'] == 'codex'
    assert consent_identity_fields(kind='codex', consent_key='imported:codex', existing=first) == first


def test_native_source_refs_are_copyable():
    assert mint_native_source_ref(kind='codex', consent_key='imported:codex', source_id='src_' + '1' * 32) == 'codex'
    assert mint_native_source_ref(
        kind='claude-code',
        consent_key='imported:claude-code:ws-zveyj3fxan6cedtwkp4ppksmay',
        source_id='src_' + '1' * 32,
        workspace_display='daecore',
        workspace_id='ws-zveyj3fxan6cedtwkp4ppksmay',
    ) == f'claude:daecore@{short_suffix("ws-zveyj3fxan6cedtwkp4ppksmay")}'
    unregistered = mint_native_source_ref(
        kind='claude-code',
        consent_key='imported:claude-code:C--work-unregistered',
        source_id='src_' + '1' * 32,
    )
    assert unregistered.startswith('claude:unregistered@')
    assert 'C--work' not in unregistered


def test_posix_workspace_name_with_backslash_remains_a_callable_source_ref(tmp_path, monkeypatch):
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import plan_connect

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=()),
    )
    workspace_id = 'ws-zveyj3fxan6cedtwkp4ppksmay'
    source_ref = mint_native_source_ref(
        kind='claude-code',
        consent_key=f'imported:claude-code:{workspace_id}',
        source_id='src_' + '1' * 32,
        workspace_display=r'service\v2',
        workspace_id=workspace_id,
    )

    # Connect takes it as a reference: it is refused only as an unknown source.
    with pytest.raises(SourceConsentError) as refusal:
        plan_connect(source_ref)
    assert 'never a path' not in str(refusal.value)
    assert source_ref == r'claude:service\v2@zveyj3fx'


def test_workspace_bound_claude_directories_share_one_ref():
    values = {
        mint_native_source_ref(
            kind='claude-code',
            consent_key=f'imported:claude-code:{unit}',
            source_id='src_' + '1' * 32,
            workspace_display='daecore',
            workspace_id='ws-zveyj3fxan6cedtwkp4ppksmay',
        )
        for unit in ('root', 'nested-project')
    }

    assert values == {'claude:daecore@zveyj3fx'}


def test_snapshot_keeps_healthy_rows_when_two_persisted_refs_collide(
    monkeypatch,
):
    from daecore.daemon.sync_policy import SyncPolicy
    from daecore.sync import snapshot
    from daecore.sync.discovered_source import DiscoveredNativeSource

    rows = tuple(
        DiscoveredNativeSource(
            source_id=f'src_{index:032x}',
            source_ref='claude:collision',
            kind='claude-code',
            consent_key=f'imported:claude-code:project-{index}',
            paths=(f'C:/claude/project-{index}/memory',),
            segments=((f'C:/claude/project-{index}/memory', ''),),
            workspace_id=None,
            file_count=1,
            readable=True,
            scan_complete=True,
            discovered_at='2026-08-29T00:00:00+00:00',
        )
        for index in (1, 2)
    )
    monkeypatch.setattr(
        snapshot,
        'read_sync_policy',
        lambda: SyncPolicy(automatic=False, source='operator'),
    )
    monkeypatch.setattr(
        'daecore.daemon.status.build_snapshot',
        lambda: {'alive': False, 'live_updates': {}},
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=()),
    )
    monkeypatch.setattr(
        'daecore.memory.consent.consent_state',
        lambda: {},
    )
    monkeypatch.setattr(snapshot, 'read_native_discovery', lambda: rows)

    loaded = snapshot.load_source_snapshot()

    assert loaded.error is None
    assert len(loaded.sources) == 2
    assert {row.lifecycle for row in loaded.sources} == {'invalid'}
    assert all('identity_error' in row.watcher for row in loaded.sources)


def test_consent_identity_preserves_already_minted_fields():
    minted = consent_identity_fields(
        kind='codex',
        consent_key='imported:codex',
        existing={'source_id': 'src_' + '1' * 32, 'source_ref': 'kept-ref'},
    )
    assert minted == {'source_id': 'src_' + '1' * 32, 'source_ref': 'kept-ref'}


def test_source_ref_collision_is_an_integrity_error():
    with pytest.raises(ValueError, match='collides'):
        reject_workspace_source_ref_collisions([
            ('same@aaaaaaa1', 'ws-1'),
            ('same@aaaaaaa1', 'ws-2'),
        ])


def test_workspace_suffix_collision_is_an_integrity_error():
    with pytest.raises(ValueError, match='suffix'):
        reject_workspace_suffix_collisions([
            ('aaaaaaaa', 'ws-1'),
            ('aaaaaaaa', 'ws-2'),
        ])


def test_full_discovery_watermark_survives_restart_and_partial_scans(
    tmp_path, monkeypatch,
):
    from daecore.sync.discovery import (
        FULL_DISCOVERY_INTERVAL_SECONDS,
        persist_native_discovery,
        read_native_discovery_state,
        seconds_until_native_discovery,
    )
    from daecore.time_utils import parse_time

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    source = NativeMemorySource(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex' / 'memories',
        files=(),
        readable=True,
        scan_complete=True,
    )
    assert seconds_until_native_discovery() == 0.0

    persist_native_discovery([source], complete_scan=True)
    first = read_native_discovery_state()
    completed = parse_time(first.last_complete_scan_at)
    assert completed is not None
    assert 0 < seconds_until_native_discovery(now=completed) <= (
        FULL_DISCOVERY_INTERVAL_SECONDS
    )

    persist_native_discovery([source], complete_scan=False)
    second = read_native_discovery_state()
    assert second.last_complete_scan_at == first.last_complete_scan_at
    assert second.sources[0].segments == ((str(source.path), ''),)
    assert seconds_until_native_discovery(
        now=completed + timedelta(seconds=FULL_DISCOVERY_INTERVAL_SECONDS + 1)
    ) == 0.0


def test_partial_discovery_replaces_a_case_only_path_alias(
    tmp_path,
    monkeypatch,
):
    from daecore.sync.discovery import (
        persist_native_discovery,
        read_native_discovery,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr('daecore.workspace.identity._FOLD_ROOT_CASE', True)
    path = str(tmp_path / 'Codex' / 'Memories')
    source = NativeMemorySource(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=Path(path),
        files=(),
        readable=True,
        scan_complete=True,
        segment_key='',
    )
    persist_native_discovery([source], complete_scan=True)
    alias = replace(source, path=Path(path.swapcase()))

    persist_native_discovery([alias], complete_scan=False)

    rows = read_native_discovery()
    assert rows[0].paths == (path.swapcase(),)
    assert rows[0].segments == ((path.swapcase(), ''),)


@pytest.mark.parametrize('was_complete', [False, True])
def test_a_partial_scan_of_every_source_path_judges_its_completeness(
    tmp_path, monkeypatch, was_complete,
):
    from daecore.sync.discovery import persist_native_discovery, read_native_discovery

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    source = NativeMemorySource(
        kind='codex', consent_key='imported:codex', workspace_id=None,
        path=tmp_path / 'codex' / 'memories', files=(), readable=True,
        scan_complete=was_complete, segment_key='',
    )
    persist_native_discovery([source], complete_scan=True)

    rescanned = replace(source, scan_complete=not was_complete)
    persist_native_discovery([rescanned], complete_scan=False)

    assert read_native_discovery()[0].scan_complete is (not was_complete)


def test_unrecognized_items_persist_and_a_partial_scan_keeps_the_other_folders(tmp_path, monkeypatch):
    from daecore.sync.discovery import persist_native_discovery, read_native_discovery

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    def folder(name, *unrecognized):
        return NativeMemorySource(
            kind='codex', consent_key='imported:codex', workspace_id=None,
            path=tmp_path / 'codex' / name, files=(), readable=True, scan_complete=True,
            segment_key=name, unrecognized=unrecognized,
        )

    persist_native_discovery([folder('one', 'stray.txt'), folder('two', 'other/')], complete_scan=True)
    assert read_native_discovery()[0].unrecognized == ('other/', 'stray.txt')

    # A watcher reads only the folders it was given, so it never speaks for
    # another one, or for a new store folder beside them.
    persist_native_discovery([folder('one')], complete_scan=False)
    assert read_native_discovery()[0].unrecognized == ('other/', 'stray.txt')
    persist_native_discovery([folder('one'), folder('two')], complete_scan=False)
    assert read_native_discovery()[0].unrecognized == ('other/', 'stray.txt')

    persist_native_discovery([folder('one'), folder('two')], complete_scan=True)
    assert read_native_discovery()[0].unrecognized == ()


@pytest.mark.parametrize('kind', ['codex', 'claude-code'])
def test_a_partial_scan_keeps_a_missing_consented_path_incomplete(tmp_path, monkeypatch, kind):
    from daecore.memory.consent import record_import_complete
    from daecore.sync.consent import grant_install_sources, plan_connect
    from daecore.sync.discovery import persist_native_discovery, read_native_discovery
    from tests.cli.test_sync_consent import _wire_home

    _wire_home(tmp_path, monkeypatch)
    sources = []
    for name in ('present', 'missing'):
        (tmp_path / name).mkdir()
        sources.append(NativeMemorySource(
            kind=kind, consent_key='imported:codex' if kind == 'codex' else 'imported:claude-code:workspace',
            workspace_id=None if kind == 'codex' else 'ws-test',
            path=tmp_path / name, files=(), segment_key=name, readable=True, scan_complete=True,
        ))
    grant_install_sources(sources)
    assert record_import_complete(sources, imported_count=0)
    persist_native_discovery(sources, complete_scan=True)
    source_ref = read_native_discovery()[0].source_ref
    sources[1].path.rmdir()
    persist_native_discovery(sources[:1], complete_scan=True)
    assert read_native_discovery()[0].scan_complete is False

    # A watcher pass that rescans only the surviving path proves nothing about the missing one.
    persist_native_discovery(sources[:1], complete_scan=False)

    assert read_native_discovery()[0].scan_complete is False
    assert plan_connect(source_ref).already_current is False


def test_a_partial_scan_of_some_paths_keeps_an_unseen_incomplete_path(tmp_path, monkeypatch):
    from daecore.sync.discovery import persist_native_discovery, read_native_discovery

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    first, second = (
        NativeMemorySource(
            kind='codex', consent_key='imported:codex', workspace_id=None,
            path=tmp_path / name, files=(), readable=True,
            scan_complete=complete, segment_key=name,
        )
        for name, complete in (('first', False), ('second', True))
    )
    persist_native_discovery([first, second], complete_scan=True)

    persist_native_discovery([second], complete_scan=False)

    assert read_native_discovery()[0].scan_complete is False


@pytest.mark.parametrize(
    ('field', 'value', 'message'),
    [
        ('source_id', 'src_wrong', 'source_id'),
        ('source_ref', 'not-codex', 'source_ref'),
    ],
)
def test_discovery_refuses_identity_fields_it_could_not_have_minted(
    tmp_path,
    monkeypatch,
    field,
    value,
    message,
):
    from daecore.sync.discovery import (
        NativeDiscoveryError,
        discovery_path,
        persist_native_discovery,
        read_native_discovery,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    source = NativeMemorySource(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=tmp_path / 'codex' / 'memories',
        files=(),
        readable=True,
        scan_complete=True,
    )
    persist_native_discovery([source], complete_scan=True)
    payload = json.loads(discovery_path().read_text(encoding='utf-8'))
    payload['sources'][0][field] = value
    discovery_path().write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeDiscoveryError, match=message):
        read_native_discovery()


@pytest.mark.parametrize('version', [2, 4])
def test_discovery_discards_noncurrent_identity_semantics_without_rewriting(tmp_path, monkeypatch, version):
    from daecore.sync.discovery import discovery_path, read_native_discovery_state

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    path = discovery_path()
    path.parent.mkdir(parents=True)
    # A row only another version could read: interpreting it would raise.
    payload = json.dumps({
        'schema_version': version, 'updated_at': '2026-09-23T00:00:00Z',
        'last_complete_scan_at': '2026-09-23T00:00:00Z', 'sources': [{'identity': 'other rules'}],
    })
    path.write_text(payload, encoding='utf-8')
    state = read_native_discovery_state()
    assert state.sources == () and state.last_complete_scan_at is None
    assert path.read_text(encoding='utf-8') == payload


def test_discovery_refuses_a_version_that_is_not_an_integer(tmp_path, monkeypatch):
    from daecore.sync.discovery import NativeDiscoveryError, discovery_path, read_native_discovery

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    path = discovery_path()
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        'schema_version': 2.0, 'updated_at': '2026-09-23T00:00:00Z',
        'last_complete_scan_at': None, 'sources': [],
    }), encoding='utf-8')
    with pytest.raises(NativeDiscoveryError, match='unsupported schema version'):
        read_native_discovery()
