from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore.memory import consent as memory_consent
from daecore.memory.consent import (
    NativeConsentError,
    SourceConsentError,
    consent_state,
    record_import_complete,
)
from daecore.sync.consent import (
    apply_connect,
    apply_disconnect,
    grant_install_sources,
    plan_connect,
    plan_disconnect,
)

# The native-mirror owner's inventory and removal, which disconnect reads and calls.
_MIRROR_IDS = 'daecore.memory.native_import.native_mirror_record_ids'
_REMOVE_MIRROR = 'daecore.memory.native_import.remove_native_mirror'


def _source(tmp_path):
    root = tmp_path / 'codex' / 'memories'
    root.mkdir(parents=True)
    return SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=root,
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )


def _wire_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=()),
    )
    # Mirror inventory and removal receive the loaded configuration; the
    # mirror owner is faked per test, so any configuration object will do.
    config = SimpleNamespace()
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    return home


def test_disconnect_revokes_before_cleanup_and_stays_revoked_on_failure(
    tmp_path,
    monkeypatch,
):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])

    with patch(_MIRROR_IDS, return_value=('imp_a',)):
        plan = plan_disconnect('codex')

    def fail_after_revocation(*_args):
        entry = consent_state()['imported:codex']
        assert entry['enabled'] is False
        assert entry['lifecycle'] == 'disconnecting'
        raise OSError('injected cleanup failure')

    with (
        patch(_MIRROR_IDS, return_value=('imp_a',)),
        patch(_REMOVE_MIRROR, side_effect=fail_after_revocation),
    ):
        outcome = apply_disconnect(plan)

    assert outcome.reconciled is False
    assert outcome.lifecycle == 'disconnecting'
    entry = consent_state()['imported:codex']
    assert entry['enabled'] is False
    assert entry['lifecycle'] == 'disconnecting'


def test_disconnect_completes_and_repeat_is_a_noop(tmp_path, monkeypatch):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])

    with patch(_MIRROR_IDS, return_value=('imp_a',)):
        first_plan = plan_disconnect('codex')
    with (
        patch(_MIRROR_IDS, return_value=('imp_a',)),
        patch(_REMOVE_MIRROR) as cleanup,
    ):
        first = apply_disconnect(first_plan)

    assert first.reconciled is True
    cleanup.assert_called_once()
    entry = consent_state()['imported:codex']
    assert entry['enabled'] is False
    assert entry['lifecycle'] == 'disconnected'

    with patch(_MIRROR_IDS, return_value=()):
        repeat_plan = plan_disconnect('codex')
    with (
        patch(_MIRROR_IDS, return_value=()),
        patch(_REMOVE_MIRROR) as repeat_cleanup,
    ):
        repeat = apply_disconnect(repeat_plan)

    assert repeat.reconciled is True
    assert repeat.detail == 'already disconnected with no residue'
    repeat_cleanup.assert_not_called()


def test_reconnecting_reads_the_folders_that_exist_now(tmp_path, monkeypatch):
    from daecore.sync.discovery import persist_native_discovery

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    with patch(_MIRROR_IDS, return_value=()):
        plan = plan_disconnect('codex')
    with patch(_MIRROR_IDS, return_value=()), patch(_REMOVE_MIRROR):
        apply_disconnect(plan)
    source.path.rmdir()
    store = source.path.with_name('memories_v2')
    store.mkdir()
    persist_native_discovery(
        [SimpleNamespace(**{**vars(source), 'path': store, 'segment_key': 'memories_v2'})],
        complete_scan=True,
    )

    assert plan_connect('codex').paths == (str(store),)


def test_disconnected_source_with_restored_residue_can_resume_cleanup(
    tmp_path,
    monkeypatch,
):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    with (
        patch(_MIRROR_IDS, return_value=()),
        patch(_REMOVE_MIRROR),
    ):
        assert apply_disconnect(plan_disconnect('codex')).reconciled is True

    with (
        patch(
            _MIRROR_IDS,
            return_value=('imp_restored',),
        ),
        patch(_REMOVE_MIRROR) as delete_mirror,
    ):
        outcome = apply_disconnect(plan_disconnect('codex'))

    assert outcome.reconciled is True
    assert outcome.lifecycle == 'disconnected'
    delete_mirror.assert_called_once()
    assert consent_state()['imported:codex']['disconnected_at']


def test_disconnect_reports_partial_when_final_status_write_fails(
    tmp_path,
    monkeypatch,
):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    with patch(_MIRROR_IDS, return_value=('imp_a',)):
        plan = plan_disconnect('codex')

    real_save = memory_consent.save_consent_entries
    calls = 0

    def fail_final_write(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('injected final write failure')
        return real_save(*args, **kwargs)

    with (
        patch(_MIRROR_IDS, return_value=('imp_a',)),
        patch(_REMOVE_MIRROR),
        patch.object(memory_consent, 'save_consent_entries', side_effect=fail_final_write),
    ):
        outcome = apply_disconnect(plan)

    assert outcome.reconciled is False
    assert outcome.lifecycle == 'disconnecting'
    assert 'pending confirmation' in outcome.detail
    assert consent_state()['imported:codex']['lifecycle'] == 'disconnecting'


def test_source_transition_lock_failure_is_a_domain_refusal(
    tmp_path,
    monkeypatch,
):
    from contextlib import contextmanager

    _wire_home(tmp_path, monkeypatch)

    @contextmanager
    def unavailable_guard(*_args, **_kwargs):
        raise TimeoutError('injected lock timeout')
        yield  # pragma: no cover

    monkeypatch.setattr(
        'daecore.memory.consent.state_write_guard',
        unavailable_guard,
    )

    with (
        pytest.raises(SourceConsentError, match='busy or unavailable'),
        memory_consent.source_transition_guard('src_test'),
    ):
        pass


def test_source_transition_lock_directory_failure_is_a_domain_refusal(
    tmp_path,
    monkeypatch,
):

    home = _wire_home(tmp_path, monkeypatch)
    home.mkdir(parents=True)
    (home / 'native-source-transitions').write_text('not a directory', encoding='utf-8')

    with (
        pytest.raises(SourceConsentError, match='busy or unavailable'),
        memory_consent.source_transition_guard('src_test'),
    ):
        pass


def test_disconnect_refuses_a_stale_approved_consent_state(tmp_path, monkeypatch):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    with patch(_MIRROR_IDS, return_value=('imp_a',)):
        stale_plan = plan_disconnect('codex')

    assert record_import_complete([source], imported_count=0) is True

    with (
        patch(_MIRROR_IDS, return_value=('imp_a',)),
        pytest.raises(SourceConsentError, match='changed after the plan'),
    ):
        apply_disconnect(stale_plan)


def test_connect_refuses_when_consent_changes_after_the_displayed_plan(
    tmp_path, monkeypatch,
):
    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    from daecore.sync.discovery import persist_native_discovery

    persist_native_discovery(
        [source],
        complete_scan=True,
    )
    plan = plan_connect('codex')
    grant_install_sources([source])

    with patch('daecore.memory.native_import.refresh_native_memory_source', return_value=source):
        with pytest.raises(SourceConsentError, match='changed after the plan'):
            apply_connect(plan)


def test_connect_refuses_when_the_displayed_file_set_changes(
    tmp_path,
    monkeypatch,
):
    from daecore.sync.discovery import persist_native_discovery

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    persist_native_discovery(
        [source],
        complete_scan=True,
    )
    plan = plan_connect('codex')

    (source.path / 'memory_summary.md').write_text(
        'A source file appeared after approval.',
        encoding='utf-8',
    )
    with pytest.raises(SourceConsentError, match='changed after the plan'):
        apply_connect(plan)
    assert consent_state() == {}


@pytest.mark.parametrize('first_writer', ['discovery', 'consent'])
def test_first_discovery_and_consent_share_one_identity_under_concurrent_publication(
    tmp_path, monkeypatch, first_writer,
):
    from daecore.sync import consent, discovery, identity

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    minted = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    real_identity = identity.consent_identity_fields
    calls = []

    def pause_first_identity(**kwargs):
        value = real_identity(**kwargs)
        calls.append(value)
        if len(calls) == 1:
            minted.set()
            assert release.wait(timeout=5)
        return value

    monkeypatch.setattr(discovery, 'consent_identity_fields', pause_first_identity)
    monkeypatch.setattr(consent, 'consent_identity_fields', pause_first_identity)
    writers = {
        'discovery': lambda: discovery.persist_native_discovery([source], complete_scan=True),
        'consent': lambda: grant_install_sources([source]),
    }
    second_writer = 'consent' if first_writer == 'discovery' else 'discovery'

    def publish_second():
        second_started.set()
        return writers[second_writer]()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(copy_context().run, writers[first_writer])
        try:
            assert minted.wait(timeout=5)
            second = pool.submit(copy_context().run, publish_second)
            assert second_started.wait(timeout=5)
            with pytest.raises(FutureTimeoutError):
                second.result(timeout=0.2)
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)

    saved = consent_state()[source.consent_key]
    (observed,) = discovery.read_native_discovery()
    assert observed.source_id == saved['source_id'] == calls[0]['source_id']
    assert observed.source_ref == saved['source_ref'] == 'codex'
    (again,) = discovery.persist_native_discovery([source], complete_scan=True)
    assert again.source_id == saved['source_id']

@pytest.mark.parametrize('rediscovered_before_write', [False, True])
def test_connect_completes_a_real_import_under_the_nested_source_lock(
    tmp_path,
    monkeypatch,
    canonical_store_authority,
    offline_passage_geometry,
    rediscovered_before_write,
):
    from daecore.memory.store import MemoryStore
    from daecore.sync.discovery import persist_native_discovery, read_native_discovery
    from daecore.sync.reattach import import_native_sources
    from tests._helpers.native_import import _config

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    (source.path / 'memory_summary.md').write_text(
        'Connected through the shared consent and import transaction.',
        encoding='utf-8',
    )
    persist_native_discovery(
        [source],
        complete_scan=True,
    )
    plan = plan_connect('codex')
    config = _config(tmp_path)

    def import_real(_config, sources):
        return import_native_sources(
            config,
            sources,
        )

    with patch(
        'daecore.sync.reattach.import_native_sources',
        side_effect=import_real,
    ):
        if rediscovered_before_write:
            real_guard = memory_consent.consent_write_guard
            rediscovered = False

            @contextmanager
            def rediscover_then_guard(*args, **kwargs):
                # Another discovery completes after connect's preflight, but
                # before it can acquire the consent publication lock. Discovery's
                # own writer takes that lock too, so only the first entry injects.
                nonlocal rediscovered
                if not rediscovered:
                    rediscovered = True
                    persist_native_discovery([], complete_scan=True)
                    (fresh,) = persist_native_discovery([source], complete_scan=True)
                    assert fresh.source_id != plan.source_id
                with real_guard(*args, **kwargs):
                    yield

            with patch.object(memory_consent, 'consent_write_guard', rediscover_then_guard):
                with pytest.raises(SourceConsentError, match='changed after the plan'):
                    apply_connect(plan)
            assert consent_state() == {}
            plan = plan_connect('codex')
        outcome = apply_connect(plan)

    assert outcome.reconciled is True
    assert outcome.lifecycle == 'current'
    assert consent_state()['imported:codex']['last_indexed_at']
    assert consent_state()['imported:codex']['source_id'] == read_native_discovery()[0].source_id
    store = MemoryStore(config)
    try:
        records = store.list_records(include_inactive=True)
    finally:
        store.close()
    assert len(records) == 1
    assert records[0].content.endswith(
        'Connected through the shared consent and import transaction.'
    )


def test_connect_names_an_item_too_large_to_mirror_and_still_completes(
    tmp_path,
    monkeypatch,
    canonical_store_authority,
    offline_passage_geometry,
):
    from daecore.memory.native_import import SkippedItem
    from daecore.sync.discovery import persist_native_discovery
    from daecore.sync.reattach import import_native_sources
    from tests._helpers.native_import import _config

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    (source.path / 'memory_summary.md').write_text('A summary that fits.', encoding='utf-8')
    persist_native_discovery([source], complete_scan=True)
    skipped = SkippedItem(source.path / 'MEMORY.md', 'over the 16777216-byte limit for one file')
    config = _config(tmp_path)

    def import_with_a_skip(_config, sources):
        report = import_native_sources(config, sources)
        report.skipped.append(skipped)
        return report

    with patch(
        'daecore.sync.reattach.import_native_sources',
        side_effect=import_with_a_skip,
    ):
        outcome = apply_connect(plan_connect('codex'))

    assert (outcome.reconciled, outcome.lifecycle) == (True, 'current')
    assert outcome.detail == f'consented and mirrored; skipped {skipped}'


def test_disconnect_waits_for_an_inflight_source_transition_then_revalidates(
    tmp_path,
    monkeypatch,
):
    from daecore.memory.consent import record_import_complete, source_transition_guard

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    assert record_import_complete([source], imported_count=0) is True
    with patch(_MIRROR_IDS, return_value=()):
        plan = plan_disconnect('codex')

    transition_entered = threading.Event()
    release_transition = threading.Event()
    disconnect_started = threading.Event()

    def advance_source():
        with source_transition_guard(plan.source_id):
            transition_entered.set()
            assert release_transition.wait(timeout=5)
            assert record_import_complete([source], imported_count=1) is True

    def disconnect():
        disconnect_started.set()
        return apply_disconnect(plan)

    with (
        patch(_MIRROR_IDS, return_value=()),
        patch(_REMOVE_MIRROR) as delete_mirror,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        advancing = pool.submit(copy_context().run, advance_source)
        assert transition_entered.wait(timeout=5)
        disconnecting = pool.submit(copy_context().run, disconnect)
        assert disconnect_started.wait(timeout=5)
        with pytest.raises(FutureTimeoutError):
            disconnecting.result(timeout=0.1)
        release_transition.set()
        advancing.result(timeout=5)
        with pytest.raises(SourceConsentError, match='changed after the plan'):
            disconnecting.result(timeout=5)

    delete_mirror.assert_not_called()
    assert consent_state()['imported:codex']['enabled'] is True


def test_different_native_sources_do_not_share_one_process_lock(
    tmp_path,
    monkeypatch,
):
    from daecore.memory.consent import source_transition_guard

    _wire_home(tmp_path, monkeypatch)
    first_entered = threading.Event()
    second_entered = threading.Event()
    release = threading.Event()

    def hold(source_id, entered):
        with source_transition_guard(source_id):
            entered.set()
            assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(hold, 'src_first', first_entered)
        second = pool.submit(hold, 'src_second', second_entered)
        assert first_entered.wait(timeout=5)
        assert second_entered.wait(timeout=5)
        release.set()
        first.result(timeout=5)
        second.result(timeout=5)


def test_connect_turns_discovery_integrity_failure_into_a_domain_refusal(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    from daecore.sync.discovery import persist_native_discovery

    persist_native_discovery(
        [source],
        complete_scan=True,
    )
    plan = plan_connect('codex')
    with patch(
        'daecore.memory.native_import.refresh_native_memory_source',
        side_effect=NativeConsentError('workspace source identities collide'),
    ):
        with pytest.raises(SourceConsentError, match='could not be refreshed'):
            apply_connect(plan)

    assert not (home / 'external_imports.json').exists()


def test_consent_and_discovery_cannot_publish_two_refs_for_one_source(
    tmp_path,
    monkeypatch,
):
    from daecore.daemon.sync_policy import SyncPolicy
    from daecore.memory.consent import LIFECYCLE_PENDING
    from daecore.sync.discovery import (
        discovery_path,
        persist_native_discovery,
        read_native_discovery,
    )
    from daecore.sync.snapshot import LIFECYCLE_INVALID, load_source_snapshot
    from daecore.workspace.identity import mint_workspace_source_ref

    _wire_home(tmp_path, monkeypatch)
    workspace_id = 'ws-zveyj3fxan6cedtwkp4ppksmay'
    source = SimpleNamespace(
        kind='claude-code',
        consent_key='imported:claude-code:C--workspace',
        workspace_id=workspace_id,
        path=tmp_path / 'claude' / 'memory',
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )
    source.path.mkdir(parents=True)
    grant_install_sources([source], names={workspace_id: 'old-name'})
    old_ref = consent_state()[source.consent_key]['source_ref']
    persist_native_discovery(
        [source],
        complete_scan=True,
        workspace_display={workspace_id: 'new-name'},
    )
    workspace = SimpleNamespace(
        workspace_id=workspace_id,
        source_ref=mint_workspace_source_ref('new-name', workspace_id),
        display_name='new-name',
        root_path=str(tmp_path / 'workspace'),
        disabled=False, availability="available",
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=(workspace,)),
    )

    def snapshot_records():
        with (
            patch(
                'daecore.sync.snapshot.read_sync_policy',
                return_value=SyncPolicy(automatic=False, source='operator'),
            ),
            patch(
                'daecore.daemon.status.build_snapshot',
                return_value={'alive': False, 'live_updates': {}},
            ),
        ):
            snapshot = load_source_snapshot()
        assert snapshot.error is None
        return snapshot.sources

    native = next(record for record in snapshot_records() if record.kind == 'native')
    assert native.lifecycle == LIFECYCLE_PENDING
    assert native.source_ref == old_ref
    assert native.source_id == consent_state()[source.consent_key]['source_id']
    assert plan_connect(old_ref).source_id == native.source_id

    # A real disagreement is never resolved by adopting the scan's identity: consent's stands, and the next scan
    # names it again.
    consented = consent_state()[source.consent_key]['source_id']
    payload = json.loads(discovery_path().read_text(encoding='utf-8'))
    payload['sources'][0]['source_id'] = 'src_' + '0' * 32
    discovery_path().write_text(json.dumps(payload), encoding='utf-8')
    native = next(record for record in snapshot_records() if record.kind == 'native')
    assert native.lifecycle == LIFECYCLE_INVALID
    assert native.repair == 'daecore doctor'
    with pytest.raises(SourceConsentError, match='conflicting persisted identities'):
        plan_connect(old_ref)
    persist_native_discovery([source], complete_scan=True)
    assert read_native_discovery()[0].source_id == consented
    assert plan_connect(old_ref).source_id == consented


def test_incomplete_source_scan_is_not_reported_as_already_current(
    tmp_path, monkeypatch,
):
    from daecore.sync.consent import plan_connect
    from daecore.sync.discovery import persist_native_discovery

    _wire_home(tmp_path, monkeypatch)
    source = _source(tmp_path)
    grant_install_sources([source])
    assert record_import_complete([source], imported_count=0) is True
    incomplete_fields = {**vars(source), 'scan_complete': False}
    incomplete = SimpleNamespace(**incomplete_fields)
    persist_native_discovery(
        [incomplete],
        complete_scan=True,
    )

    assert plan_connect('codex').already_current is False


def test_corrupt_consent_cannot_be_replaced_by_a_single_source_write(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    ledger = home / 'external_imports.json'
    ledger.parent.mkdir(parents=True)
    original = b'{not-json\n'
    ledger.write_bytes(original)

    with pytest.raises(NativeConsentError, match='unreadable'):
        grant_install_sources([_source(tmp_path)])

    assert ledger.read_bytes() == original
    with pytest.raises(SourceConsentError, match='source state is unavailable'):
        plan_disconnect('codex')


@pytest.mark.parametrize(
    ('field', 'value', 'message'),
    [
        ('source_id', 'src_wrong', 'source identity'),
        ('source_ref', 'other', 'source reference'),
        ('source_paths', [], 'source paths'),
        ('source_segments', {}, 'source segments'),
        ('lifecycle', 'mystery', 'lifecycle'),
        ('enabled', 1, 'enabled'),
        ('updated_at', '', 'updated_at'),
        ('unexpected', True, 'unsupported field'),
    ],
)
def test_current_consent_schema_refuses_malformed_rows(
    tmp_path,
    monkeypatch,
    field,
    value,
    message,
):
    home = _wire_home(tmp_path, monkeypatch)
    grant_install_sources([_source(tmp_path)])
    ledger = home / 'external_imports.json'
    payload = json.loads(ledger.read_text(encoding='utf-8'))
    payload['sources'][0][field] = value
    ledger.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeConsentError, match=message):
        consent_state()


def test_current_consent_schema_rejects_unknown_document_fields(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    grant_install_sources([_source(tmp_path)])
    ledger = home / 'external_imports.json'
    payload = json.loads(ledger.read_text(encoding='utf-8'))
    payload['future_field'] = True
    ledger.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeConsentError, match='current document schema'):
        consent_state()


def test_current_consent_schema_requires_the_complete_identity_shape(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    grant_install_sources([_source(tmp_path)])
    ledger = home / 'external_imports.json'
    payload = json.loads(ledger.read_text(encoding='utf-8'))
    payload['sources'][0].pop('workspace_id')
    ledger.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeConsentError, match='missing field.*workspace_id'):
        consent_state()


def test_current_consent_requires_a_completed_mirror_receipt(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    grant_install_sources([_source(tmp_path)])
    ledger = home / 'external_imports.json'
    payload = json.loads(ledger.read_text(encoding='utf-8'))
    payload['sources'][0]['lifecycle'] = 'current'
    ledger.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeConsentError, match='completed mirror receipt'):
        consent_state()


@pytest.mark.skipif(sys.platform.startswith('linux'), reason='names that differ only by letter case are different files on Linux')
def test_current_consent_schema_rejects_case_aliases_for_one_source_path(
    tmp_path,
    monkeypatch,
):
    home = _wire_home(tmp_path, monkeypatch)
    grant_install_sources([_source(tmp_path)])
    ledger = home / 'external_imports.json'
    payload = json.loads(ledger.read_text(encoding='utf-8'))
    row = payload['sources'][0]
    original = row['source_paths'][0]
    alias = original.swapcase()
    assert alias != original
    row['source_paths'].append(alias)
    row['source_segments'][alias] = ''
    ledger.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(NativeConsentError, match='alias the same location'):
        consent_state()


def test_an_unsupported_consent_schema_is_refused_and_the_file_is_left_alone(
    tmp_path, monkeypatch,
):
    """Older identity semantics and unknown future layouts refuse without rewriting."""
    home = _wire_home(tmp_path, monkeypatch)
    ledger = home / 'external_imports.json'
    ledger.parent.mkdir(parents=True, exist_ok=True)
    for stamp in (1, 2, 4):
        payload = json.dumps({'schema_version': stamp, 'sources': []})
        ledger.write_text(payload, encoding='utf-8')

        with pytest.raises(NativeConsentError, match=f'unsupported schema {stamp}'):
            consent_state()

        assert ledger.read_text(encoding='utf-8') == payload
