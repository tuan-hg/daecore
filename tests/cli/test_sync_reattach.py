"""A reconnected agent-memory source gets back the identity its kept memory carries.

An uninstall that keeps memory keeps the store but not the consent and discovery
files that name each source's identity, so connecting the source again mints a
new one, while every kept memory, and every citation of it, names the old one.
"""
from __future__ import annotations

import json

import pytest

from daecore.memory.consent import consent_state, imported_record_is_eligible
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.memory.store import MemoryStore
from daecore.sync.discovery import persist_native_discovery, read_native_discovery
from daecore.sync.reattach import import_native_sources
from daecore.workspace.scope import command_argument
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import _config, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')

KEY = f'imported:{SOURCE_CLAUDE}:C--proj'


def _memory_folder(fake_home):
    folder = fake_home / '.claude' / 'projects' / 'C--proj' / 'memory'
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _connect(fake_home):
    """Approve every folder found, as setup does: record discovery, then grant consent."""
    from daecore.sync.consent import grant_install_sources

    sources = discover_native_memory_sources(fake_home)
    persist_native_discovery(sources, complete_scan=True)
    grant_install_sources(sources)
    return sources


def _uninstall_keeping_memory():
    from daecore.paths import home
    from daecore.setup.uninstall_home import reduce_home_to_bundle

    reduce_home_to_bundle(home())


def _records(cfg):
    store = MemoryStore(cfg)
    try:
        return store.list_records(include_inactive=True)
    finally:
        store.close()


def _reattached(tmp_path, monkeypatch):
    """A folder mirrored and given a note, uninstalled keeping memory, then connected and synced again."""
    from daecore.memory.annotation_writes import annotate_record

    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.\n\n## Two\n\nAnother rule.',
                                                             encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    store = MemoryStore(cfg)
    try:
        noted = store.list_records(include_inactive=True)[0].id
        annotate_record(store, noted, content='checked against the field report',
                        expected_revisions=reviewed_revisions(store, noted))
    finally:
        store.close()
    kept = dict(consent_state()[KEY])
    before = {record.id: record.incarnation_id for record in _records(cfg)}
    _uninstall_keeping_memory()
    sources = _connect(fake_home)
    assert consent_state()[KEY]['source_id'] != kept['source_id']
    report = import_native_sources(cfg, sources)
    return cfg, sources, kept, before, noted, report


def test_a_source_connected_again_after_a_keep_memory_uninstall_gets_its_kept_memory_back(tmp_path, monkeypatch):
    from daecore.memory.records.annotations import active_annotations

    cfg, sources, kept, before, noted, report = _reattached(tmp_path, monkeypatch)

    assert report.errors == []
    entry = consent_state()[KEY]
    assert (entry['source_id'], entry['source_ref']) == (kept['source_id'], kept['source_ref'])
    [row] = [row for row in read_native_discovery() if row.consent_key == KEY]
    assert (row.source_id, row.source_ref) == (kept['source_id'], kept['source_ref'])
    store = MemoryStore(cfg)
    try:
        records = store.list_records(include_inactive=True)
        assert {record.id: record.incarnation_id for record in records} == before
        assert all(imported_record_is_eligible(record) for record in records)
        # A citation of a kept memory names its file by the identity it was written under.
        assert {store.database.read_file_place(record.id).source_id for record in records} == {kept['source_id']}
        assert active_annotations(store.get(noted))[0]['content'] == 'checked against the field report'
    finally:
        store.close()
    again = import_native_sources(cfg, sources)
    assert (again.records_imported, again.records_updated, again.errors) == (0, 0, [])


def test_disconnecting_a_reattached_source_removes_its_kept_memory(tmp_path, monkeypatch):
    from daecore.sync.consent import apply_disconnect, plan_disconnect

    cfg, _sources, kept, _before, _noted, _report = _reattached(tmp_path, monkeypatch)

    apply_disconnect(plan_disconnect(kept['source_ref']))

    assert _records(cfg) == []


def test_an_installation_stuck_under_0_3_1_keeps_what_it_wrote_since_reconnecting(tmp_path, monkeypatch):
    """0.3.1 wrote a file added, or wholly rewritten, after reconnecting under the new identity before every sync
    failed. That memory moves to the kept identity, and a file both identities hold keeps its later version."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(fake_home)
    (folder / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    (folder / 'feedback_c.md').write_text('A rule as first written.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    kept = consent_state()[KEY]['source_id']
    [first_c] = [record.id for record in _records(cfg) if record.content == 'A rule as first written.']
    _uninstall_keeping_memory()
    _connect(fake_home)
    (folder / 'feedback_b.md').write_text('A rule written after reconnecting.', encoding='utf-8')
    (folder / 'feedback_c.md').write_text('The same rule, rewritten after reconnecting.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)
    with pytest.raises(ValueError, match='different source identity'):
        import_native_memory_sources(cfg, sources)  # Every sync 0.3.1 ran.
    [written_since] = [record.id for record in _records(cfg) if record.metadata['_daecore_source_id'] != kept
                       and record.content == 'A rule written after reconnecting.']

    report = import_native_sources(cfg, sources)

    assert report.errors == []
    assert consent_state()[KEY]['source_id'] == kept
    store = MemoryStore(cfg)
    try:
        assert store.database.imported_file_keys() == [
            (kept, 'feedback_a.md'), (kept, 'feedback_b.md'), (kept, 'feedback_c.md')]
        moved = store.get(written_since)
        assert moved.metadata['_daecore_source_id'] == kept and imported_record_is_eligible(moved)
        rewritten = store.database.read_imported_file(kept, 'feedback_c.md')
        [member] = rewritten.members
        assert store.get(member.record_id).content == 'The same rule, rewritten after reconnecting.'
        assert first_c in rewritten.awaiting
    finally:
        store.close()


def _two_earlier_identities(tmp_path, monkeypatch):
    """A folder kept through two keep-memory uninstalls under 0.3.1, connected again beside a Codex folder."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(fake_home)
    (folder / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    _uninstall_keeping_memory()
    _connect(fake_home)
    (folder / 'feedback_b.md').write_text('A rule written after reconnecting.', encoding='utf-8')
    with pytest.raises(ValueError, match='different source identity'):
        import_native_memory_sources(cfg, discover_native_memory_sources(fake_home))
    _uninstall_keeping_memory()
    codex = fake_home / '.codex' / 'memories'
    codex.mkdir(parents=True)
    (codex / 'MEMORY.md').write_text('A Codex rule.', encoding='utf-8')
    return cfg, _connect(fake_home)


def test_kept_memory_with_several_earlier_identities_stays_hidden_while_other_sources_sync(tmp_path, monkeypatch):
    cfg, sources = _two_earlier_identities(tmp_path, monkeypatch)
    held = {record.id: record.metadata['_daecore_source_id'] for record in _records(cfg)}
    ref = consent_state()[KEY]['source_ref']

    report = import_native_sources(cfg, sources)

    [error] = report.errors
    assert error.startswith(f'{ref}: the agent memory kept from earlier installs carries 2 source identities')
    assert f'`daecore sync disconnect {command_argument(ref)}`' in error
    # Importing again finds the same memory: only the user's choice clears it.
    assert not report.retry_helps
    records = _records(cfg)
    claude = [record for record in records if record.metadata['_daecore_source_consent_key'] == KEY]
    assert {record.id: record.metadata['_daecore_source_id'] for record in claude} == held
    assert not any(imported_record_is_eligible(record) for record in claude)
    [codex_record] = [record for record in records if record.content == 'A Codex rule.']
    assert imported_record_is_eligible(codex_record)


def test_connecting_again_offers_no_retry_for_kept_memory_only_the_user_can_sort_out(tmp_path, monkeypatch):
    """Several earlier identities wait for the user's choice, so a connect that meets them says so and does
    not name itself as the repair."""
    from daecore.sync.consent import apply_connect, plan_connect

    cfg, _sources = _two_earlier_identities(tmp_path, monkeypatch)
    monkeypatch.setattr('daecore.config.load_config', lambda: cfg)

    outcome = apply_connect(plan_connect(consent_state()[KEY]['source_ref']))

    assert (outcome.reconciled, outcome.retry_helps) == (False, False)
    [error] = outcome.errors
    assert 'carries 2 source identities' in error and '`daecore sync disconnect' in error


def test_the_repair_named_for_several_earlier_identities_mirrors_the_folder_afresh(tmp_path, monkeypatch):
    from daecore.sync.consent import apply_connect, apply_disconnect, plan_connect, plan_disconnect

    cfg, sources = _two_earlier_identities(tmp_path, monkeypatch)
    monkeypatch.setattr('daecore.config.load_config', lambda: cfg)
    ref = consent_state()[KEY]['source_ref']
    [refusal] = import_native_sources(cfg, sources).errors
    assert 'kept from earlier installs carries 2 source identities' in refusal

    apply_disconnect(plan_disconnect(ref))
    outcome = apply_connect(plan_connect(ref))

    assert (outcome.reconciled, outcome.errors) == (True, [])
    current = consent_state()[KEY]['source_id']
    claude = [record for record in _records(cfg) if record.metadata['_daecore_source_consent_key'] == KEY]
    assert sorted(record.content for record in claude) == ['A rule written after reconnecting.', 'A stable rule.']
    assert all(record.metadata['_daecore_source_id'] == current for record in claude)
    assert all(imported_record_is_eligible(record) for record in claude)
    store = MemoryStore(cfg)
    try:
        assert [key for key in store.database.imported_file_keys() if key[1].startswith('feedback_')] == [
            (current, 'feedback_a.md'), (current, 'feedback_b.md')]
    finally:
        store.close()
    assert import_native_sources(cfg, sources).errors == []


def test_a_source_that_cannot_take_back_its_identity_leaves_the_others_to_sync(tmp_path, monkeypatch):
    from daecore.memory import native_import

    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    kept = consent_state()[KEY]['source_id']
    _uninstall_keeping_memory()
    codex = fake_home / '.codex' / 'memories'
    codex.mkdir(parents=True)
    (codex / 'MEMORY.md').write_text('A Codex rule.', encoding='utf-8')
    sources = _connect(fake_home)
    ref = consent_state()[KEY]['source_ref']

    def disk_full(*_args):
        raise OSError('disk full')

    with monkeypatch.context() as failing:
        failing.setattr(native_import, 'move_native_source', disk_full)
        report = import_native_sources(cfg, sources)

    assert report.errors == [f'{ref}: its kept agent memory could not take back its identity: disk full']
    assert report.retry_helps
    assert consent_state()[KEY]['source_id'] != kept
    records = _records(cfg)
    [codex_record] = [record for record in records if record.content == 'A Codex rule.']
    assert imported_record_is_eligible(codex_record)
    claude = [record for record in records if record.metadata['_daecore_source_consent_key'] == KEY]
    assert claude and not any(imported_record_is_eligible(record) for record in claude)
    # The next import takes the identity back.
    assert import_native_sources(cfg, sources).errors == []
    assert consent_state()[KEY]['source_id'] == kept
    assert all(imported_record_is_eligible(record) for record in _records(cfg))


def test_a_source_left_unticked_after_reinstalling_keeps_its_memory_hidden(tmp_path, monkeypatch):
    from daecore.sync.consent import decline_install_sources

    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    kept = consent_state()[KEY]['source_id']
    _uninstall_keeping_memory()
    sources = discover_native_memory_sources(fake_home)
    persist_native_discovery(sources, complete_scan=True)
    decline_install_sources(sources)

    import_native_sources(cfg, sources)

    assert consent_state()[KEY]['source_id'] != kept
    assert not any(imported_record_is_eligible(record) for record in _records(cfg))


def test_a_scan_restores_the_identity_consent_names_after_an_interrupted_reattachment(tmp_path, monkeypatch):
    """Consent changes first. Were the process to stop before discovery followed, the next scan names consent's
    identity instead of refusing every later scan."""
    from daecore.sync.discovery import discovery_path

    _cfg, sources, kept, _before, _noted, _report = _reattached(tmp_path, monkeypatch)
    payload = json.loads(discovery_path().read_text(encoding='utf-8'))
    [row] = [row for row in payload['sources'] if row['consent_key'] == KEY]
    row['source_id'], row['source_ref'] = 'src_' + 'ab' * 16, 'claude:unregistered@abababab'
    discovery_path().write_text(json.dumps(payload), encoding='utf-8')

    persist_native_discovery(sources, complete_scan=True)

    [row] = [row for row in read_native_discovery() if row.consent_key == KEY]
    assert (row.source_id, row.source_ref) == (kept['source_id'], kept['source_ref'])


def test_kept_memory_from_a_folder_left_unconnected_stays_hidden(tmp_path, monkeypatch):
    """A registered workspace kept its root and a nested project as one source. The registry goes with the
    uninstall, so connecting the root again alone must not show the nested folder's memory."""
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.native_import import _claude_project_dir_name
    from tests._helpers.workspace_registry import register_workspace

    fake_home = _wire_home(monkeypatch, tmp_path)
    workspace = tmp_path / 'workspace'
    (workspace / 'docs').mkdir(parents=True)
    register_workspace(WorkspaceEntry(workspace_id='ws-test', display_name='test', root_path=str(workspace)))
    for root, body in ((workspace, 'Back up before deployment.'),
                       (workspace / 'docs', 'Verify recovery before releasing.')):
        native = fake_home / '.claude' / 'projects' / _claude_project_dir_name(root) / 'memory'
        native.mkdir(parents=True)
        (native / 'feedback_rules.md').write_text(body, encoding='utf-8')
    cfg = _config(tmp_path)
    grouped = _connect(fake_home)
    [key] = {source.consent_key for source in grouped}
    import_native_sources(cfg, grouped)
    _uninstall_keeping_memory()
    sources = discover_native_memory_sources(fake_home)
    persist_native_discovery(sources, complete_scan=True)
    root = [source for source in sources if source.consent_key == key]
    assert len(sources) == 2 and len(root) == 1
    from daecore.sync.consent import grant_install_sources

    grant_install_sources(root)

    [error] = import_native_sources(cfg, root).errors
    assert 'outside the folders this connection includes' in error and '`daecore add`' in error
    kept = [record for record in _records(cfg) if record.metadata['_daecore_source_consent_key'] == key]
    assert {record.content for record in kept} >= {'Verify recovery before releasing.'}
    assert not any(imported_record_is_eligible(record) for record in kept)


def test_kept_memory_with_a_held_memory_under_another_identity_stays_hidden(tmp_path, monkeypatch):
    """A memory held for repair keeps the identity it has and would name a second one once released, so
    the source takes nothing back while it is held."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(fake_home)
    (folder / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    _uninstall_keeping_memory()
    _connect(fake_home)
    current = consent_state()[KEY]['source_id']
    (folder / 'feedback_b.md').write_text('A rule written after reconnecting.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)
    with pytest.raises(ValueError, match='different source identity'):
        import_native_memory_sources(cfg, sources)
    store = MemoryStore(cfg)
    try:
        [held] = [record.id for record in store.list_records(include_inactive=True)
                  if record.metadata['_daecore_source_id'] == current]
        conn = store.database._connection()
        raw = conn.execute('SELECT payload FROM records WHERE id=?', (held,)).fetchone()[0]
        with store._locked(), conn:
            conn.execute('UPDATE records SET payload=? WHERE id=?',
                         (json.dumps({**json.loads(raw), 'created_at': 'not a time'}), held))
        assert store.get(held) is None  # Reading the damaged bytes holds them.
    finally:
        store.close()

    [error] = import_native_sources(cfg, sources).errors

    assert 'held' in error and consent_state()[KEY]['source_id'] == current
    store = MemoryStore(cfg)
    try:
        assert {key[0] for key in store.database.imported_file_keys() if key[1] == 'feedback_b.md'} == {current}
    finally:
        store.close()
    assert not any(imported_record_is_eligible(record) for record in _records(cfg))


def test_kept_memory_with_a_held_memory_of_its_own_stays_hidden(tmp_path, monkeypatch):
    """A held memory cannot be read to check which folder it came from, so the source takes nothing back while
    one of its kept memories is held: once released, it could show a folder the user did not approve again."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(fake_home)
    (folder / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    (folder / 'feedback_b.md').write_text('Another stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    import_native_sources(cfg, _connect(fake_home))
    _uninstall_keeping_memory()
    _connect(fake_home)
    current = consent_state()[KEY]['source_id']
    store = MemoryStore(cfg)
    try:
        # One kept memory stays readable, so the source has an identity to take back; the other is held.
        held, readable = sorted(record.id for record in store.list_records(include_inactive=True))
        assert store.get(held).metadata['_daecore_source_id'] == store.get(readable).metadata['_daecore_source_id']
        assert store.get(held).metadata['_daecore_source_id'] != current
        conn = store.database._connection()
        raw = conn.execute('SELECT payload FROM records WHERE id=?', (held,)).fetchone()[0]
        with store._locked(), conn:
            conn.execute('UPDATE records SET payload=? WHERE id=?',
                         (json.dumps({**json.loads(raw), 'created_at': 'not a time'}), held))
        assert store.get(held) is None  # Reading the damaged bytes holds them.
    finally:
        store.close()

    [error] = import_native_sources(cfg, discover_native_memory_sources(fake_home)).errors

    assert 'held' in error and consent_state()[KEY]['source_id'] == current


def test_a_connect_whose_import_fails_after_reattaching_names_the_source_as_it_is_now(tmp_path, monkeypatch):
    """The repair a failed connect prints must name the source as consent now names it."""
    from unittest.mock import Mock

    from daecore.sync.consent import apply_connect, plan_connect

    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: cfg)
    import_native_sources(cfg, _connect(fake_home))
    kept = dict(consent_state()[KEY])
    _uninstall_keeping_memory()
    persist_native_discovery(discover_native_memory_sources(fake_home), complete_scan=True)
    [row] = [row for row in read_native_discovery() if row.consent_key == KEY]
    assert row.source_ref != kept['source_ref']
    monkeypatch.setattr('daecore.memory.native_import.import_native_memory_sources',
                        Mock(side_effect=OSError('the folder could not be read')))

    outcome = apply_connect(plan_connect(row.source_ref))

    assert not outcome.reconciled
    assert (outcome.plan.source_id, outcome.plan.source_ref) == (kept['source_id'], kept['source_ref'])


def test_a_scan_row_keeps_the_workspace_its_connection_is_named_by(tmp_path, monkeypatch):
    """A row whose name belongs to another workspace could not be read back."""
    from daecore.memory.consent import consent_write_guard, save_consent_entries
    from daecore.workspace.identity import short_suffix

    _cfg, sources, _kept, _before, _noted, _report = _reattached(tmp_path, monkeypatch)
    name = f'claude:proj@{short_suffix("ws-gone")}'
    with consent_write_guard():
        entries = consent_state()
        entries[KEY] = {**entries[KEY], 'workspace_id': 'ws-gone', 'source_ref': name}
        save_consent_entries(entries)

    persist_native_discovery(sources, complete_scan=True)

    [row] = [row for row in read_native_discovery() if row.consent_key == KEY]
    assert (row.source_ref, row.workspace_id) == (name, 'ws-gone')


def test_a_source_nobody_decided_about_is_named_for_its_present_workspace(tmp_path, monkeypatch):
    from dataclasses import replace

    fake_home = _wire_home(monkeypatch, tmp_path)
    (_memory_folder(fake_home) / 'feedback_a.md').write_text('A stable rule.', encoding='utf-8')
    [source] = discover_native_memory_sources(fake_home)
    names = {'ws-oldaaaaaaa': 'old', 'ws-newbbbbbbb': 'new'}

    rows = [
        persist_native_discovery([replace(source, workspace_id=workspace_id)], complete_scan=True,
                                 workspace_display=names)[0]
        for workspace_id in (*names, None)
    ]

    assert len({row.source_id for row in rows}) == 1
    assert [row.source_ref.partition('@')[0] for row in rows] == ['claude:old', 'claude:new', 'claude:unregistered']
    assert read_native_discovery() == (rows[-1],)
