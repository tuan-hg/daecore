"""Native-import reconciliation, consent, and visibility boundary tests."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.memory import consent as memory_consent
from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.consent import (
    CONSENT_SCHEMA_VERSION,
    NativeConsentError,
    consent_state,
)
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.native_import import (
    SkippedItem,
    discover_native_memory_sources,
    import_native_memory_sources,
    native_mirror_record_ids,
    refresh_native_memory_source,
    remove_native_mirror,
    select_consented_native_memory_sources,
)
from daecore.memory.native_providers import SOURCE_CLAUDE, SOURCE_CODEX
from daecore.memory.store import MemoryStore
from daecore.sync.consent import connect_registered_workspaces
from daecore.workspace.filesystem import RootObservation
from daecore.workspace.registry import load_registry
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import (
    _claude_project_dir_name,
    _config,
    _grant_consent,
    _parse_every_chunk_as,
    _reconciliation,
    _revoke_consent,
    _select_consented_sources,
    _wire_home,
)
from tests._helpers.read_facts import observed_facts

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_parser_amplified_input_is_split_below_the_ceiling(tmp_path, monkeypatch):
    # The intake gate admits by file size. The parser must count its title frame
    # before splitting so a large title produces bounded deterministic records
    # instead of oversized records or silent truncation.
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        '# ' + ('T' * 200000) + '\n\n## Body\n\nshort body line\n',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)

    report = import_native_memory_sources(cfg, [source])

    records = MemoryStore(cfg).list_records(include_inactive=True)
    assert len(records) > 1
    assert report.records_imported == len(records)
    assert all(
        len(record.content.encode('utf-8')) <= MAX_MEMORY_CONTENT_BYTES
        for record in records
    )
    assert report.skipped == []
    assert sum(len(record.content) for record in records) >= 200000

    # Repeated sync must recognize the same bounded parser identities.
    again = import_native_memory_sources(cfg, [source])

    assert again.records_imported == 0
    assert again.records_updated == 0
    assert again.skipped == []
    assert again.records_withdrawn == 0
    assert again.records_pending_removal == 0
    assert len(MemoryStore(cfg).list_records(include_inactive=True)) == len(records)


def test_a_refused_chunk_preserves_the_last_verified_file_mirror(
    tmp_path,
    monkeypatch,
):
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    source_file = memory / 'MEMORY.md'
    source_file.write_text('Last verified native mirror.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    try:
        prior = store.list_records(include_inactive=True)[0]
    finally:
        store.close()
    _parse_every_chunk_as(monkeypatch, 'x' * (MAX_MEMORY_CONTENT_BYTES + 1))

    report = import_native_memory_sources(
        cfg,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(1),
    )

    store = MemoryStore(cfg)
    try:
        records = store.list_records(include_inactive=True)
    finally:
        store.close()
    [skipped] = report.skipped
    assert skipped.path == source_file.resolve() and skipped.reason.startswith('passage 1 ')
    assert report.records_withdrawn == 0
    assert [(record.id, record.is_current) for record in records] == [
        (prior.id, True)
    ]


def test_one_notes_parser_limit_preserves_its_mirror_and_imports_the_next_note(tmp_path, monkeypatch):
    from daecore import input_budget

    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    note = memory / 'MEMORY.md'
    note.write_text('The first saved version.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    assert import_native_memory_sources(config, [source]).records_imported == 1
    (memory / 'memory_summary.md').write_text('A healthy summary.', encoding='utf-8')
    note.write_text('Expanded note. ' * 2048, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 128 * 1024)

    report = import_native_memory_sources(config, discover_native_memory_sources(fake_home))
    # A limit of the file itself is skipped until the file changes; the note keeps its earlier version.
    assert report.errors == []
    [skipped] = report.skipped
    assert skipped.path == note.resolve() and skipped.reason.startswith('parser allocation limit exceeded')
    assert report.records_imported == 1 and report.records_withdrawn == 0
    with closing(MemoryStore(config)) as store:
        assert {r.content.strip() for r in store.list_records()} == {'The first saved version.', 'A healthy summary.'}


def test_a_note_grown_past_the_file_limit_is_named_and_its_source_completes(tmp_path, monkeypatch):
    import os

    from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES as limit

    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    grown = memory / 'MEMORY.md'
    grown.write_text('A note that grew after discovery listed it.', encoding='utf-8')
    grown = grown.resolve()
    (memory / 'memory_summary.md').write_text('A summary that fits.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    assert consent_state()[source.consent_key]['lifecycle'] == 'pending'
    # The note outgrows the limit between discovery and import.
    grown.write_bytes(b'x' * (limit + 4096))
    consumed = []
    open_file = os.fdopen
    expected_identity = (grown.stat().st_dev, grown.stat().st_ino)

    class Counted:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.handle.close()

        def read(self, size=-1):
            data = self.handle.read(size)
            consumed.append(len(data))
            return data

    def counted(fd, *args, **kwargs):
        info = os.fstat(fd)
        handle = open_file(fd, *args, **kwargs)
        return Counted(handle) if (info.st_dev, info.st_ino) == expected_identity else handle

    monkeypatch.setattr(os, 'fdopen', counted)

    report = import_native_memory_sources(_config(tmp_path), [source])

    assert report.skipped == [SkippedItem(grown, f'over the {limit}-byte limit for one file')]
    assert report.errors == [] and report.records_imported == 1
    assert consumed == []  # Reject its opened size before allocating its content.
    assert consent_state()[source.consent_key]['lifecycle'] == 'current'


def test_readable_reconciles_require_two_distinct_epochs(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('Native memory that will be removed.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)

    first = import_native_memory_sources(
        cfg,
        [source],
        reconciliation=_reconciliation(0),
    )
    source_file.unlink()
    missing = discover_native_memory_sources(fake_home, include_empty=True)[0]
    first_miss = import_native_memory_sources(
        cfg,
        [missing],
        reconciliation=_reconciliation(1),
    )
    retry = import_native_memory_sources(
        cfg,
        [missing],
        reconciliation=_reconciliation(1),
    )
    second_miss = import_native_memory_sources(
        cfg,
        [missing],
        reconciliation=_reconciliation(2),
    )

    store = MemoryStore(cfg)
    records = store.list_records(include_inactive=True)
    states = store._database.read_mirror_presence_states()
    assert first.records_imported == 1
    assert first_miss.records_pending_removal == 1
    assert first_miss.pending_removal_sources == {missing.path}
    assert first_miss.records_withdrawn == 0
    assert retry.records_pending_removal == 1
    assert retry.records_withdrawn == 0
    assert second_miss.records_withdrawn == 1
    assert second_miss.pending_removal_sources == set()
    # The confirmed removal leaves nothing: neither the record nor its absence evidence.
    assert records == [] and states == {}


def test_an_unreadable_epoch_neither_confirms_nor_resets_a_pending_removal(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('Native memory behind an unreliable mount.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source], reconciliation=_reconciliation(0))

    source_file.unlink()
    first_miss = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(1),
    )
    codex_memory.rmdir()
    monkeypatch.setattr(
        'daecore.workspace.probes.probe_workspaces',
        lambda entries, **_options: {
            entry.workspace_id: RootObservation('inaccessible', entry.root_path) for entry in entries
        },
    )
    unavailable = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(2),
    )
    codex_memory.mkdir()
    second_miss = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(3),
    )

    store = MemoryStore(cfg)
    try:
        records = store.list_records(include_inactive=True)
        states = store.database.read_mirror_presence_states()
    finally:
        store.close()
    assert first_miss.records_pending_removal == 1
    assert unavailable.transient_unavailable_sources == 1
    assert unavailable.records_withdrawn == 0
    assert second_miss.records_withdrawn == 1
    assert records == [] and states == {}


def test_a_returning_file_resets_its_pending_removal(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('Native memory that briefly disappears.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source], reconciliation=_reconciliation(0))

    source_file.unlink()
    first_miss = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(1),
    )
    source_file.write_text('Native memory that briefly disappears.', encoding='utf-8')
    returned = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(2),
    )
    source_file.unlink()
    missing_again = import_native_memory_sources(
        cfg, [refresh_native_memory_source(source)], reconciliation=_reconciliation(3),
    )

    store = MemoryStore(cfg)
    try:
        records = store.list_records(include_inactive=True)
        states = store.database.read_mirror_presence_states()
    finally:
        store.close()
    assert first_miss.records_pending_removal == 1
    assert returned.records_withdrawn == 0
    # Without the reset this would be the second readable miss, and withdraw.
    assert missing_again.records_pending_removal == 1
    assert missing_again.records_withdrawn == 0
    assert [record.is_current for record in records] == [True]
    assert states[records[0].id].missing_readable_epochs == 1


def test_positive_file_removal_deletes_notes_and_restoration_starts_without_them(
    tmp_path,
    monkeypatch,
):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.annotations import active_annotations

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('Native memory that can reappear.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)

    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    record = store.list_records(include_inactive=True)[0]
    annotate_record(
        store,
        record.id,
        content='operator verified this note',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    source_file.unlink()
    missing = discover_native_memory_sources(fake_home, include_empty=True)[0]
    withdrawn = import_native_memory_sources(
        cfg,
        [missing],
        reconciliation=_reconciliation(
            1,
            positive_removed_paths=(source_file,),
        ),
    )
    source_file.write_text('Native memory that can reappear.', encoding='utf-8')
    restored = import_native_memory_sources(
        cfg,
        [discover_native_memory_sources(fake_home)[0]],
        reconciliation=_reconciliation(2),
    )

    records = MemoryStore(cfg).list_records(include_inactive=True)
    assert withdrawn.records_withdrawn == 1
    assert restored.records_imported == 1
    assert restored.records_updated == 0
    assert restored.skipped_unchanged == 0
    # The same words in the same file are the same identity, imported anew:
    # the note, events and absence evidence of the deleted record do not return.
    current, = records
    assert current.id == record.id and current.is_current
    assert current.incarnation_id != record.incarnation_id
    assert active_annotations(current) == []
    store = MemoryStore(cfg)
    try:
        assert [event.reason for event in store.subject_events_for_record(current.id)] == [
            'native external memory imported']
        assert store.database.read_mirror_presence_states() == {}
    finally:
        store.close()


def test_a_missing_source_directory_waits_and_preserves_annotations(
    tmp_path,
    monkeypatch,
):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.annotations import active_annotations

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('Native memory from a removable source.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)

    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    record = store.list_records(include_inactive=True)[0]
    annotate_record(
        store,
        record.id,
        content='used while implementing the mirror safety contract',
        expected_revisions=reviewed_revisions(store, record.id),
    )
    source_file.unlink()
    codex_memory.rmdir()
    selected = _select_consented_sources(fake_home)
    report = import_native_memory_sources(cfg, selected)

    records = MemoryStore(cfg).list_records(include_inactive=True)
    states = MemoryStore(cfg)._database.read_mirror_presence_states()
    assert list(report.waiting_folders) == [codex_memory]
    assert report.transient_unavailable_sources == 0
    assert report.records_withdrawn == 0
    assert len(records) == 1
    assert records[0].is_current
    assert active_annotations(records[0])[0]['content'] == (
        'used while implementing the mirror safety contract'
    )
    assert states[records[0].id].transient_unavailable is True


def test_one_unreadable_file_does_not_block_another_files_withdrawal(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = fake_home / '.codex' / 'memories'
    memory.mkdir(parents=True)
    blocked = memory / 'memory_summary.md'
    removed = memory / 'MEMORY.md'
    blocked.write_text('Keep this mirror while the file is unreadable.', encoding='utf-8')
    removed.write_text('Withdraw this deleted mirror.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(
        cfg, [source], reconciliation=_reconciliation(1),
    )
    removed.unlink()
    original_stat = Path.stat

    def guarded_stat(path, *args, **kwargs):
        if path == blocked:
            raise OSError('access denied')
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'stat', guarded_stat)
    refreshed = discover_native_memory_sources(fake_home, include_empty=True)[0]
    report = import_native_memory_sources(
        cfg,
        [refreshed],
        reconciliation=_reconciliation(
            2,
            positive_removed_paths=(removed,),
        ),
    )

    records = MemoryStore(cfg).list_records(include_inactive=True)
    by_path = {
        Path(record.metadata['_daecore_source_path']).name: record
        for record in records
    }
    assert report.records_withdrawn == 1
    assert report.skipped == []
    assert len(report.errors) == 1
    assert set(by_path) == {'memory_summary.md'} and by_path['memory_summary.md'].is_current


def test_unreadable_directory_preserves_only_its_mirrored_subtree(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    workspace = tmp_path / 'workspace'
    memory = (
        fake_home / '.claude' / 'projects'
        / _claude_project_dir_name(workspace) / 'memory'
    )
    blocked_dir = memory / 'nested'
    blocked_dir.mkdir(parents=True)
    blocked = blocked_dir / 'user_blocked.md'
    removed = memory / 'project_removed.md'
    blocked.write_text('Preserve this inaccessible subtree.', encoding='utf-8')
    removed.write_text('Withdraw this confirmed deletion.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(
        cfg, [source], reconciliation=_reconciliation(1),
    )

    removed.unlink()
    refreshed = replace(
        source,
        files=(),
        scan_complete=False,
        withdrawal_safe=True,
        blocked_files=(blocked_dir.resolve(),),
    )
    report = import_native_memory_sources(
        cfg,
        [refreshed],
        reconciliation=_reconciliation(
            2,
            positive_removed_paths=(removed,),
        ),
    )

    records = MemoryStore(cfg).list_records(include_inactive=True)
    by_path = {
        Path(record.metadata['_daecore_source_path']).name: record
        for record in records
    }
    assert report.records_withdrawn == 1
    assert set(by_path) == {'user_blocked.md'} and by_path['user_blocked.md'].is_current


def _registered_claude_memory(fake_home, tmp_path, *, disabled=False):
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    project = tmp_path / 'sample-app'
    project.mkdir()
    register_workspace(WorkspaceEntry(
        workspace_id='ws-sample', display_name='sample-app', root_path=str(project),
        disabled=disabled,
    ))
    memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
    memory.mkdir(parents=True)
    return memory


def test_a_registered_workspaces_memory_connects_without_a_second_approval(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    scratch = fake_home / '.claude' / 'projects' / '-tmp-scratch' / 'memory'
    scratch.mkdir(parents=True)
    (scratch / 'feedback_other.md').write_text('An unregistered project.', encoding='utf-8')
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    (connected,) = connect_registered_workspaces(discovered, load_registry())

    state = consent_state()
    assert list(state) == [connected]
    assert state[connected]['enabled'] is True and state[connected]['workspace_id'] == 'ws-sample'
    selected = select_consented_native_memory_sources(
        discovered, state=state, include_all_consent=True,
    )
    report = import_native_memory_sources(_config(tmp_path), selected)
    assert report.records_imported == 1
    assert 'Use Decimal' in MemoryStore(_config(tmp_path)).list_records()[0].content


def test_a_disconnected_workspace_stays_disconnected(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    (source,) = discover_native_memory_sources(fake_home)
    _grant_consent(source)
    _revoke_consent(source)

    assert connect_registered_workspaces([source], load_registry()) == ()
    assert consent_state()[source.consent_key]['enabled'] is False


def test_folders_someone_refused_stay_out_when_their_parent_is_registered(tmp_path, monkeypatch):
    from daecore.sync.consent import decline_install_sources
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    fake_home = _wire_home(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    for name in ('one', 'two'):
        (repo / name).mkdir(parents=True)
        memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(repo / name) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'feedback_rules.md').write_text(f'Rules for {name}.', encoding='utf-8')
    decline_install_sources(discover_native_memory_sources(fake_home))
    assert len(consent_state()) == 2
    register_workspace(WorkspaceEntry(
        workspace_id='ws-repo', display_name='repo', root_path=str(repo),
    ))

    # Regrouping gives both folders one new key, which is not a new decision.
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert {source.workspace_id for source in discovered} == {'ws-repo'}
    assert connect_registered_workspaces(discovered, load_registry()) == ()
    assert len(consent_state()) == 2


@pytest.mark.parametrize('still_connected', [True, False])
def test_a_folder_another_source_lists_never_connects_by_itself(tmp_path, monkeypatch, still_connected):
    from daecore.sync.consent import decline_install_sources
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    fake_home = _wire_home(monkeypatch, tmp_path)
    mono = tmp_path / 'mono'
    (mono / 'sub').mkdir(parents=True)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-mono', display_name='mono', root_path=str(mono),
    ))
    for project in (mono, mono / 'sub'):
        memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    discovered = discover_native_memory_sources(fake_home, include_empty=True)
    if still_connected:
        assert connect_registered_workspaces(discovered, load_registry())
    else:
        decline_install_sources(discovered)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-sub', display_name='sub', root_path=str(mono / 'sub'),
    ))

    # Its new key is not a new decision, and connecting it would mirror the folder twice.
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert {source.workspace_id for source in discovered} == {'ws-mono', 'ws-sub'}
    assert connect_registered_workspaces(discovered, load_registry()) == ()


def test_a_disabled_workspace_connects_nothing(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path, disabled=True)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')

    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert connect_registered_workspaces(discovered, load_registry()) == ()
    assert consent_state() == {}


def test_an_empty_workspace_folder_connects_with_its_first_memory(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)

    assert connect_registered_workspaces(
        discover_native_memory_sources(fake_home, include_empty=True), load_registry(),
    ) == ()
    assert consent_state() == {}

    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')

    assert len(connect_registered_workspaces(
        discover_native_memory_sources(fake_home, include_empty=True), load_registry(),
    )) == 1


def test_consent_is_codex_user_wide_and_unregistered_claude_per_project(
    tmp_path, monkeypatch
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'user_profile.md').write_text('User context.', encoding='utf-8')
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)

    _grant_consent(*sources)

    state = consent_state()
    assert 'imported:codex' in state
    assert 'imported:claude-code:-tmp-project' in state
    assert all(state[source.consent_key]['enabled'] is True for source in sources)
    payload = json.loads((fake_home / '.daecore' / 'external_imports.json').read_text(
        encoding='utf-8',
    ))
    assert payload['schema_version'] == CONSENT_SCHEMA_VERSION


@pytest.mark.parametrize(
    'schema_version',
    [None, True, str(CONSENT_SCHEMA_VERSION), 0, CONSENT_SCHEMA_VERSION + 1],
)
def test_consent_reader_refuses_noncurrent_schema(
    tmp_path,
    monkeypatch,
    schema_version,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    receipt = fake_home / '.daecore' / 'external_imports.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps({
            'schema_version': schema_version,
            'sources': [{
                'consent_key': 'imported:codex',
                'kind': SOURCE_CODEX,
                'enabled': True,
            }],
        }),
        encoding='utf-8',
    )

    with pytest.raises(NativeConsentError, match='unsupported schema'):
        consent_state()


def test_corrupt_consent_never_deletes_an_imported_projection(
    tmp_path, monkeypatch,
):
    from daecore.memory import index_projection

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Projection must survive an unreadable consent ledger.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    try:
        record = store.list_records()[0]
    finally:
        store.close()
    (fake_home / '.daecore' / 'external_imports.json').write_text(
        '{broken', encoding='utf-8',
    )
    monkeypatch.setattr(
        index_projection,
        'remove_record',
        lambda *_args: pytest.fail('uncertain consent deleted an index row'),
    )

    with pytest.raises(NativeConsentError, match='unreadable'):
        index_projection.project_record(object(), record, [])


def test_memory_search_reads_consent_once_for_the_whole_imported_population(
    tmp_path, monkeypatch,
):
    from daecore.memory.search import search_memory

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        '# Notes\n\n## One\nShared query token alpha.\n\n'
        '## Two\nShared query token beta.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    real_consent_state = memory_consent.consent_state
    reads = 0

    def counted_consent_state():
        nonlocal reads
        reads += 1
        return real_consent_state()

    monkeypatch.setattr(memory_consent, 'consent_state', counted_consent_state)
    store = MemoryStore(cfg)
    try:
        assert search_memory(store, 'shared query token', limit=None)
    finally:
        store.close()

    assert reads == 1


def test_revoked_source_is_hidden_from_every_content_read_before_cleanup(
    tmp_path, monkeypatch,
):
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.memory.correction import CorrectionError
    from daecore.memory.evidence_inspection import (
        StaleEvidenceReference,
        inspect_evidence,
    )
    from daecore.memory.search import MemorySearchHit, search_memory
    from daecore.retrieval.context_composer import prepare_memory_context
    from daecore.server.reads.exact import read_exact_page
    from daecore.server.scoping import CorpusWorkspaceSelection

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Revoked native evidence must stop serving before mirror cleanup.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    try:
        record = store.list_records()[0]
        _revoke_consent(source)

        assert search_memory(store, 'revoked native evidence', limit=None) == []
        prefetched = [MemorySearchHit(record=record, score=1.0, reasons=['hybrid=1'],
            memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
        )]
        context = prepare_memory_context(
            hits=prefetched,
        )
        assert context['items'] == []
        assert context['filtered_reasons'] == {'source_consent_revoked': 1}
        assert imported_record_is_eligible(record) is False
        prepared = prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[record.id],
            content='must not annotate disconnected content',
        )
        assert isinstance(prepared, MemoryActionRefusal)
        assert prepared.code == 'source_disconnected'
        with pytest.raises(CorrectionError, match='disconnected native source'):
            annotate_record(
                store,
                record.id,
                content='must also fail at the commit boundary',
                expected_revisions=reviewed_revisions(store, record.id),
            )
        with pytest.raises(StaleEvidenceReference, match='disconnected native source'):
            inspect_evidence(record.id, store=store)
        from daecore.memory.consent import consent_state
        from daecore.memory.filter_request import compile_filters
        from daecore.server.reads.exact import Request

        request = Request(compile_filters({'contains': 'revoked'}, resolve_workspace=lambda value: value))
        page = read_exact_page(request, searcher=None, memory_database=store.database,
                               selection=CorpusWorkspaceSelection.pinned(),
                               policy_snapshot=lambda: {'consent': consent_state()})
        assert page.matches == ()
    finally:
        store.close()


def test_consent_reader_requires_explicit_current_key(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    receipt = fake_home / '.daecore' / 'external_imports.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps({
            'schema_version': CONSENT_SCHEMA_VERSION,
            'sources': [{
                'kind': SOURCE_CODEX,
                'source_path': str(fake_home / '.codex' / 'memories'),
                'enabled': True,
            }],
        }),
        encoding='utf-8',
    )

    with pytest.raises(NativeConsentError, match='has no consent_key'):
        consent_state()


def test_concurrent_consent_updates_preserve_every_source(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'user_profile.md').write_text('User context.', encoding='utf-8')
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)
    overlap = threading.Barrier(len(sources))

    def _record(source):
        overlap.wait(timeout=5)
        _grant_consent(source)

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        list(pool.map(_record, sources))

    state = consent_state()
    assert set(state) == {source.consent_key for source in sources}
    assert list((fake_home / '.daecore').glob('.external_imports.json.*.tmp')) == []


def test_native_mirror_ids_are_read_only_before_store_provisioning(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)

    record_ids = native_mirror_record_ids(_config(tmp_path), 'imported:codex')

    assert record_ids == ()
    assert list((fake_home / '.daecore').rglob('store.enc')) == []


def test_native_mirror_removal_deletes_only_the_reviewed_source(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'feedback_rules.md').write_text(
        'Claude-specific durable rule.',
        encoding='utf-8',
    )
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Codex-specific durable note.',
        encoding='utf-8',
    )
    sources = discover_native_memory_sources(fake_home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)
    before = MemoryStore(cfg)
    codex_ids = {
        record.id
        for record in before.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CODEX
    }
    claude_ids = {
        record.id
        for record in before.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CLAUDE
    }
    before.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(
        next(source for source in sources if source.kind == SOURCE_CODEX)
    )
    deleted = remove_native_mirror(cfg, 'imported:codex', record_ids)

    after = MemoryStore(cfg)
    records = after.list_records(include_inactive=True)
    events = after.list_events()
    obligations = after.database.pending_projection()
    after.close()
    assert deleted == len(codex_ids) == len(record_ids)
    assert {record.id for record in records} == claude_ids
    assert all(event.record_id not in codex_ids for event in events)
    assert {
        obligation.record_id
        for obligation in obligations
        if obligation.op == 'delete'
    } == codex_ids
    assert consent_state()['imported:codex']['enabled'] is False
    assert consent_state()['imported:claude-code:-tmp-project']['enabled'] is True

    selected = _select_consented_sources(fake_home)
    sync_report = import_native_memory_sources(cfg, selected)
    assert sync_report.records_imported == 0
    assert {
        record.id
        for record in MemoryStore(cfg).list_records(include_inactive=True)
    } == claude_ids


def test_revoked_source_cannot_repopulate_a_reviewed_native_mirror(
    tmp_path,
    monkeypatch,
):
    """A late importer cannot recreate rows after disconnect revokes consent."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('# Notes\n\n## One\nInitial note.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(source)

    (codex_memory / 'memory_summary.md').write_text(
        'A second imported record arrived after the preview.',
        encoding='utf-8',
    )
    changed_source = discover_native_memory_sources(fake_home)[0]
    late = import_native_memory_sources(cfg, [changed_source])

    assert late.records_imported == 0
    assert late.errors == ['imported:codex: native source is not connected']
    assert native_mirror_record_ids(cfg, 'imported:codex') == record_ids
    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == len(record_ids)
    with pytest.raises(ValueError, match='changed after removal planning'):
        remove_native_mirror(cfg, 'imported:codex', record_ids)

    assert consent_state()['imported:codex']['enabled'] is False
    assert MemoryStore(cfg).list_records(include_inactive=True) == []


def test_mirror_removal_refuses_when_consent_state_disappears(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'A mirror that still requires consent authority.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    (fake_home / '.daecore' / 'external_imports.json').unlink()

    with pytest.raises(ValueError, match='changed after removal planning'):
        remove_native_mirror(cfg, 'imported:codex', record_ids)

    assert native_mirror_record_ids(cfg, 'imported:codex') == record_ids


def test_native_mirror_removal_includes_a_held_imported_record(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text(
        'A mirrored record that will be held.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    record = store.list_records(include_inactive=True)[0]
    conn = store.database._connection()
    raw = conn.execute(
        'SELECT payload FROM records WHERE id = ?',
        (record.id,),
    ).fetchone()['payload']
    payload = json.loads(raw)
    payload['schema_version'] = -1
    held_payload = json.dumps(payload, sort_keys=True)
    conn.execute(
        'UPDATE records SET payload = ? WHERE id = ?',
        (held_payload, record.id),
    )
    assert create_hold(
        conn,
        record_id=record.id,
        raw_payload=held_payload,
        failure=PayloadFailure('payload_schema_invalid', -1),
        current_runtime_identity='native-mirror-test',
    )
    conn.commit()
    store.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    assert record_ids == (record.id,)
    _revoke_consent(source)

    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == 1
    after = MemoryStore(cfg)
    assert after.database._connection().execute(
        'SELECT COUNT(*) FROM records WHERE id = ?',
        (record.id,),
    ).fetchone()[0] == 0
    assert after.database._connection().execute(
        'SELECT COUNT(*) FROM record_holds WHERE record_id = ?',
        (record.id,),
    ).fetchone()[0] == 0
    after.close()


def test_confirm_detected_never_reconnects_a_disconnected_source(
    tmp_path,
    monkeypatch,
):
    """Detaching is an operator decision; sync must not quietly undo it.

    `--confirm-detected` decided "newly detected" against the ENABLED source
    list, so a disconnected source — absent from that list but emphatically not
    undecided — looked new. One global sync then re-consented it and reimported
    every record the operator had just removed.
    """
    from daecore.memory import native_import as ni

    fake_home = _wire_home(monkeypatch, tmp_path)
    root = tmp_path / 'alpha'
    root.mkdir()
    memory = (fake_home / '.claude' / 'projects'
              / _claude_project_dir_name(root) / 'memory')
    memory.mkdir(parents=True)
    (memory / 'feedback_rules.md').write_text('alpha rule.', encoding='utf-8')
    claude = [
        s for s in ni.discover_native_memory_sources(fake_home)
        if s.kind == SOURCE_CLAUDE
    ]
    assert claude, 'fixture must produce a Claude source'
    _grant_consent(*claude)
    for source in claude:
        _revoke_consent(source)

    selected = _select_consented_sources(fake_home)

    assert selected == [], 'a disconnected source must stay disconnected'
    state = memory_consent.consent_state()
    for source in claude:
        assert state[source.consent_key]['enabled'] is False
    contents = {r.content for r in MemoryStore(_config(tmp_path)).list_records()}
    assert not any('alpha rule' in c for c in contents)


def test_sync_never_consents_a_genuinely_new_source(tmp_path, monkeypatch):
    """Catch-up never grants consent; new sources stay unconsented."""

    fake_home = _wire_home(monkeypatch, tmp_path)
    cfg = _config(tmp_path)
    root = cfg.repo_root
    root.mkdir()
    memory = (fake_home / '.claude' / 'projects'
              / _claude_project_dir_name(root) / 'memory')
    memory.mkdir(parents=True)
    (memory / 'feedback_rules.md').write_text('beta rule.', encoding='utf-8')
    assert not memory_consent.consent_state(), 'ledger starts empty'

    selected = _select_consented_sources(fake_home)

    assert selected == []
    assert not memory_consent.consent_state()
    contents = {r.content for r in MemoryStore(cfg).list_records()}
    assert not any('beta rule' in c for c in contents)


def test_native_mirror_removal_scrubs_owned_citations_of_the_removed_records(
    tmp_path,
    monkeypatch,
):
    """Disconnect revokes the source's text everywhere: a citation to a removed
    mirror record goes with its quote, on the body, in notes, in correction
    reasons and inside the immutable history, exactly as erasure does."""
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.citations import CitationInput
    from daecore.transfer.members import MEMBER_RECORD, MemberValidator

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'The staging cluster uses port 3001.',
        encoding='utf-8',
    )
    sources = discover_native_memory_sources(fake_home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)

    store = MemoryStore(cfg)
    (imported,) = [
        record for record in store.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CODEX
    ]
    # A quote is placed in the note file, which holds the words but not the
    # title line the parser puts before them.
    quote = 'The staging cluster uses port 3001.'
    request = {'content': 'Our deployment notes agree with the mirrored host note.'}
    with MutationInvocation(store, 'remember', request) as invocation:
        citing = store.remember(
            request['content'], citations=(CitationInput(imported.id, target_quote=quote),),
        ).record
        invocation.complete({'tool': 'remember', 'outcome': 'created', 'ok': True,
                             'duration_ms': 0.0, 'id': citing.id}, [citing.id])
    stale = store.remember('The old interval was five seconds.').record
    supersede_record(
        store, stale.id, CorrectionRequest(
            reason='corrected against the host note', expected_revisions=reviewed_revisions(store, stale.id),
        ),
    )
    assert store.get(citing.id).citations
    store.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(next(source for source in sources if source.kind == SOURCE_CODEX))
    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == 1

    after = MemoryStore(cfg)
    owned = after.get(citing.id)
    events = after.list_events()
    with MutationInvocation(after, 'remember', request) as replay:
        assert replay.replay['outcome'] == 'created' and replay.availability == 'unavailable'
        assert 'id' not in replay.replay
    assert after.database._connection().execute('SELECT result_json FROM mutation_invocations').fetchone()[0] is None
    assert after.database._connection().execute('SELECT count(*) FROM mutation_invocation_references').fetchone()[0] == 0
    after.close()
    assert owned.citations == []
    # The locators into the note file go with their entries.
    for revoked in (imported.id, quote, 'MEMORY.md'):
        assert revoked not in repr(owned.to_dict())
        for event in events:
            assert revoked not in repr(event.to_dict()), event.to_dict()
    for event in events:
        assert event.record_id != imported.id
    MemberValidator().observe(MEMBER_RECORD, owned.to_dict())
