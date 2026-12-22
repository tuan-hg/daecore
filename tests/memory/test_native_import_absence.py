"""What an import keeps, refuses and withdraws as memory files change, grow or disappear."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.memory.consent import (
    consent_state,
)
from daecore.memory.native_import import (
    SkippedItem,
    discover_native_memory_sources,
    import_native_memory_sources,
    refresh_native_memory_source,
)
from daecore.memory.store import MemoryStore
from daecore.workspace.filesystem import RootObservation
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import (
    _claude_project_dir_name,
    _config,
    _grant_consent,
    _parse_every_chunk_as,
    _reconciliation,
    _select_consented_sources,
    _wire_home,
)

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
