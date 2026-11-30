r"""A mirrored memory keeps its identity while the file around it is edited.

Daecore does not own these notes; it reflects a file somebody else edits. Every
test here asks one question: after an ordinary edit to that file, is this still
the same memory as far as everything pointing at it is concerned?

Identity is minted once and then decided by matching the whole file against
what this installation already holds: the same headings and words, the same
words under a renamed heading, the same words moved, or new words under the one
section that still holds a single passage. Nothing else claims a stored mirror.
Every case imports a consented Codex memory file for real, edits it, and imports
it again.

Windows note: run with ``--basetemp C:\tmp\daecore-pytest -p no:cacheprovider``,
like the rest of the native-import coverage.
"""
from __future__ import annotations

from contextlib import closing

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import (
    _config,
    _file_version,
    _grant_consent,
    _wire_home,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class _Mirror:
    """One consented Codex memory directory, synced on demand."""

    FILE = 'MEMORY.md'

    def __init__(self, tmp_path, monkeypatch) -> None:
        home = _wire_home(monkeypatch, tmp_path)
        monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
        self.memories = home / '.codex' / 'memories'
        self.memories.mkdir(parents=True)
        (self.memories / self.FILE).write_text('A seeded note.\n', encoding='utf-8')
        _grant_consent(discover_native_memory_sources(home)[0])
        self.config = _config(tmp_path)
        self.home = home

    def sync(self, body: str) -> list:
        """The file's current memories after a sync: those it places in file order, then any awaiting removal."""
        (self.memories / self.FILE).write_text(body, encoding='utf-8')
        source = discover_native_memory_sources(self.home)[0]
        import_native_memory_sources(self.config, [source])
        store = MemoryStore(self.config)
        try:
            (key,) = store.database.imported_file_keys()
            order = {member.record_id: index
                     for index, member in enumerate(store.database.read_imported_file(*key).members)}
            return sorted((record for record in store.list_records() if record.is_current and not record.is_owned),
                          key=lambda record: order.get(record.id, len(order)))
        finally:
            store.close()

    def annotate(self, record_id: str, note: str, **kwargs) -> None:
        from daecore.memory.annotation_writes import annotate_record

        store = MemoryStore(self.config)
        try:
            annotate_record(store, record_id, content=note, author=MemoryAuthor(model=None), **kwargs,
                expected_revisions=reviewed_revisions(store, record_id),
            )
        finally:
            store.close()


@pytest.fixture
def mirror(tmp_path, monkeypatch) -> _Mirror:
    return _Mirror(tmp_path, monkeypatch)


def _ids_by_section(records) -> dict[str | None, str]:
    return {record.metadata.get('_daecore_parser_section_path'): record.id for record in records}


def test_a_renamed_heading_is_the_same_passage(mirror):
    """A section parser puts the heading IN the body, so a rename moves every
    other signal at once. What is left underneath is what still matches; the
    section added above keeps the file's shape from deciding instead."""
    (record,) = mirror.sync('## Money\n\nUse Decimal for money.\n')

    renamed = _ids_by_section(mirror.sync('## Intro\n\nA new opening.\n\n## Currency\n\nUse Decimal for money.\n'))

    assert renamed['## Currency'] == record.id


def test_a_passage_inserted_above_does_not_renumber_the_rest(mirror):
    """The passages below an insertion are the passages that were there."""
    before = _ids_by_section(mirror.sync('## A\n\nFirst.\n\n## B\n\nSecond.\n'))

    after = _ids_by_section(mirror.sync('## New\n\nInserted.\n\n## A\n\nFirst.\n\n## B\n\nSecond.\n'))

    assert (after['## A'], after['## B']) == (before['## A'], before['## B'])
    assert after['## New'] not in before.values()


def test_words_edited_under_their_heading_stay_the_same_memory(mirror):
    """The case the matching exists for: same passage, corrected wording, in a
    file that also grew, so its shape cannot decide."""
    (record,) = mirror.sync('## Money\n\nUse Decimal.\n')

    edited = _ids_by_section(mirror.sync('## Intro\n\nA new opening.\n\n## Money\n\nUse Decimal, never a float.\n'))

    assert edited['## Money'] == record.id


def test_two_new_copies_of_one_passage_do_not_collide(mirror):
    """Nothing stored to match, so both mint -- and they must not mint the same
    identity, which is the whole reason minting counts occurrences."""
    copies = mirror.sync('## Note\n\nRepeated line.\n\n## Note\n\nRepeated line.\n')

    assert len({record.id for record in copies}) == 2


def test_a_file_that_repeats_a_passage_keeps_its_copies_apart(mirror):
    """Identical words twice are two memories, and each keeps the one it had,
    also when the file grows a third copy."""
    copy = '## Note\n\nRepeated line.\n'
    first = [record.id for record in mirror.sync(copy + '\n' + copy)]

    grown = {record.id: index for index, record in enumerate(mirror.sync(copy + '\n' + copy + '\n' + copy))}

    assert [grown[record_id] for record_id in first] == [0, 1]


def test_a_retry_keeps_the_surviving_copy_with_the_identity_it_took(mirror):
    """Two copies, then two passages added above and one copy gone: the copy left keeps the first identity, and a
    second sync of the same bytes keeps it there instead of handing it the copy awaiting removal."""
    copy = '## Note\n\nRepeated line.\n'
    first, _second = (record.id for record in mirror.sync(copy + '\n' + copy))
    grown = '## One\n\nFresh.\n\n## Two\n\nFresh too.\n\n' + copy

    for _sync in range(2):
        records = mirror.sync(grown)
        version = _file_version(mirror.config, records[0])
        assert version.members[-1].record_id == first


def test_a_passage_back_before_its_removal_is_confirmed_is_the_same_memory(mirror):
    kept, gone = mirror.sync('## A\n\nAlpha.\n\n## B\n\nBeta.\n')
    mirror.sync('## A\n\nAlpha.\n')

    back = _ids_by_section(mirror.sync('## A\n\nAlpha.\n\n## B\n\nBeta.\n'))

    assert (back['## A'], back['## B']) == (kept.id, gone.id)


def test_a_new_copy_cannot_reuse_the_identity_of_a_matched_passage(mirror):
    (original,) = mirror.sync('## Note\n\nRepeated line.\n')

    copies = mirror.sync('## Note\n\nRepeated line.\n\n## Note\n\nRepeated line.\n')

    assert [record.id == original.id for record in copies] == [True, False]


def test_a_genuinely_new_passage_does_not_steal_a_stored_identity(mirror):
    """A file that grew has one more memory, not one renamed memory."""
    (record,) = mirror.sync('## A\n\nFirst.\n')

    grown = _ids_by_section(mirror.sync('## A\n\nFirst.\n\n## B\n\nSecond.\n'))

    assert grown['## A'] == record.id
    assert grown['## B'] != record.id


def test_a_deleted_groups_passage_does_not_pass_to_a_new_group_that_repeats_it(mirror):
    """Two groups hold the same passage; one is deleted and an unrelated group repeating it is added. Those words
    are found once in neither version, so nothing ties the new copy to the deleted one."""
    shared = '## Note\n\nShared words.\n'
    kept, deleted = mirror.sync(f'# A\n\n{shared}\n# B\n\n{shared}')

    after = _ids_by_section(mirror.sync(f'# A\n\n{shared}\n# C\n\n{shared}'))

    assert after['# A > ## Note'] == kept.id
    assert after['# C > ## Note'] not in {kept.id, deleted.id}


def test_rewritten_words_above_every_heading_are_new_in_a_file_of_several_passages(mirror):
    """Words without a heading have no heading to show an edit in place: only a file of one passage keeps that
    memory through a rewrite."""
    before = {record.id for record in mirror.sync('Opening words.\n\n## A\n\nAlpha.\n')}

    after = mirror.sync('Different opening.\n\n## A\n\nAlpha.\n')

    assert next(record for record in after if record.content == 'Different opening.').id not in before


def test_an_edited_passage_keeps_its_memory_and_deletes_its_note(mirror) -> None:
    """One real import, twice, over a file somebody edited in between."""
    (record,) = mirror.sync('Use Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed against the ledger.')
    with closing(MemoryStore(mirror.config)) as store:
        reviewed = store.observe(record.id)

    (same,) = mirror.sync('Use Decimal for money, never a binary float.\n')

    assert same.id == record.id, 'the edit did not orphan the memory'
    # The note described the old wording, so it is deleted rather than left
    # qualifying words its author never read.
    assert 'annotations' not in same.metadata
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.revisions import MemoryRevisionError

    with closing(MemoryStore(mirror.config)) as store:
        assert store.observe(record.id).memory_revision != reviewed.memory_revision
        with pytest.raises(MemoryRevisionError) as refused:
            annotate_record(store, record.id, content='An annotation based on the old source.',
                            expected_revisions={record.id: reviewed.memory_revision})
        assert refused.value.code == 'memory_changed'
        assert store.get(record.id).to_dict() == same.to_dict()


@pytest.mark.parametrize(('edited', 'kept'), [
    ('# Currency\n\nUse Decimal for money.\n', True),
    ('# Money\n\nUse Decimal for all money.\n', False),
])
def test_a_note_follows_its_passage_words(mirror, edited, kept) -> None:
    """A heading-only edit keeps the note exactly as written; a word change deletes it."""
    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed against the ledger.')
    with closing(MemoryStore(mirror.config)) as store:
        original = store.get(record.id).metadata['annotations']
    (same,) = mirror.sync(edited)
    assert same.id == record.id
    assert same.metadata.get('annotations') == (original if kept else None), (record.content, same.content)
    if kept:
        (again,) = mirror.sync(edited)
        assert again.metadata['annotations'] == original


@pytest.mark.parametrize('description', [False, True])
def test_a_heading_edit_preserves_notes_with_the_parsers_complete_lead(mirror, description):
    frontmatter = '---\ndescription: Monetary practices verified in production.\n---\n\n' if description else ''
    body = 'Use exact decimal arithmetic for every monetary value in the ledger.\n'
    (original,) = mirror.sync(frontmatter + '# Money\n\n' + body)
    mirror.annotate(original.id, 'Confirmed guidance.')
    (refreshed,) = mirror.sync(frontmatter + '# Currency\n\n' + body)
    assert refreshed.id == original.id
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Confirmed guidance.']


@pytest.mark.parametrize('prefix', ['#', '####### '])
def test_hash_prefixed_body_edits_do_not_masquerade_as_heading_changes(mirror, prefix):
    (original,) = mirror.sync(f'{prefix}old-value\n\nThe following paragraph is unchanged.\n')
    mirror.annotate(original.id, 'Confirmed the old value.')
    (refreshed,) = mirror.sync(f'{prefix}new-value\n\nThe following paragraph is unchanged.\n')
    assert refreshed.id == original.id
    assert not refreshed.metadata.get('annotations')


def test_a_changed_description_is_the_files_not_its_passages(mirror):
    """The description belongs to the file: no passage repeats it, so changing it leaves each passage, and its
    notes, as they were."""
    body = '# Money\n\nUse exact decimal arithmetic for every monetary value in the ledger.\n'
    (original,) = mirror.sync('---\ndescription: Use the old ledger.\n---\n\n' + body)
    mirror.annotate(original.id, 'Confirmed the described ledger.')
    (refreshed,) = mirror.sync('---\ndescription: Use a different ledger.\n---\n\n' + body)
    assert (refreshed.id, refreshed.content) == (original.id, original.content)
    assert [note['content'] for note in refreshed.metadata['annotations']] == ['Confirmed the described ledger.']


def _group(name: str) -> str:
    """One task group as Codex writes them, under the three subheadings every group repeats."""
    return (f'# Task Group: {name}\nscope: {name} work.\n\n## User preferences\n\n- {name} prefers short replies.\n\n'
            f'## Reusable knowledge\n\n- {name} knowledge.\n\n## Failures and how to do differently\n\n'
            f'- {name} failures.\n\n')


def test_a_task_group_added_at_the_top_leaves_every_earlier_passage_as_it_was(mirror):
    """The case behind the passage rules: a group added above the others, repeating their subheadings, leaves each
    earlier passage the same memory with the same incarnation, words and notes."""
    before = mirror.sync(_group('Alpha') + _group('Beta'))
    noted = next(record for record in before if 'Beta knowledge' in record.content)
    mirror.annotate(noted.id, 'Confirmed.')
    with closing(MemoryStore(mirror.config)) as store:
        notes = store.get(noted.id).metadata['annotations']
    after = {record.id: record for record in mirror.sync(_group('Gamma') + _group('Alpha') + _group('Beta'))}
    assert len(after) == len(before) + 4
    for record in before:
        assert (after[record.id].incarnation_id, after[record.id].content) == (record.incarnation_id, record.content)
    assert after[noted.id].metadata['annotations'] == notes


def test_an_edit_under_a_repeated_heading_stays_with_its_own_group(mirror):
    """Every group repeats the same subheading: words edited under one group's copy stay that group's memory, with
    a group added above them all."""
    before = {record.content: record.id for record in mirror.sync(_group('Alpha') + _group('Beta'))}
    edited = mirror.sync(_group('Gamma') + _group('Alpha')
                         + _group('Beta').replace('Beta prefers short replies.', 'Beta prefers long replies.'))
    after = {record.content: record.id for record in edited}
    alpha = '# Task Group: Alpha\n\n## User preferences\n\n- Alpha prefers short replies.'
    beta = '# Task Group: Beta\n\n## User preferences\n\n- Beta prefers {} replies.'
    assert after[alpha] == before[alpha]
    assert after[beta.format('long')] == before[beta.format('short')]


def test_a_title_edit_keeps_a_note_on_a_repeated_passage_with_nested_headings(mirror):
    body = 'Use Decimal for currency.\n\n### Detail\n\nAudit monthly.\n'
    text = '# Guide\n\n## First\n\n' + body + '\n## Second\n\n' + body
    records = mirror.sync(text)
    [original] = [record for record in records if '## First' in record.content]
    mirror.annotate(original.id, 'Check the first section.')
    refreshed = {record.id: record for record in mirror.sync(text.replace('# Guide', '# Handbook'))}[original.id]
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Check the first section.']


def test_a_note_added_during_refresh_is_kept(mirror, monkeypatch) -> None:
    from daecore.memory.canonical.database import CanonicalDatabase

    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    read = CanonicalDatabase.read_native_records
    added = []

    def annotate_after_the_refresh_reads(database, record_ids):
        found = read(database, record_ids)
        # The refresh reads the file's stored passages first and saves them
        # later under the store lock; the note lands between the two.
        if not added:
            added.append(True)
            mirror.annotate(record.id, 'Added while the refresh was running.')
        return found

    monkeypatch.setattr(CanonicalDatabase, 'read_native_records', annotate_after_the_refresh_reads)
    (same,) = mirror.sync('# Currency\n\nUse Decimal for money.\n')
    assert added
    assert [note['content'] for note in same.metadata['annotations']] == ['Added while the refresh was running.']


def test_changing_one_passage_keeps_its_unchanged_sibling(mirror):
    first = 'Use exact decimal arithmetic for every monetary value in the ledger.'
    second = 'Keep a separate durable record of each completed database backup.'
    records = mirror.sync(f'# Guidance\n\n## Money\n\n{first}\n\n## Backups\n\n{second}\n')
    assert len(records) == 2
    sibling = next(record for record in records if second in record.content)
    mirror.annotate(sibling.id, 'The backup rule is confirmed.')
    refreshed = mirror.sync(
        f'# Guidance\n\n## Money\n\n{first} Reject binary floats.\n\n## Backups\n\n{second}\n',
    )
    same = next(record for record in refreshed if record.id == sibling.id)
    assert same.incarnation_id == sibling.incarnation_id
    assert same.content == sibling.content
    # The edit elsewhere in the file leaves the sibling as stored: it is not written again.
    assert same.metadata['_daecore_imported_at'] == sibling.metadata['_daecore_imported_at']
    assert [note['content'] for note in same.metadata['annotations']] == ['The backup rule is confirmed.']


def test_a_refresh_earlier_than_the_retained_state_keeps_the_prior_body_notes_and_events(mirror):
    """A refresh whose clock reads earlier than the retained state is refused
    whole. The retained state is stamped ahead of the clock to get there."""
    from contextlib import closing
    from copy import deepcopy
    from datetime import timedelta

    from tests._helpers.memory_state import set_exact_record_state

    quote = 'Use Decimal for money.'
    (original,) = mirror.sync(f'# Money\n\n{quote}\n')
    mirror.annotate(original.id, 'Confirmed.')
    with closing(MemoryStore(mirror.config)) as store:
        retained = store.get(original.id)
        ahead = deepcopy(retained)
        ahead.updated_at = retained.updated_at + timedelta(days=1)
        set_exact_record_state(store, [ahead])
        before = store.get(original.id).to_dict()
        events = [event.to_dict() for event in store.subject_events_for_record(original.id)]

    (mirror.memories / mirror.FILE).write_text(f'# Currency\n\n{quote}\n', encoding='utf-8')
    source = discover_native_memory_sources(mirror.home)[0]
    report = import_native_memory_sources(mirror.config, [source])
    assert len(report.errors) == 1 and 'precedes retained state' in report.errors[0]
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(original.id).to_dict() == before
        assert [event.to_dict() for event in store.subject_events_for_record(original.id)] == events
        set_exact_record_state(store, [retained])
    recovered = import_native_memory_sources(mirror.config, [source])
    assert not recovered.errors


def test_a_files_members_are_read_by_its_key_and_their_ids(mirror):
    """A refresh reads its file's members through the file's key and the members' ids, never by scanning the store."""
    from contextlib import closing

    from daecore.memory.records.origin_rights import mirrored_file

    (record,) = mirror.sync('Use Decimal for money.\n')
    with closing(MemoryStore(mirror.config)) as store:
        connection = store.database._connection()
        statements = []
        connection.set_trace_callback(statements.append)
        imported = store.database.read_imported_file(*mirrored_file(record.metadata))
        records = store.database.read_native_records([member.record_id for member in imported.members])
        connection.set_trace_callback(None)
        assert [item.id for item in records] == [record.id]
        reads = [sql for sql in statements if 'imported_file' in sql or 'FROM records r' in sql]
        plans = [' '.join(str(row['detail']) for row in connection.execute('EXPLAIN QUERY PLAN ' + sql))
                 for sql in reads]
        assert len(plans) == 2 and not any('SCAN' in plan for plan in plans), plans


def test_a_held_mirror_refuses_refresh_without_replacing_its_record(mirror) -> None:
    import json

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    (record,) = mirror.sync('Use Decimal for money.\n')
    store = MemoryStore(mirror.config)
    try:
        conn = store.database._connection()
        raw = conn.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()['payload']
        payload = json.loads(raw)
        payload['schema_version'] = -1
        raw = json.dumps(payload, sort_keys=True)
        conn.execute('UPDATE records SET payload = ? WHERE id = ?', (raw, record.id))
        assert create_hold(
            conn, record_id=record.id, raw_payload=raw,
            failure=PayloadFailure('payload_schema_invalid', -1),
            current_runtime_identity='test-runtime',
        )
        conn.commit()
    finally:
        store.close()
    assert mirror.sync('Use Decimal for money, never a binary float.\n') == []
    store = MemoryStore(mirror.config)
    try:
        conn = store.database._connection()
        assert conn.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()['payload'] == raw
    finally:
        store.close()


def test_refresh_parses_its_own_capture_and_refuses_a_source_changed_meanwhile(mirror, monkeypatch):
    from contextlib import closing, contextmanager

    from daecore import file_read
    from daecore.documents import import_markdown

    (record,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    mirror.annotate(record.id, 'Keep the source claim.')
    with closing(MemoryStore(mirror.config)) as store:
        before = store.get(record.id).to_dict()
    path = mirror.memories / mirror.FILE
    path.write_text('# Money\n\nUse Decimal for currency. Audit monthly.\n', encoding='utf-8')
    sources = [discover_native_memory_sources(mirror.home)[0]]
    parse, open_file = import_markdown.read_import_markdown, file_read.open_checked_regular
    reads = []

    @contextmanager
    def counted(opened, *args, **kwargs):
        with open_file(opened, *args, **kwargs) as descriptor:
            if opened == path:
                assert kwargs.get('root') == mirror.memories
                reads.append(opened)
            yield descriptor

    def changed_while_parsed(raw, filepath):
        filepath.write_bytes(raw.replace(b'Decimal', b'dollars'))
        return parse(raw, filepath)

    with monkeypatch.context() as patch:
        patch.setattr(file_read, 'open_checked_regular', counted)
        patch.setattr(import_markdown, 'read_import_markdown', changed_while_parsed)
        report = import_native_memory_sources(mirror.config, sources)
    # The capture and the unchanged-source check; the parser reads neither.
    assert reads == [path, path]
    assert len(report.errors) == 1 and 'source changed' in report.errors[0]
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(record.id).to_dict() == before
    path.write_text('# Money\n\nUse Decimal for currency. Audit monthly.\n', encoding='utf-8')
    recovered = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert not recovered.errors and recovered.records_updated == 1

@pytest.mark.parametrize('failure', [OSError, RuntimeError], ids=['unreadable', 'parser-error'])
def test_a_file_the_parser_cannot_read_keeps_its_passages(mirror, monkeypatch, failure):
    """A parse that fails supplies no replacement: the file is reported and its passages stay as they were, never
    collapsed into one passage holding the whole file."""
    from daecore.documents import import_markdown

    (original,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    (mirror.memories / mirror.FILE).write_bytes(b'# Money\n\nUse Decimal for currency. Audit monthly.\n')

    def failed_parse(*_args, **_kwargs):
        raise failure('transient parser failure')

    with monkeypatch.context() as patch:
        patch.setattr(import_markdown, 'read_import_markdown', failed_parse)
        report = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert len(report.errors) == 1 and 'could not be read into passages' in report.errors[0], report.errors
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(original.id).to_dict() == original.to_dict()
