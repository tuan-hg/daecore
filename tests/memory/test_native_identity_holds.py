r"""A mirrored memory keeps its identity while the file around it is edited.

Daecore does not own these notes; it reflects a file somebody else edits. Every
test here asks one question: after an ordinary edit to that file, is this still
the same memory as far as everything pointing at it is concerned?

Identity used to be recomputed from POSITION on every sync -- the heading above
a passage, or its ordinal when the file has no headings. A renamed heading
therefore read as "that passage was deleted and an unrelated one appeared", and
the notes and authorship on the old identity were not moved or archived, just
lost. Identity is now minted once and then decided by matching the file against
what this installation already holds.

The two layers are tested where they live: the matching rule directly, because
it has cases the real providers cannot produce on demand, and one real import
twice over, because the rule is worth nothing unwired.

Windows note: run with ``--basetemp C:\tmp\daecore-pytest -p no:cacheprovider``,
like the rest of the native-import coverage.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.native_import.mapping import assign_native_identities
from daecore.memory.store import MemoryStore
from tests._helpers.native_import import _config, _grant_consent, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


# ---------------------------------------------------------------------------
# The matching rule
# ---------------------------------------------------------------------------


def _chunk(content: str, index: int, count: int, section: str | None = None):
    return SimpleNamespace(
        content=content,
        index=index,
        count=count,
        chunk_hash='sha256:' + hashlib.sha256(content.encode('utf-8')).hexdigest(),
        section_path=section,
        title=None,
    )


def _stored(chunk, identity: str):
    """A mirror already in the store, as the matcher reads it."""
    return SimpleNamespace(
        id=identity,
        is_current=True,
        content=chunk.content,
        metadata={
            '_daecore_source_uid': f'native:{identity}',
            '_daecore_chunk_hash': chunk.chunk_hash,
            '_daecore_chunk_index': chunk.index,
            **({'_daecore_parser_section_path': chunk.section_path}
               if chunk.section_path else {}),
        },
    )


_SOURCE = SimpleNamespace(
    consent_key='imported:codex', path=Path('/agent/memories'), segment_key='',
)
_ITEM = SimpleNamespace(path=Path('/agent/memories/notes.md'), basename='notes.md')


def _assign(chunks, prior):
    return {
        index: identity
        for index, (identity, _uid) in assign_native_identities(
            _SOURCE, _ITEM, chunks, prior,
        ).items()
    }


def test_a_renamed_heading_is_the_same_passage(monkeypatch):
    """A section parser puts the heading IN the body, so a rename moves every
    other signal at once. What is left underneath is what still matches."""
    was = _chunk('## Money\n\nUse Decimal for money.', 0, 1, section='## Money')
    now = _chunk('## Currency\n\nUse Decimal for money.', 0, 1, section='## Currency')

    assert _assign([now], [_stored(was, 'imp_' + 'a' * 64)])[0] == 'imp_' + 'a' * 64


@pytest.mark.parametrize('position', [None, 'unknown'])
def test_an_unknown_prior_position_can_match_words_but_cannot_claim_a_slot(position):
    chunk = _chunk('A retained passage.', 0, 1)
    prior = _stored(chunk, 'imp_' + 'a' * 64)
    prior.metadata['_daecore_chunk_index'] = position
    assert _assign([chunk], [prior])[0] == prior.id
    changed = _chunk('An unrelated new passage.', 0, 1)
    assert _assign([changed], [prior])[0] != prior.id


def test_a_paragraph_inserted_above_does_not_renumber_the_rest(monkeypatch):
    """The passages below an insertion are the passages that were there."""
    first = _chunk('## A\n\nFirst.', 0, 2, section='## A')
    second = _chunk('## B\n\nSecond.', 1, 2, section='## B')
    prior = [_stored(first, 'imp_' + 'a' * 64), _stored(second, 'imp_' + 'b' * 64)]

    shifted = [
        _chunk('## New\n\nInserted.', 0, 3, section='## New'),
        _chunk('## A\n\nFirst.', 1, 3, section='## A'),
        _chunk('## B\n\nSecond.', 2, 3, section='## B'),
    ]
    assigned = _assign(shifted, prior)

    assert assigned[1] == 'imp_' + 'a' * 64
    assert assigned[2] == 'imp_' + 'b' * 64
    assert assigned[0] not in {'imp_' + 'a' * 64, 'imp_' + 'b' * 64}


def test_words_edited_in_place_stay_the_same_memory():
    """The case the matching exists for: same passage, corrected wording."""
    was = _chunk('## Money\n\nUse Decimal.', 0, 1, section='## Money')
    now = _chunk('## Money\n\nUse Decimal, never a float.', 0, 1, section='## Money')

    assert _assign([now], [_stored(was, 'imp_' + 'a' * 64)])[0] == 'imp_' + 'a' * 64


def test_a_whole_file_mirror_keeps_its_identity_through_any_edit():
    """A parser that emits one chunk per FILE has no heading and no stable
    words, so position is the only tie -- and while the shape holds, position
    is exactly what it used to mean."""
    was = _chunk('Everything the file said before.', 0, 1)
    now = _chunk('Everything the file says now.', 0, 1)

    assert _assign([now], [_stored(was, 'imp_' + 'a' * 64)])[0] == 'imp_' + 'a' * 64


def test_a_file_that_repeats_a_passage_keeps_its_copies_apart():
    """Identical words twice are two memories, and each keeps the one it had."""
    body = 'Repeated line.'
    first = _chunk(body, 0, 2)
    second = _chunk(body, 1, 2)
    prior = [_stored(first, 'imp_' + 'a' * 64), _stored(second, 'imp_' + 'b' * 64)]

    assigned = _assign([_chunk(body, 0, 2), _chunk(body, 1, 2)], prior)

    assert assigned[0] == 'imp_' + 'a' * 64
    assert assigned[1] == 'imp_' + 'b' * 64


def test_two_new_copies_of_one_passage_do_not_collide():
    """Nothing stored to match, so both mint -- and they must not mint the same
    identity, which is the whole reason minting counts occurrences."""
    body = 'Repeated line.'
    assigned = _assign([_chunk(body, 0, 2), _chunk(body, 1, 2)], [])

    assert assigned[0] != assigned[1]


def test_a_new_copy_cannot_reuse_the_identity_of_a_matched_passage():
    first = _chunk('Repeated line.', 0, 1)
    original_id = _assign([first], [])[0]
    prior = [_stored(first, original_id)]
    assigned = _assign([_chunk(first.content, 0, 2), _chunk(first.content, 1, 2)], prior)
    assert assigned[0] == original_id
    assert assigned[1] != original_id


def test_a_restored_passage_cannot_reuse_a_withdrawn_identity():
    first = _chunk('Restored line.', 0, 1)
    original_id = _assign([first], [])[0]
    withdrawn = _stored(first, original_id)
    withdrawn.is_current = False
    assert _assign([first], [withdrawn])[0] != original_id


def test_a_genuinely_new_passage_does_not_steal_a_stored_identity():
    """A file that grew has one more memory, not one renamed memory."""
    was = _chunk('## A\n\nFirst.', 0, 1, section='## A')
    prior = [_stored(was, 'imp_' + 'a' * 64)]

    assigned = _assign(
        [_chunk('## A\n\nFirst.', 0, 2, section='## A'),
         _chunk('## B\n\nSecond.', 1, 2, section='## B')],
        prior,
    )

    assert assigned[0] == 'imp_' + 'a' * 64
    assert assigned[1] != 'imp_' + 'a' * 64


# ---------------------------------------------------------------------------
# The rule, wired into a real import
# ---------------------------------------------------------------------------


class _Mirror:
    """One consented Codex memory directory, synced on demand."""

    FILE = 'raw_memories.md'

    def __init__(self, tmp_path, monkeypatch) -> None:
        home = _wire_home(monkeypatch, tmp_path)
        monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
        self.memories = home / '.codex' / 'memories'
        self.memories.mkdir(parents=True)
        (self.memories / self.FILE).write_text('A seeded note.\n', encoding='utf-8')
        _grant_consent(discover_native_memory_sources(home)[0])
        self.config = _config(tmp_path)
        self.home = home

    def sync(self, body: str, *, classifier=None) -> list:
        (self.memories / self.FILE).write_text(body, encoding='utf-8')
        source = discover_native_memory_sources(self.home)[0]
        import_native_memory_sources(self.config, [source], classifier=classifier)
        store = MemoryStore(self.config)
        try:
            return [
                record for record in store.list_records()
                if record.is_current and not record.is_owned
            ]
        finally:
            store.close()

    def annotate(self, record_id: str, note: str, **kwargs) -> None:
        from daecore.memory.correction import annotate_record

        store = MemoryStore(self.config)
        try:
            annotate_record(store, record_id, content=note, model=None, **kwargs)
        finally:
            store.close()


@pytest.fixture
def mirror(tmp_path, monkeypatch) -> _Mirror:
    return _Mirror(tmp_path, monkeypatch)


def test_an_edited_source_file_keeps_its_memory_and_its_note(mirror) -> None:
    """One real import, twice, over a file somebody edited in between."""
    (record,) = mirror.sync('Use Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed against the ledger.')

    (same,) = mirror.sync('Use Decimal for money, never a binary float.\n')

    assert same.id == record.id, 'the edit did not orphan the memory'
    # The note described the OLD wording, so it is archived rather than left
    # qualifying words its author never read -- but it is still attached, and
    # before this it was lost with the identity.
    assert [note['content'] for note in same.metadata.get('annotations_stale', [])] == [
        'Confirmed against the ledger.'
    ]


def test_a_heading_only_edit_keeps_the_note_active(mirror) -> None:
    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed against the ledger.')
    (same,) = mirror.sync('# Currency\n\nUse Decimal for money.\n')
    assert same.id == record.id
    assert [note['content'] for note in same.metadata.get('annotations', [])] == [
        'Confirmed against the ledger.'
    ], (record.content, same.content)
    assert not same.metadata.get('annotations_stale')


@pytest.mark.parametrize('description', [False, True])
def test_a_heading_edit_preserves_notes_with_the_parsers_complete_lead(mirror, description):
    frontmatter = '---\ndescription: Monetary practices verified in production.\n---\n\n' if description else ''
    body = 'Use exact decimal arithmetic for every monetary value in the ledger.\n'
    (original,) = mirror.sync(frontmatter + '# Money\n\n' + body)
    mirror.annotate(original.id, 'Confirmed guidance.')
    (refreshed,) = mirror.sync(frontmatter + '# Currency\n\n' + body)
    assert refreshed.id == original.id
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Confirmed guidance.']
    assert not refreshed.metadata.get('annotations_stale')


@pytest.mark.parametrize('prefix', ['#', '####### '])
def test_hash_prefixed_body_edits_do_not_masquerade_as_heading_changes(mirror, prefix):
    (original,) = mirror.sync(f'{prefix}old-value\n\nThe following paragraph is unchanged.\n')
    mirror.annotate(original.id, 'Confirmed the old value.')
    (refreshed,) = mirror.sync(f'{prefix}new-value\n\nThe following paragraph is unchanged.\n')
    assert refreshed.id == original.id
    assert not refreshed.metadata.get('annotations')
    assert [note['content'] for note in refreshed.metadata['annotations_stale']] == ['Confirmed the old value.']


def test_a_changed_description_remains_a_body_change(mirror):
    body = '# Money\n\nUse exact decimal arithmetic for every monetary value in the ledger.\n'
    (original,) = mirror.sync('---\ndescription: Use the old ledger.\n---\n\n' + body)
    mirror.annotate(original.id, 'Confirmed the described ledger.')
    (refreshed,) = mirror.sync('---\ndescription: Use a different ledger.\n---\n\n' + body)
    assert not refreshed.metadata.get('annotations')
    assert [note['content'] for note in refreshed.metadata['annotations_stale']] == ['Confirmed the described ledger.']


def test_a_heading_edit_archives_a_note_that_cites_the_removed_heading(mirror) -> None:
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    mirror.annotate(record.id, 'The heading is precise.', citations=(
        CitationInput(record.id, target_quote='# Money'),
    ))
    (same,) = mirror.sync('# Currency\n\nUse Decimal for money.\n')
    assert not same.metadata.get('annotations')
    assert [note['content'] for note in same.metadata['annotations_stale']] == ['The heading is precise.']


def test_newly_ambiguous_quotes_cannot_keep_a_note_live_after_refresh(mirror) -> None:
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# b\n\nab.\n')
    mirror.annotate(record.id, 'The passage is precise.', citations=(CitationInput(record.id, target_quote='ab'),))
    (refreshed,) = mirror.sync('# ab\n\nab.\n')
    assert refreshed.id == record.id
    assert not refreshed.metadata.get('annotations')
    assert [note['content'] for note in refreshed.metadata['annotations_stale']] == ['The passage is precise.']


@pytest.mark.parametrize('edited', [
    '# Money\n\nUse dollars for currency.\n',
    '# Money\n\nUse Decimal for currency. Audit monthly.\n',
])
def test_heading_quotes_survive_display_title_repetition_and_parser_shape_changes(mirror, edited):
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    mirror.annotate(record.id, 'Check the monetary heading.', citations=(
        CitationInput(record.id, target_quote='Money'),
    ))
    (refreshed,) = mirror.sync(edited)
    assert refreshed.id == record.id
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Check the monetary heading.']
    assert not refreshed.metadata.get('annotations_stale')


def test_words_elsewhere_in_the_file_do_not_anchor_a_note_on_a_changed_passage(mirror):
    from daecore.memory.records.citations import CitationInput

    records = mirror.sync('# Guide\n\n## First\n\nUse Decimal for currency.\n\n## Second\n\nAudit monthly.\n')
    assert len(records) == 2
    (record,) = [item for item in records if 'Use Decimal' in item.content]
    mirror.annotate(record.id, 'Check the first passage.', citations=(
        CitationInput(record.id, target_quote='Use Decimal for currency.'),
    ))
    refreshed = {item.id: item for item in mirror.sync(
        '# Guide\n\n## First\n\nUse dollars for currency.\n\n## Second\n\nUse Decimal for currency. Audit monthly.\n',
    )}[record.id]
    assert not refreshed.metadata.get('annotations')
    assert [note['content'] for note in refreshed.metadata['annotations_stale']] == ['Check the first passage.']


@pytest.mark.parametrize('heading', ['First', 'First (part 1/2)', '   First', '**First**', 'First > Branch'])
def test_a_real_heading_places_a_passage_whose_body_also_occurs_elsewhere(mirror, heading):
    from daecore.memory.records.citations import CitationInput

    prefix = f'# Guide\n\n## {heading}\n\n'
    suffix = '\n\n## Second\n\nUse dollars for currency.\n'
    records = mirror.sync(prefix + 'Use Decimal for currency.' + suffix)
    (record,) = [item for item in records if 'First' in item.content]
    mirror.annotate(record.id, 'Check the first heading.', citations=(
        CitationInput(record.id, target_quote='First'),
    ))
    refreshed = {item.id: item for item in mirror.sync(prefix + 'Use dollars for currency.' + suffix)}[record.id]
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Check the first heading.']
    assert not refreshed.metadata.get('annotations_stale')


def test_a_title_edit_keeps_a_note_on_a_repeated_passage_with_nested_headings(mirror):
    from daecore.memory.native_import.mapping import body_signal
    from daecore.memory.records.citations import CitationInput

    body = 'Use Decimal for currency.\n\n### Detail\n\nAudit monthly.\n'
    text = '# Guide\n\n## First\n\n' + body + '\n## Second\n\n' + body
    records = mirror.sync(text)
    [original] = [record for record in records if '## First' in record.content]
    mirror.annotate(original.id, 'Check the first section.', citations=(
        CitationInput(original.id, target_quote='First'),
    ))
    refreshed = {record.id: record for record in mirror.sync(text.replace('# Guide', '# Handbook'))}[original.id]
    assert body_signal(original.content, title='Guide') == body_signal(refreshed.content, title='Handbook')
    assert [note['content'] for note in refreshed.metadata.get('annotations', [])] == ['Check the first section.']
    assert not refreshed.metadata.get('annotations_stale')


@pytest.mark.parametrize(('edited', 'active'), [
    ('# Money\n\nUse Decimal for money. Audit monthly.\n', True),
    ('# Money\n\nUse Decimal for all money. Audit annually.\n', False),
])
def test_a_note_quoting_its_passage_stays_while_the_quoted_words_do(mirror, edited, active) -> None:
    """An edit elsewhere in the passage keeps a note anchored by its quote, with
    its citation as written; losing the quoted words archives it."""
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for money. Audit annually.\n')
    mirror.annotate(record.id, 'Confirmed guidance.', citations=(
        CitationInput(record.id, target_quote='Use Decimal for money.'),
    ))
    (same,) = mirror.sync(edited)
    assert same.id == record.id
    kept = [note['content'] for note in same.metadata.get('annotations', [])]
    archived = [note['content'] for note in same.metadata.get('annotations_stale', [])]
    assert (kept, archived) == ((['Confirmed guidance.'], []) if active else ([], ['Confirmed guidance.']))


@pytest.mark.parametrize(('edited', 'active'), [
    ('# Currency\n\nUse Decimal for money.\n', True),
    ('# Money\n\nUse Decimal for all money.\n', False),
])
def test_a_note_citing_its_passage_without_a_quote_follows_the_words(mirror, edited, active) -> None:
    """Citing the whole passage makes a note no more fragile than citing
    nothing: a heading-only edit keeps it and a word change archives it."""
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed guidance.', citations=(CitationInput(record.id),))
    (same,) = mirror.sync(edited)
    assert bool(same.metadata.get('annotations')) is active
    assert bool(same.metadata.get('annotations_stale')) is not active


def test_a_retained_note_keeps_its_citation_as_written(mirror) -> None:
    """A stored citation is never rewritten. The note's locator names the note
    file and the heading as they were when it was cited; after a heading-only
    edit the quoted words are still in the passage, so the note stays the exact
    version its author wrote and no note event is appended."""
    from daecore.memory.records.annotations import active_annotations, reduce_annotations
    from daecore.memory.records.citations import CitationInput

    quote = 'Use Decimal for money.'
    (record,) = mirror.sync(f'# Money\n\n{quote}\n')
    mirror.annotate(record.id, 'Confirmed guidance.', citations=(CitationInput(record.id, target_quote=quote),))
    store = MemoryStore(mirror.config)
    try:
        original = active_annotations(store.get(record.id))[0]
    finally:
        store.close()
    (citation,) = original['citations']
    binding = citation['target_binding']
    assert (binding['scope'], binding['path'], binding['cited']) == (
        record.metadata['_daecore_source_id'], mirror.FILE, 'section',
    )
    assert binding['heading']['path'] == ['Money']
    start, end = citation['target_span']
    assert f'# Money\n\n{quote}\n'.encode()[start:end].decode() == quote

    (same,) = mirror.sync(f'# Currency €\n\n{quote}\n')
    assert same.id == record.id
    assert active_annotations(same) == [original]
    store = MemoryStore(mirror.config)
    try:
        events = store.backend.subject_events_for_record(record.id)
        assert reduce_annotations(events) == ([original], True)
    finally:
        store.close()
    (again,) = mirror.sync(f'# Currency €\n\n{quote}\n')
    assert active_annotations(again) == [original]


def test_a_note_added_during_refresh_is_preserved(mirror) -> None:
    from tests._helpers.classification import FakeClassifier

    (record,) = mirror.sync('Use Decimal for money.\n')
    class AnnotatingClassifier(FakeClassifier):
        def classify(self, content):
            mirror.annotate(record.id, 'Added while classification was running.')
            return super().classify(content)

    (same,) = mirror.sync('Use Decimal for money, never a binary float.\n', classifier=AnnotatingClassifier())
    assert [note['content'] for note in same.metadata['annotations_stale']] == [
        'Added while classification was running.'
    ]


def test_changing_one_passage_does_not_reclassify_its_unchanged_sibling(mirror):
    from tests._helpers.classification import FakeClassifier

    first = 'Use exact decimal arithmetic for every monetary value in the ledger.'
    second = 'Keep a separate durable record of each completed database backup.'
    classifier = FakeClassifier()
    records = mirror.sync(f'# Guidance\n\n## Money\n\n{first}\n\n## Backups\n\n{second}\n', classifier=classifier)
    assert len(records) == 2
    sibling = next(record for record in records if second in record.content)
    mirror.annotate(sibling.id, 'The backup rule is confirmed.')
    classifier.calls.clear()
    refreshed = mirror.sync(
        f'# Guidance\n\n## Money\n\n{first} Reject binary floats.\n\n## Backups\n\n{second}\n',
        classifier=classifier,
    )
    assert len(classifier.calls) == 1 and first in classifier.calls[0]
    same = next(record for record in refreshed if record.id == sibling.id)
    assert same.incarnation_id == sibling.incarnation_id
    assert same.classifier_version == sibling.classifier_version
    assert same.metadata['_daecore_content_hash'] != sibling.metadata['_daecore_content_hash']
    assert [note['content'] for note in same.metadata['annotations']] == ['The backup rule is confirmed.']


def test_a_time_reversing_refresh_keeps_the_prior_body_notes_and_events(mirror, monkeypatch):
    from contextlib import closing
    from datetime import datetime, timedelta

    from daecore.memory.native_import import mapping
    from daecore.memory.records.citations import CitationInput

    quote = 'Use Decimal for money.'
    (original,) = mirror.sync(f'# Money\n\n{quote}\n')
    mirror.annotate(original.id, 'Confirmed.', citations=(CitationInput(original.id, target_quote=quote),))
    with closing(MemoryStore(mirror.config)) as store:
        before = store.get(original.id).to_dict()
        events = [event.to_dict() for event in store.subject_events_for_record(original.id)]

    class EarlierClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return original.updated_at - timedelta(minutes=1)

    (mirror.memories / mirror.FILE).write_text(f'# Currency\n\n{quote}\n', encoding='utf-8')
    source = discover_native_memory_sources(mirror.home)[0]
    with monkeypatch.context() as patch:
        patch.setattr(mapping, 'datetime', EarlierClock)
        report = import_native_memory_sources(mirror.config, [source], classifier=None)
    assert len(report.errors) == 1 and 'precedes retained state' in report.errors[0]
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(original.id).to_dict() == before
        assert [event.to_dict() for event in store.subject_events_for_record(original.id)] == events
    recovered = import_native_memory_sources(mirror.config, [source], classifier=None)
    assert not recovered.errors


def test_prior_mirror_lookup_uses_the_source_file_index(mirror):
    from contextlib import closing

    (record,) = mirror.sync('Use Decimal for money.\n')
    with closing(MemoryStore(mirror.config)) as store:
        connection = store.backend._connection()
        statements = []
        connection.set_trace_callback(statements.append)
        records = store.backend.read_native_file_records('imported:codex', str(mirror.memories / mirror.FILE))
        connection.set_trace_callback(None)
        assert [item.id for item in records] == [record.id]
        query = next(sql for sql in statements if 'FROM record_queries q' in sql)
        plan = ' '.join(str(row['detail']) for row in connection.execute('EXPLAIN QUERY PLAN ' + query))
        assert 'idx_records_source_file' in plan


def test_a_held_mirror_refuses_refresh_without_replacing_its_record(mirror) -> None:
    import json

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    (record,) = mirror.sync('Use Decimal for money.\n')
    store = MemoryStore(mirror.config)
    try:
        conn = store.backend._connection()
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
        conn = store.backend._connection()
        assert conn.execute('SELECT payload FROM records WHERE id = ?', (record.id,)).fetchone()['payload'] == raw
    finally:
        store.close()


def test_refresh_refuses_a_different_parser_capture_even_when_the_source_changes_back(mirror, monkeypatch):
    from contextlib import closing

    from daecore.parsers import auto

    (record,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    mirror.annotate(record.id, 'Keep the source claim.')
    with closing(MemoryStore(mirror.config)) as store:
        before = store.get(record.id).to_dict()
    path = mirror.memories / mirror.FILE
    path.write_text('# Money\n\nUse Decimal for currency. Audit monthly.\n', encoding='utf-8')
    parse = auto.parse_auto_outcome

    def changed_then_restored(filepath, *args, **kwargs):
        captured = filepath.read_bytes()
        try:
            filepath.write_bytes(captured.replace(b'Decimal', b'dollars'))
            return parse(filepath, *args, **kwargs)
        finally:
            filepath.write_bytes(captured)

    with monkeypatch.context() as patch:
        patch.setattr(auto, 'parse_auto_outcome', changed_then_restored)
        report = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert len(report.errors) == 1 and 'source changed' in report.errors[0]
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(record.id).to_dict() == before
    recovered = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert not recovered.errors and recovered.records_updated == 1

@pytest.mark.parametrize('failure', [OSError, RuntimeError], ids=['unreadable', 'parser-error'])
def test_refresh_uses_the_captured_file_when_parsing_fails(mirror, monkeypatch, failure):
    from contextlib import closing

    from daecore.parsers import auto

    (original,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    body = '# Money\n\nUse Decimal for currency. Audit monthly.\n'
    path = mirror.memories / mirror.FILE
    path.write_bytes(body.encode())
    parse, open_file = auto.parse_auto_outcome, Path.open
    failed_reads = []

    def unavailable(opened, *args, **kwargs):
        if opened == path:
            failed_reads.append(opened)
            raise failure('transient parser failure')
        return open_file(opened, *args, **kwargs)

    def interrupted_parse(*args, **kwargs):
        # Fail only the parser's read. The importer's initial capture and
        # final unchanged-source check still use the real file.
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'open', unavailable)
            return parse(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(auto, 'parse_auto_outcome', interrupted_parse)
        report = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert failed_reads == [path]
    assert not report.errors and report.records_updated == 1
    with closing(MemoryStore(mirror.config)) as store:
        record = store.get(original.id)
        assert record.content == body.strip()
        assert record.metadata['_daecore_content_hash'] == 'sha256:' + hashlib.sha256(body.encode()).hexdigest()
