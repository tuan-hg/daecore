r"""A mirrored memory keeps its identity while the file around it is edited.

Daecore does not own these notes; it reflects a file somebody else edits. Every
test here asks one question: after an ordinary edit to that file, is this still
the same memory as far as everything pointing at it is concerned?

Identity is minted once and then decided by matching the file against what this
installation already holds: the same heading, the same words, the same words
under a renamed heading, or, while the file keeps its shape, the same position.
Every case imports a consented Codex memory file for real, edits it, and imports
it again. The one stored shape no import writes, a mirror whose position is
missing or unreadable, is installed exactly between the two imports.

Windows note: run with ``--basetemp C:\tmp\daecore-pytest -p no:cacheprovider``,
like the rest of the native-import coverage.
"""
from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import _config, _grant_consent, _in_file_order, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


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

    def sync(self, body: str) -> list:
        (self.memories / self.FILE).write_text(body, encoding='utf-8')
        source = discover_native_memory_sources(self.home)[0]
        import_native_memory_sources(self.config, [source])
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
            annotate_record(store, record_id, content=note, model=None, **kwargs,
                expected_revisions=reviewed_revisions(store, record_id),
            )
        finally:
            store.close()

    def install_position(self, record_id: str, position) -> None:
        """Store a mirror's position as no import writes it."""
        from tests._helpers.memory_state import set_exact_record_state

        store = MemoryStore(self.config)
        try:
            record = store.get(record_id)
            record.metadata['_daecore_chunk_index'] = position
            set_exact_record_state(store, [record])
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


@pytest.mark.parametrize('position', [None, 'unknown'])
def test_an_unknown_stored_position_can_match_words_but_cannot_claim_a_slot(mirror, position):
    (record,) = mirror.sync('A retained passage.\n')
    mirror.install_position(record.id, position)
    (same,) = mirror.sync('A retained passage.\n')
    assert same.id == record.id

    mirror.install_position(record.id, position)
    (changed,) = [item for item in mirror.sync('An unrelated new passage.\n') if 'unrelated' in item.content]
    assert changed.id != record.id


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
    first = [record.id for record in _in_file_order(mirror.sync(copy + '\n' + copy))]

    grown = {
        record.id: record.metadata['_daecore_chunk_index']
        for record in mirror.sync(copy + '\n' + copy + '\n' + copy)
    }

    assert [grown[record_id] for record_id in first] == [0, 1]


def test_a_new_copy_cannot_reuse_the_identity_of_a_matched_passage(mirror):
    (original,) = mirror.sync('## Note\n\nRepeated line.\n')

    copies = _in_file_order(mirror.sync('## Note\n\nRepeated line.\n\n## Note\n\nRepeated line.\n'))

    assert [record.id == original.id for record in copies] == [True, False]


def test_a_genuinely_new_passage_does_not_steal_a_stored_identity(mirror):
    """A file that grew has one more memory, not one renamed memory."""
    (record,) = mirror.sync('## A\n\nFirst.\n')

    grown = _ids_by_section(mirror.sync('## A\n\nFirst.\n\n## B\n\nSecond.\n'))

    assert grown['## A'] == record.id
    assert grown['## B'] != record.id


def test_an_edited_source_file_keeps_its_memory_and_its_note(mirror) -> None:
    """One real import, twice, over a file somebody edited in between."""
    (record,) = mirror.sync('Use Decimal for money.\n')
    mirror.annotate(record.id, 'Confirmed against the ledger.')
    with closing(MemoryStore(mirror.config)) as store:
        reviewed = store.observe(record.id)

    (same,) = mirror.sync('Use Decimal for money, never a binary float.\n')

    assert same.id == record.id, 'the edit did not orphan the memory'
    # The note described the OLD wording, so it is archived rather than left
    # qualifying words its author never read -- but it is still attached, and
    # before this it was lost with the identity.
    assert [note['content'] for note in same.metadata.get('annotations_stale', [])] == [
        'Confirmed against the ledger.'
    ]
    from daecore.memory.correction import annotate_record
    from daecore.memory.records.revisions import MemoryRevisionError

    with closing(MemoryStore(mirror.config)) as store:
        assert store.observe(record.id).memory_revision != reviewed.memory_revision
        with pytest.raises(MemoryRevisionError) as refused:
            annotate_record(store, record.id, content='An annotation based on the old source.',
                            expected_revisions={record.id: reviewed.memory_revision})
        assert refused.value.code == 'memory_changed'
        assert store.get(record.id).to_dict() == same.to_dict()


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
    from daecore.memory.records.citations import CitationInput

    body = 'Use Decimal for currency.\n\n### Detail\n\nAudit monthly.\n'
    text = '# Guide\n\n## First\n\n' + body + '\n## Second\n\n' + body
    records = mirror.sync(text)
    [original] = [record for record in records if '## First' in record.content]
    mirror.annotate(original.id, 'Check the first section.', citations=(
        CitationInput(original.id, target_quote='First'),
    ))
    refreshed = {record.id: record for record in mirror.sync(text.replace('# Guide', '# Handbook'))}[original.id]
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


def test_a_note_added_during_refresh_is_preserved(mirror, monkeypatch) -> None:
    (record,) = mirror.sync('Use Decimal for money.\n')
    read = MemoryStore.get
    added = []

    def annotate_after_the_refresh_reads(store, record_id):
        found = read(store, record_id)
        # The refresh reads the stored passage first and saves it later under
        # the store lock; the note lands between the two.
        if record_id == record.id and not added:
            added.append(True)
            mirror.annotate(record.id, 'Added while the refresh was running.')
        return found

    monkeypatch.setattr(MemoryStore, 'get', annotate_after_the_refresh_reads)
    (same,) = mirror.sync('Use Decimal for money, never a binary float.\n')
    assert added
    assert [note['content'] for note in same.metadata['annotations_stale']] == [
        'Added while the refresh was running.'
    ]


@pytest.mark.parametrize('quoted', [False, True])
def test_source_preparation_leaves_writes_free_and_rechecks_notes_added_during_it(mirror, monkeypatch, quoted):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from daecore.documents import outline
    from daecore.memory.records.citations import CitationInput

    original, edited = '# Money\n\nUse Decimal for money.\n', '# Currency\n\nUse Decimal for money.\n'
    (record,) = mirror.sync(original)
    mirror.annotate(record.id, 'First note.', citations=(CitationInput(record.id, target_quote='Use Decimal for money.'),))
    entered, release = threading.Event(), threading.Event()
    prepare = outline.outline_document
    preparations = []

    def held_source(text, *args, **kwargs):
        if text == edited:
            preparations.append(True)
            entered.set()
            assert release.wait(5)
        return prepare(text, *args, **kwargs)

    monkeypatch.setattr(outline, 'outline_document', held_source)
    with ThreadPoolExecutor(2) as callers:
        refreshed = callers.submit(copy_context().run, mirror.sync, edited)
        try:
            assert entered.wait(3)
            if quoted:
                # A new citation requires the file to match the stored source.
                # An editor can restore that version while preparation holds
                # the newer capture, then reinstate its edit before publication.
                (mirror.memories / mirror.FILE).write_text(original, encoding='utf-8')
            note = callers.submit(copy_context().run, mirror.annotate, record.id, 'Added during preparation.',
                                  citations=(CitationInput(record.id, target_quote='Decimal'),) if quoted else ())
            note.result(timeout=2)
        finally:
            if quoted:
                (mirror.memories / mirror.FILE).write_text(edited, encoding='utf-8')
            release.set()
        (same,) = refreshed.result(timeout=5)
    assert preparations == [True]
    assert [note['content'] for note in same.metadata['annotations']] == ['First note.', 'Added during preparation.']
    assert not same.metadata.get('annotations_stale')


def test_unannotated_or_unchanged_native_records_do_not_prepare_source_words(mirror, monkeypatch):
    from daecore.documents import outline
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    with monkeypatch.context() as fault:
        fault.setattr(outline, 'outline_document', lambda *_a, **_k: pytest.fail('unneeded source preparation'))
        (changed,) = mirror.sync('# Currency\n\nUse Decimal for money.\n')
    assert changed.id == record.id
    mirror.annotate(record.id, 'A quoted note.', citations=(CitationInput(record.id, target_quote='Decimal'),))
    with monkeypatch.context() as fault:
        fault.setattr(outline, 'outline_document', lambda *_a, **_k: pytest.fail('unneeded source preparation'))
        (unchanged,) = mirror.sync('# Currency\n\nUse Decimal for money.\n')
    assert [note['content'] for note in unchanged.metadata['annotations']] == ['A quoted note.']


def test_failed_quote_preparation_preserves_the_record_and_retry_can_finish(mirror, monkeypatch):
    from contextlib import closing

    from daecore.memory.records import citations
    from daecore.memory.records.citations import CitationInput

    (record,) = mirror.sync('# Money\n\nUse Decimal for money.\n')
    mirror.annotate(record.id, 'Keep this note.', citations=(CitationInput(record.id, target_quote='Decimal'),))
    with closing(MemoryStore(mirror.config)) as store:
        before = store.get(record.id).to_dict()
        events = [event.to_dict() for event in store.subject_events_for_record(record.id)]
    (mirror.memories / mirror.FILE).write_text('# Currency\n\nUse Decimal for money.\n', encoding='utf-8')

    def unavailable(*_args, **_kwargs):
        raise OSError('quote preparation interrupted')

    sources = [discover_native_memory_sources(mirror.home)[0]]
    with monkeypatch.context() as fault:
        fault.setattr(citations, 'quote_span', unavailable)
        failed = import_native_memory_sources(mirror.config, sources)
    assert len(failed.errors) == 1 and 'quote preparation interrupted' in failed.errors[0]
    with closing(MemoryStore(mirror.config)) as store:
        assert store.get(record.id).to_dict() == before
        assert [event.to_dict() for event in store.subject_events_for_record(record.id)] == events
    recovered = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert not recovered.errors and recovered.records_updated == 1
    with closing(MemoryStore(mirror.config)) as store:
        changed = store.get(record.id)
        assert 'Currency' in changed.content
        assert [note['content'] for note in changed.metadata['annotations']] == ['Keep this note.']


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
    assert same.metadata['_daecore_content_hash'] != sibling.metadata['_daecore_content_hash']
    assert [note['content'] for note in same.metadata['annotations']] == ['The backup rule is confirmed.']


def test_a_refresh_earlier_than_the_retained_state_keeps_the_prior_body_notes_and_events(mirror):
    """A refresh whose clock reads earlier than the retained state is refused
    whole. The retained state is stamped ahead of the clock to get there."""
    from contextlib import closing
    from copy import deepcopy
    from datetime import timedelta

    from daecore.memory.records.citations import CitationInput
    from tests._helpers.memory_state import set_exact_record_state

    quote = 'Use Decimal for money.'
    (original,) = mirror.sync(f'# Money\n\n{quote}\n')
    mirror.annotate(original.id, 'Confirmed.', citations=(CitationInput(original.id, target_quote=quote),))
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


def test_refresh_parses_its_own_capture_and_refuses_a_source_changed_meanwhile(mirror, monkeypatch):
    from contextlib import closing, contextmanager

    from daecore import file_read
    from daecore.parsers import auto

    (record,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    mirror.annotate(record.id, 'Keep the source claim.')
    with closing(MemoryStore(mirror.config)) as store:
        before = store.get(record.id).to_dict()
    path = mirror.memories / mirror.FILE
    path.write_text('# Money\n\nUse Decimal for currency. Audit monthly.\n', encoding='utf-8')
    sources = [discover_native_memory_sources(mirror.home)[0]]
    parse, open_file = auto.parse_auto_capture, file_read.open_checked_regular
    reads = []

    @contextmanager
    def counted(opened, *args, **kwargs):
        with open_file(opened, *args, **kwargs) as descriptor:
            if opened == path:
                assert kwargs.get('root') == mirror.memories
                reads.append(opened)
            yield descriptor

    def changed_while_parsed(filepath, data, *args, **kwargs):
        filepath.write_bytes(data.replace(b'Decimal', b'dollars'))
        return parse(filepath, data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(file_read, 'open_checked_regular', counted)
        patch.setattr(auto, 'parse_auto_capture', changed_while_parsed)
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
def test_refresh_uses_the_captured_file_when_parsing_fails(mirror, monkeypatch, failure):
    from contextlib import closing

    from daecore.parsers import auto

    (original,) = mirror.sync('# Money\n\nUse Decimal for currency.\n')
    body = '# Money\n\nUse Decimal for currency. Audit monthly.\n'
    path = mirror.memories / mirror.FILE
    path.write_bytes(body.encode())

    def failed_parse(*_args, **_kwargs):
        raise failure('transient parser failure')

    with monkeypatch.context() as patch:
        patch.setattr(auto, 'parse_auto_capture', failed_parse)
        report = import_native_memory_sources(mirror.config, [discover_native_memory_sources(mirror.home)[0]])
    assert not report.errors and report.records_updated == 1
    with closing(MemoryStore(mirror.config)) as store:
        record = store.get(original.id)
        assert record.content == body.strip()
        assert record.metadata['_daecore_content_hash'] == 'sha256:' + hashlib.sha256(body.encode()).hexdigest()
