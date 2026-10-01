"""Which citations of native memory become citations of its owned copy on a transfer."""
from __future__ import annotations

import hashlib
import sqlite3
from copy import deepcopy
from datetime import UTC, datetime

import pytest

from daecore.documents import outline_document
from daecore.memory.mirrored_documents import MirroredFile
from daecore.memory.records.citations import (
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
    build_note_citation_entry,
)
from daecore.memory.records.schema import memory_id
from daecore.transfer.citations import CitationConversion, OwnedCopy
from daecore.transfer.contracts import TransferRefusal
from tests._helpers.annotations import make_annotation
from tests._helpers.evidence_ids import imp_ref
from tests._helpers.records import make_record

WORDS = 'Prefer Decimal for money, never a binary float.'
NOTE_FILE = f'{WORDS}\n'
QUOTE = 'never a binary float'
NATIVE = imp_ref('decimal note')
NOW = datetime(2026, 9, 23, tzinfo=UTC)
OWNED = OwnedCopy(memory_id(WORDS), {'incarnation_id': 'a' * 32, 'content_revision': 'b' * 64}, WORDS)


def _file(text: str = NOTE_FILE) -> MirroredFile:
    return MirroredFile(
        'imported:codex', 'raw_memories.md', hashlib.sha256(text.encode()).hexdigest(),
        outline_document(text, markdown=True),
    )


def _mirror() -> CitationTarget:
    mirrored = _file()
    return CitationTarget(id=NATIVE, content=WORDS, document=DocumentTarget(
        scope=mirrored.scope, path=mirrored.path, outline=mirrored.outline,
        input_digest=mirrored.digest, near=WORDS,
    ))


@pytest.fixture(autouse=True)
def _close_connections(monkeypatch):
    connections = []
    connect = sqlite3.connect

    def opened(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', opened)
    yield
    for connection in connections:
        connection.close()


def _conversion(file: MirroredFile | None) -> CitationConversion:
    conversion = CitationConversion(sqlite3.connect(':memory:'))
    conversion.capture(NATIVE, file)
    conversion.offer(NATIVE, OWNED)
    return conversion


def test_a_citation_that_would_repeat_one_the_owner_already_makes_keeps_its_locator() -> None:
    record = make_record('Money handling follows the decimal rule.')
    owned = CitationTarget(id=OWNED.target_id, content=OWNED.content, binding=dict(OWNED.binding))
    record.citations = [
        build_citation_entry(source_record=record, target=target, source_quote=None, target_quote=QUOTE, now=NOW)
        for target in (owned, _mirror())
    ]
    payload = record.to_dict()
    conversion = _conversion(_file())
    conversion.observe_record(payload)
    conversion.decide()

    assert conversion.record(payload)['citations'] == payload['citations']


def test_an_unchanged_note_converts_a_citation_the_owner_does_not_already_make() -> None:
    record = make_record('Money handling follows the decimal rule.')
    record.citations = [
        build_citation_entry(source_record=record, target=_mirror(), source_quote=None, target_quote=QUOTE, now=NOW),
    ]
    payload = record.to_dict()
    for file, converts in ((_file(), True), (_file(f'{WORDS} Round half to even.\n'), False), (None, False)):
        conversion = _conversion(file)
        conversion.observe_record(payload)
        conversion.decide()
        (entry,) = conversion.record(payload)['citations']
        assert (entry['target_id'] == OWNED.target_id) is converts
        if converts:
            assert entry['target_binding'] == OWNED.binding
            assert WORDS.encode()[entry['target_span'][0]:entry['target_span'][1]] == QUOTE.encode()


def test_a_body_citation_of_native_memory_that_becomes_the_citing_memory_keeps_its_locator() -> None:
    """A memory never cites itself: when the cited note folds into the very
    memory citing it, the citation keeps its locator, in the record and in the
    history that replays to it alike."""
    record = make_record(WORDS)
    assert record.id == OWNED.target_id
    (entry,) = record.citations = [
        build_citation_entry(source_record=record, target=_mirror(), source_quote=None, target_quote=QUOTE, now=NOW),
    ]
    payload = record.to_dict()
    history = {
        'event_type': 'citations_changed', 'record_id': record.id,
        'metadata': {'added': [entry], 'removed': [], 'reasserted': []},
    }
    conversion = _conversion(_file())
    conversion.observe_record(payload)
    conversion.observe_event(history, incarnations={record.id: str(record.incarnation_id)})
    conversion.decide()

    assert conversion.record(payload)['citations'] == [entry]
    assert conversion.event(history)['metadata']['added'] == [entry]


def test_two_different_citations_of_one_note_both_convert() -> None:
    """Only citations that would become the same citation collide; a different
    source quote makes a different citation of the same owned copy."""
    record = make_record('Money handling follows the decimal rule, and so does rounding.')
    record.citations = [
        build_citation_entry(source_record=record, target=_mirror(), source_quote=source, target_quote=QUOTE, now=NOW)
        for source in ('the decimal rule', 'so does rounding')
    ]
    payload = record.to_dict()
    conversion = _conversion(_file())
    conversion.observe_record(payload)
    conversion.decide()

    converted = conversion.record(payload)['citations']
    assert [entry['target_id'] for entry in converted] == [OWNED.target_id, OWNED.target_id]
    assert len({entry['edge_id'] for entry in converted}) == 2


@pytest.mark.parametrize('surface', ['active', 'archived', 'annotated', 'annotation_edited'])
@pytest.mark.parametrize('field', ['event_id', 'revision'])
@pytest.mark.parametrize('damage', ['missing', None, 'None'])
def test_a_note_citation_converts_only_with_its_note_identity(surface, field, damage) -> None:
    note = make_annotation('The mirror says so.')
    note['citations'] = [build_note_citation_entry(
        annotation_event_id=note['event_id'], revision=note['revision'], content=note['content'],
        target=_mirror(), source_quote=None, target_quote=QUOTE, now=NOW,
    )]
    if damage == 'missing':
        note.pop(field)
    else:
        note[field] = damage
    if surface in {'active', 'archived'}:
        key = 'annotations' if surface == 'active' else 'annotations_stale'
        payload = {'id': make_record('A noted memory.').id, 'incarnation_id': 'c' * 32, 'metadata': {key: [note]}}

        def observe(conversion):
            conversion.observe_record(payload)

        def rewrite(conversion):
            return conversion.record(payload)
    else:
        metadata = {key: value for key, value in note.items() if key != 'event_id'}
        payload = {'event_type': surface, 'metadata': metadata}
        if 'event_id' in note:
            if surface == 'annotated':
                payload['event_id'] = note['event_id']
            else:
                metadata['annotation_event_id'] = note['event_id']

        def observe(conversion):
            conversion.observe_event(payload, incarnations={})

        def rewrite(conversion):
            return conversion.event(payload)
    before = deepcopy(payload)

    # A note whose citations stay as written is carried without judging it.
    unchanged = _conversion(None)
    observe(unchanged)
    unchanged.decide()
    assert rewrite(unchanged) == before

    converting = _conversion(_file())
    observe(converting)
    with pytest.raises(TransferRefusal) as refused:
        converting.decide()
    assert refused.value.code == 'source_state_inconsistent'
    assert payload == before


@pytest.mark.parametrize('history_first', [False, True])
def test_reasserted_edge_does_not_rebind_its_older_modified_support(history_first):
    record = make_record('Money handling follows the decimal rule.')
    earlier = _file(f'{WORDS} Earlier advice has since changed.\n')
    old_target = CitationTarget(id=NATIVE, content=WORDS, document=DocumentTarget(
        scope=earlier.scope, path=earlier.path, outline=earlier.outline, input_digest=earlier.digest, near=WORDS,
    ))
    old = build_citation_entry(source_record=record, target=old_target, source_quote=None, target_quote=QUOTE, now=NOW)
    current = build_citation_entry(source_record=record, target=_mirror(), source_quote=None, target_quote=QUOTE, now=NOW)
    assert old['edge_id'] == current['edge_id'] and old['target_binding'] != current['target_binding']
    record.citations = [current]
    payload = record.to_dict()
    history = {'event_type': 'citations_changed', 'record_id': record.id,
               'metadata': {'added': [old], 'removed': [], 'reasserted': []}}
    conversion = _conversion(_file())
    observe = (
        lambda: conversion.observe_record(payload),
        lambda: conversion.observe_event(history, incarnations={record.id: record.incarnation_id}),
    )
    for step in reversed(observe) if history_first else observe:
        step()
    conversion.decide()
    assert conversion.record(payload)['citations'] == [current]
    assert conversion.event(history)['metadata']['added'] == [old]


def test_encrypted_staging_keeps_files_and_assertion_history_off_the_python_heap(tmp_path):
    import gc
    import tracemalloc

    from daecore.transfer.snapshot import SenderStaging

    path = tmp_path / 'staging.db'
    staging = SenderStaging(path, b't' * 32)
    try:
        conversion = staging.citations
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            for number in range(40):
                text = f'Private captured file {number}.\n' + 'source words ' * 10_000
                captured = MirroredFile('src_' + 'a' * 32, f'{number}.txt', hashlib.sha256(text.encode()).hexdigest(),
                                        outline_document(text, markdown=False))
                native_id = imp_ref(f'first {number}')
                conversion.capture(native_id, captured)
                conversion.capture(imp_ref(f'second {number}'), captured)
                conversion.offer(native_id, OwnedCopy(memory_id(text), OWNED.binding, text))
                target = CitationTarget(native_id, text, document=DocumentTarget(
                    captured.scope, captured.path, captured.outline, captured.digest,
                ))
                source = make_record(f'Review captured file {number}.')
                source.citations = [build_citation_entry(source_record=source, target=target, source_quote=None,
                                                       target_quote=f'Private captured file {number}.', now=NOW)]
                conversion.observe_record(source.to_dict())
            del text, captured, target, source
            # Every retained version remains eligible, so the decision must
            # read all of them rather than stopping at one unavailable target.
            conversion.capture(NATIVE, _file())
            conversion.offer(NATIVE, OWNED)
            record = make_record('A citation with a long retained history.')
            entry = build_citation_entry(source_record=record, target=_mirror(), source_quote=None,
                                         target_quote=QUOTE, now=NOW)
            for number in range(4_000):
                version = {**entry, 'target_binding': {**entry['target_binding'], 'prefix': f'{number} ' + 'p' * 120}}
                conversion.observe_record({**record.to_dict(), 'citations': [version]})
            del version
            gc.collect()
            retained = tracemalloc.get_traced_memory()[0] - before
            assert retained < 1_000_000, f'{retained} Python bytes retained for staged files/history'
            tracemalloc.reset_peak()
            conversion.decide()
            peak = tracemalloc.get_traced_memory()[1] - before
            assert peak < 4_000_000, f'{peak} Python bytes needed while deciding staged citations'
        finally:
            tracemalloc.stop()
        assert staging._conn.execute('SELECT count(*) FROM citation_files').fetchone()[0] == 41
        assert staging._conn.execute('SELECT count(*) FROM citation_native_files').fetchone()[0] == 81
        assert staging._conn.execute('SELECT count(*) FROM citation_assertions').fetchone()[0] == 4_040
        assert staging._conn.execute('SELECT count(*) FROM citation_decisions').fetchone()[0] == 41
        staging.commit()
        assert not path.read_bytes().startswith(b'SQLite format 3')
        assert b'Private captured file' not in path.read_bytes()
        staging.discard_members()
        assert staging._conn.execute("SELECT count(*) FROM sqlite_master WHERE name GLOB 'citation_*'").fetchone()[0] == 0
    finally:
        staging.close()


def test_failed_citation_staging_setup_closes_the_database(tmp_path, monkeypatch):
    from daecore.storage.database import encrypted
    from daecore.transfer.snapshot import SenderStaging

    opened = []
    original = encrypted.open_encrypted_db

    class FailingConnection:
        def __init__(self, connection):
            self.connection = connection

        def execute(self, statement, *args):
            if statement.startswith('CREATE TABLE citation_copies'):
                raise OSError('staging disk is full')
            return self.connection.execute(statement, *args)

        def __getattr__(self, name):
            return getattr(self.connection, name)

    def open_failing(*args, **kwargs):
        connection = original(*args, **kwargs)
        opened.append(connection)
        return FailingConnection(connection)

    monkeypatch.setattr(encrypted, 'open_encrypted_db', open_failing)
    with pytest.raises(OSError, match='staging disk is full'):
        SenderStaging(tmp_path / 'failed.db', b'f' * 32)
    try:
        with pytest.raises(Exception, match='closed database'):
            opened[0].execute('SELECT 1')
    finally:
        opened[0].close()
