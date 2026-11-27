"""Which citations of native memory become citations of its owned copy on a transfer."""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime

import pytest

from daecore.documents.outline import outline_document
from daecore.memory.mirrored_documents import MirroredFile
from daecore.memory.records.citations import (
    CitationTarget,
    DocumentTarget,
    build_citation_entry,
)
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES, memory_id
from daecore.transfer.citations import CitationConversion, OwnedCopy
from tests._helpers.evidence_ids import imp_ref
from tests._helpers.records import make_record

WORDS = 'Prefer Decimal for money, never a binary float.'
NOTE_FILE = f'{WORDS}\n'
QUOTE = 'never a binary float'
NATIVE = imp_ref('decimal note')
# Where the native memory's own words lie in NOTE_FILE.
PLACE = (0, len(WORDS.encode()))
NOW = datetime(2026, 9, 23, tzinfo=UTC)
OWNED = OwnedCopy(memory_id(WORDS), {'incarnation_id': 'a' * 32, 'content_revision': 'b' * 64}, WORDS)


def _file(text: str = NOTE_FILE) -> MirroredFile:
    return MirroredFile(
        'imported:codex', 'MEMORY.md', hashlib.sha256(text.encode()).hexdigest(),
        outline_document(text, markdown=True),
    )


def _mirror() -> CitationTarget:
    mirrored = _file()
    return CitationTarget(id=NATIVE, content=WORDS, document=DocumentTarget(
        scope=mirrored.scope, path=mirrored.path, outline=mirrored.outline,
        input_digest=mirrored.digest, passage=PLACE,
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
    conversion.capture(NATIVE, file, PLACE)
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


def test_a_citation_keeps_its_locator_once_the_cited_memory_no_longer_holds_its_quote() -> None:
    """Two memories of one section say the same thing under a heading that holds the quoted word. The cited one
    loses the word, which its neighbour still holds with the same words around it: nothing proves the citation
    against the cited memory's own words, so it keeps its locator rather than pointing at the copied heading."""
    lead, tail = 'These words stay the same around it, ' * 2, ' and these words follow it again.'
    first, second = f'Alpha. {lead}needle{tail}', f'Beta. {lead}needle{tail}'
    before = f'# Notes\n\n## needle\n\n{first}\n\n{second}\n'
    after = before.replace(second, second.replace('needle', 'pin'))
    cited, moved = _file(before), _file(after)

    def place(text, words):
        start = text.encode().index(words.encode())
        return start, start + len(words.encode())

    record = make_record('Beta keeps the needle.')
    target = CitationTarget(id=NATIVE, content=second, document=DocumentTarget(
        scope=cited.scope, path=cited.path, outline=cited.outline, input_digest=cited.digest,
        passage=place(before, second),
    ))
    record.citations = [build_citation_entry(source_record=record, target=target, source_quote=None,
                                             target_quote='needle', now=NOW)]
    payload = record.to_dict()
    remaining = second.replace('needle', 'pin')
    copy = f'# Notes\n\n## needle\n\n{remaining}'
    conversion = CitationConversion(sqlite3.connect(':memory:'))
    conversion.capture(NATIVE, moved, place(after, remaining))
    conversion.offer(NATIVE, OwnedCopy(memory_id(copy), OWNED.binding, copy))
    conversion.observe_record(payload)
    conversion.decide()

    assert conversion.record(payload)['citations'] == payload['citations']


def test_import_packer_bounds_allow_own_words_and_exclude_the_neighbours_identical_quote():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split

    from daecore.chunking.counter import CompositeTotalTokenCounter
    from daecore.chunking.import_packer import pack_import
    from daecore.documents.import_markdown import read_import_markdown

    chars = Tokenizer(WordLevel(vocab={'?': 0}, unk_token='?'))
    chars.pre_tokenizer = Split('', behavior='isolated')
    meter = CompositeTotalTokenCounter(encoders={'chars': chars}, artifact_sha256={'chars': 'a'})
    around = 'words on either side ' * 3

    def placed(quote):
        text = f'## needle\r\n\r\nÉ. {around}needle {around}\r\n\r\nB. {around}{quote} {around}\r\n'
        file = read_import_markdown(text.encode('utf-16'), 'MEMORY.md')
        packed = pack_import(file, counter=meter, offset_tokenizer='chars', max_total_tokens=180,
                             member_byte_limit=MAX_MEMORY_CONTENT_BYTES)
        earlier, cited = packed.members
        assert earlier.words_end < cited.words_start and 'needle' in earlier.content[earlier.header_length:]
        return MirroredFile('imported:codex', 'MEMORY.md', file.document.input_digest.hex(), file.outline), cited

    original, member = placed('needle')
    record = make_record('Keep the second observation.')
    target = CitationTarget(id=NATIVE, content=member.content, document=DocumentTarget(
        scope=original.scope, path=original.path, outline=original.outline, input_digest=original.digest,
        passage=(member.words_start, member.words_end)))
    record.citations = [build_citation_entry(source_record=record, target=target, source_quote=None,
                                             target_quote='needle', now=NOW)]
    payload = record.to_dict()
    # One unambiguous occurrence in the owned copy on both replays. Only
    # the cited member's file interval can decide whether the support stands.
    words = member.content[member.header_length:]
    copy = OwnedCopy(memory_id(words), OWNED.binding, words)
    for quote, converts in [('needle', True), ('pin', False)]:
        current, member = placed(quote)
        assert 'needle' in member.content[:member.header_length]
        conversion = CitationConversion(sqlite3.connect(':memory:'))
        conversion.capture(NATIVE, current, (member.words_start, member.words_end))
        conversion.offer(NATIVE, copy)
        conversion.observe_record(payload)
        conversion.decide()
        entry, = conversion.record(payload)['citations']
        assert entry['target_id'] == (copy.target_id if converts else NATIVE)


@pytest.mark.parametrize('history_first', [False, True])
def test_reasserted_edge_does_not_rebind_its_older_modified_support(history_first):
    record = make_record('Money handling follows the decimal rule.')
    earlier = _file(f'{WORDS} Earlier advice has since changed.\n')
    old_target = CitationTarget(id=NATIVE, content=WORDS, document=DocumentTarget(
        scope=earlier.scope, path=earlier.path, outline=earlier.outline, input_digest=earlier.digest, passage=PLACE,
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
    from contextlib import closing

    from daecore.storage.database import open_encrypted_db
    from daecore.transfer.snapshot import ExportStaging

    path = tmp_path / 'staging.db'
    staging = ExportStaging(path, b't' * 32)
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
                whole = (0, len(text.encode()))
                conversion.capture(native_id, captured, whole)
                conversion.capture(imp_ref(f'second {number}'), captured, whole)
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
            conversion.capture(NATIVE, _file(), PLACE)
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
        staging.commit()
        with closing(open_encrypted_db(path, b't' * 32, mode='recovery-ro')) as db:
            assert db.execute('SELECT count(*) FROM citation_files').fetchone()[0] == 41
            assert db.execute('SELECT count(*) FROM citation_native_files').fetchone()[0] == 81
            assert db.execute('SELECT count(*) FROM citation_assertions').fetchone()[0] == 4_040
            assert db.execute('SELECT count(*) FROM citation_decisions').fetchone()[0] == 41
        assert not path.read_bytes().startswith(b'SQLite format 3')
        assert b'Private captured file' not in path.read_bytes()
        staging.discard_members()
        with closing(open_encrypted_db(path, b't' * 32, mode='recovery-ro')) as db:
            assert db.execute("SELECT count(*) FROM sqlite_master WHERE name GLOB 'citation_*'").fetchone()[0] == 0
    finally:
        staging.close()


def test_failed_citation_staging_setup_closes_the_database(tmp_path, monkeypatch):
    from daecore.storage import database
    from daecore.transfer.snapshot import ExportStaging

    opened = []
    original = database.open_encrypted_db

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

    monkeypatch.setattr(database, 'open_encrypted_db', open_failing)
    with pytest.raises(OSError, match='staging disk is full'):
        ExportStaging(tmp_path / 'failed.db', b'f' * 32)
    try:
        with pytest.raises(Exception, match='closed database'):
            opened[0].execute('SELECT 1')
    finally:
        opened[0].close()
