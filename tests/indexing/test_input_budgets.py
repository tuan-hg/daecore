"""Adversarial inputs are refused before allocation, copying or publication.

A file over its own limit is left out as unsupported; a shared budget stops the build.
"""
import re
import time
import tracemalloc

import pytest

from daecore import input_budget, source_capture
from daecore.input_budget import DocumentLimitExceeded
from daecore.parsers import auto

pytestmark = pytest.mark.usefixtures("index_and_store_write_authority", "model_free_release")


def test_text_allocation_budget_is_checked_before_the_first_read(tmp_path, monkeypatch):
    path = tmp_path / 'large.txt'
    path.write_bytes(b'x' * 1024)
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 1024)
    monkeypatch.setattr(source_capture.os, 'read', lambda *_: pytest.fail('oversized input was read'))
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
    assert outcome.reason == 'parser allocation limit exceeded (1,024 bytes)'


@pytest.mark.parametrize(('limit', 'value', 'cause'), [
    ('PARSE_SECONDS', -1.0, 'time_limit'),
    ('PARSE_WORK_UNITS', 10, 'file_limit'),
])
def test_a_parser_limit_says_whether_time_or_the_bytes_stopped_it(tmp_path, monkeypatch, limit, value, cause):
    path = tmp_path / 'notes.md'
    path.write_text('# Notes\n\n' + 'Words of a note. ' * 200 + '\n', encoding='utf-8')
    monkeypatch.setattr(input_budget, limit, value)
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    # Both read as the existing routes report them; only the cause tells a deadline from the file's own bytes.
    assert (outcome.disposition, outcome.chunks, outcome.cause) == ('unsupported', [], cause)


def test_an_oversized_json_source_is_refused_before_reading(tmp_path, monkeypatch):
    path = tmp_path / 'large.json'
    with path.open('wb') as stream:
        stream.truncate(input_budget.JSON_MAX_INPUT_BYTES + 1)
    monkeypatch.setattr(source_capture.os, 'read', lambda *_: pytest.fail('oversized JSON was read'))
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert (outcome.disposition, outcome.reason) == ('unsupported', 'input byte limit exceeded (16 MiB)')


def test_a_long_pause_while_copying_an_input_does_not_exhaust_a_snapshot_deadline(tmp_path, monkeypatch):
    path, copy = tmp_path / 'notes.md', tmp_path / 'copy'
    data = b'z' * (96 * 1024)
    path.write_bytes(data)
    read, clock = source_capture.os.read, time.monotonic
    elapsed = 0

    def paused_read(fd, size):
        nonlocal elapsed
        block = read(fd, size)
        elapsed = 31 * 60
        return block

    with monkeypatch.context() as patch, copy.open('xb') as target:
        patch.setattr(source_capture.os, 'read', paused_read)
        patch.setattr(time, 'monotonic', lambda: clock() + elapsed)
        captured = source_capture.capture_source(path, root=tmp_path, destination=target)
    assert captured.size == len(data) and copy.read_bytes() == data


@pytest.mark.parametrize('body', [
    '# ' + 'title' * 100 + '\n\n' + '## Part\n\nEvidence.\n\n' * 500,
    '{"' + 'path' * 300 + '": [' + ','.join('1' for _ in range(2000)) + ']}',
    '```' + 'language' * 740 + '\n' + 'x\n' * 6000 + '```\n',
], ids=['repeated-title', 'repeated-json-pointer', 'near-full-fence-frame'])
def test_small_inputs_cannot_expand_past_the_shared_parser_budget(tmp_path, monkeypatch, body):
    path = tmp_path / ('record.json' if body.startswith('{') else 'record.md')
    path.write_text(body, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 2 * 1024 * 1024)
    tracemalloc.start()
    try:
        outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert (outcome.disposition, outcome.chunks) == ('unsupported', [])
    assert re.fullmatch(r'parser \w+ limit exceeded \(.+\)', outcome.reason)
    # Refusal must precede the large amplification, not just notice it later.
    assert peak < 12 * 1024 * 1024


_GUIDE = '# Guide\n\n' + ''.join(f'## Part {n}\n\nEvidence for part {n} of the café guide.\n\n' for n in range(40))




def test_each_file_of_a_build_parses_under_its_own_budget(tmp_path, monkeypatch):
    """Files that each fit the parser budget are not refused for fitting it only one at a time."""
    from contextlib import closing

    from daecore.storage.index import connections, file_ledger
    from tests.indexing.test_ledger_candidate import _Workspaces

    path = tmp_path / 'sample.md'
    path.write_text(_GUIDE, encoding='utf-8')
    with input_budget.parsing_budget(path) as budget:
        single = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert single.chunks
    monkeypatch.setattr(input_budget, 'PARSE_OBJECTS', 2 * (input_budget.PARSE_OBJECTS - budget.objects))
    work = _Workspaces(tmp_path, {'ws-a': {f'{n}.md': _GUIDE.encode() for n in range(6)}})
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
    assert len(rows) == 6
    assert all(row.verdict == 'indexed' and row.passage_count > 0 for row in rows.values())


def test_numeric_unicode_and_long_authored_labels_do_not_crash_geometry():
    from daecore.chunking.geometry import HybridChunkGeometry
    from tests.chunking.test_geometry import _CharacterCounter

    geometry = HybridChunkGeometry(counter=_CharacterCounter(), max_total_tokens=10000)
    for label in ['²/³', '9' * 5000 + '/1', '000/1']:
        content = f'segment: {label}'
        rows = geometry.canonicalize([{'content': content, 'source_path': 'record.jsonl'}])
        assert [row['content'] for row in rows] == [content]


@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_overlong_integer_is_reported_as_malformed(tmp_path, suffix):
    path = tmp_path / f'number.{suffix}'
    path.write_text('{"number":' + '9' * 5000 + '}\n', encoding='utf-8')
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert outcome.malformed_records == 1 and not outcome.chunks


def test_csv_cell_allocation_is_reserved_before_the_standard_parser_receives_the_line(tmp_path, monkeypatch):
    import csv

    from daecore.parsers import builtin

    path = tmp_path / 'wide.csv'
    large_row = ','.join('x' for _ in range(1000)) + '\n'
    path.write_text('heading\n' + large_row, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 32 * 1024)
    reader = csv.reader

    def guarded_reader(lines, **kwargs):
        def admitted_lines():
            for line in lines:
                assert line != large_row, 'over-budget fields reached CSV allocation'
                yield line
        return reader(admitted_lines(), **kwargs)

    monkeypatch.setattr(csv, 'reader', guarded_reader)
    with pytest.raises(DocumentLimitExceeded, match='wide.csv.*allocation'):
        builtin.parse_csv_records_outcome(path, 'docs', {}, tmp_path)




@pytest.mark.parametrize('operation', ['edit', 'refresh'])
def test_a_parser_byte_limit_withdraws_only_the_affected_file(tmp_path, monkeypatch, operation):
    from contextlib import closing

    from daecore.storage.index import connections, file_ledger
    from tests._helpers.watching import apply_file_turn
    from tests.indexing.test_ledger_candidate import _note, _Workspaces

    work = _Workspaces(tmp_path, {'ws-a': {'note.md': _note('Before'), 'small.md': _note('Small')}})
    source = work.roots['ws-a'] / 'docs' / 'note.md'
    work.write('ws-a', 'note.md', b'## Changed\n\n' + b'new material ' * 200)
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 4096)
    if operation == 'edit':
        apply_file_turn(work.workspace('ws-a').config, source)
    else:
        work.full_build()
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        assert {row[0] for row in conn.execute('SELECT source_path FROM chunks')} == {'docs/small.md'}
    assert rows['docs/note.md'].verdict == 'left_out'
    assert rows['docs/small.md'].verdict == 'indexed'
