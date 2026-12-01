"""Adversarial inputs are refused before allocation, copying or publication.

A file over its own limit is left out as unsupported; a shared budget stops the build.
"""
import hashlib
import re
import time
import tracemalloc
from types import SimpleNamespace

import pytest

from daecore import input_budget, source_capture
from daecore.documents.readers import file_reader
from daecore.input_budget import DocumentLimitExceeded
from daecore.parsers import auto
from daecore.retrieval import file_ingest
from tests._helpers.chunk_geometry import character_geometry

pytestmark = pytest.mark.usefixtures("index_and_store_write_authority", "model_free_release")


def _read_packed(copy, raw):
    """Read and pack a copy holding ``raw`` as the build reads a text or record file."""
    name = f'docs/{copy.name}'
    return file_ingest.packed_files.read_file(
        file_reader(name, declared=True), copy, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        source=SimpleNamespace(parser_options={}), source_path=name, workspace_id='ws-a', geometry=character_geometry())


@pytest.mark.parametrize(('limit', 'value', 'cause'), [
    ('PARSE_SECONDS', -1.0, 'time_limit'),
    ('PARSE_WORK_UNITS', 10, 'file_limit'),
])
def test_a_parser_limit_says_whether_time_or_the_bytes_stopped_it(tmp_path, monkeypatch, limit, value, cause):
    path = tmp_path / 'notes.html'
    path.write_text('<h1>Notes</h1>\n<p>' + 'Words of a note. ' * 200 + '</p>\n', encoding='utf-8')
    monkeypatch.setattr(input_budget, limit, value)
    outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
    # Both read as the existing routes report them; only the cause tells a deadline from the file's own bytes.
    assert (outcome.disposition, outcome.chunks, outcome.cause) == ('unsupported', [], cause)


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


@pytest.mark.parametrize(('name', 'body', 'refused'), [
    ('record.md', '# ' + 'title' * 100 + '\n\n' + '## Part\n\nEvidence.\n\n' * 500, False),
    ('record.json', '{"' + 'path' * 300 + '": [' + ','.join('1' for _ in range(2000)) + ']}', True),
    ('record.md', '```' + 'language' * 740 + '\n' + 'x\n' * 6000 + '```\n', False),
], ids=['repeated-title', 'repeated-json-pointer', 'near-full-fence-frame'])
def test_small_inputs_cannot_expand_past_the_shared_parser_budget(tmp_path, monkeypatch, name, body, refused):
    raw = body.encode('utf-8')
    copy = tmp_path / name
    copy.write_bytes(raw)
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 2 * 1024 * 1024)
    tracemalloc.start()
    try:
        try:
            read = _read_packed(copy, raw)
        except DocumentLimitExceeded as limit:
            read = limit
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if refused:
        assert re.search(r'parser \w+ limit exceeded \(.+\)', str(read))
    else:
        # A repeated title or fence opener is framed once per passage, within the passage limit.
        assert read.packed.passages and all(len(p.passage.text) <= 1024 for p in read.packed.passages)
    # Refusing or packing stays below a large amplification.
    assert peak < 12 * 1024 * 1024


_GUIDE = '# Guide\n\n' + ''.join(f'## Part {n}\n\nEvidence for part {n} of the café guide.\n\n' for n in range(40))




def test_each_file_of_a_build_parses_under_its_own_budget(tmp_path, monkeypatch):
    """Files that each fit the parser budget are not refused for fitting it only one at a time."""
    from contextlib import closing

    from daecore.storage.index import connections, file_ledger
    from tests.indexing.test_ledger_candidate import _Workspaces

    path = tmp_path / 'sample.md'
    path.write_bytes(_GUIDE.encode())
    with input_budget.parsing_budget(path) as budget:
        single = _read_packed(path, _GUIDE.encode())
    assert single.packed.passages
    monkeypatch.setattr(input_budget, 'PARSE_OBJECTS', 2 * (input_budget.PARSE_OBJECTS - budget.objects))
    work = _Workspaces(tmp_path, {'ws-a': {f'{n}.md': _GUIDE.encode() for n in range(6)}})
    with closing(connections.open_db_readonly(work.served_path())) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
    assert len(rows) == 6
    assert all(row.verdict == 'indexed' and row.passage_count > 0 for row in rows.values())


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
