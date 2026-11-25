"""Adversarial inputs are refused before allocation, copying or publication.

A file over its own limit is left out as unsupported; a shared budget stops the build.
"""
import re
import tracemalloc

import pytest

from daecore import input_budget, source_capture
from daecore.admission.discovery import DiscoveryContentSnapshotStore
from daecore.input_budget import InputBudgetExceeded, OverLimitInput
from daecore.parsers import auto, source_text_overrides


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


def test_an_oversized_json_source_is_planned_without_a_read_or_a_copy(tmp_path, monkeypatch):
    path = tmp_path / 'large.json'
    with path.open('wb') as stream:
        stream.truncate(input_budget.JSON_MAX_INPUT_BYTES + 1)
    store = DiscoveryContentSnapshotStore()
    root = store._root
    monkeypatch.setattr(source_capture.os, 'read', lambda *_: pytest.fail('oversized JSON was read'))
    try:
        store.freeze_source_plan(tmp_path, {'docs': (path,)})
        assert store.snapshot_for(tmp_path, path) is None and not list(root.glob('*.snapshot'))
        assert [item.rel_path for item in store.source_inventory] == ['large.json']
        with source_text_overrides(store.source_mapping(tmp_path)):
            outcome = auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
        assert (outcome.disposition, outcome.reason) == ('unsupported', 'input byte limit exceeded (16 MiB)')
        # An install plan carries the member to another process without a copy.
        restored = DiscoveryContentSnapshotStore.from_export(
            tmp_path / 'export', store.export_to(tmp_path / 'export'))
        try:
            assert restored.source_inventory == store.source_inventory
            assert list(restored.source_mapping(tmp_path).values()) == [
                OverLimitInput('input byte limit exceeded (16 MiB)')]
        finally:
            restored.close()
    finally:
        store.close()
    assert not root.exists()


def test_snapshot_budget_covers_all_files_and_cleans_partial_work(tmp_path, monkeypatch):
    paths = (tmp_path / 'one.txt', tmp_path / 'two.txt')
    for path in paths:
        path.write_bytes(b'x' * 100)
    monkeypatch.setattr(input_budget, 'CAPTURE_BYTES', 150)
    store = DiscoveryContentSnapshotStore()
    root = store._root
    with pytest.raises(InputBudgetExceeded, match='two.txt.*read budget'):
        store.freeze_source_plan(tmp_path, {'docs': paths})
    assert store.closed and not root.exists()
    assert all(path.read_bytes() == b'x' * 100 for path in paths)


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


def _markdown_workspace(root, files):
    from daecore.config import (
        DEFAULT_EMBED_MODEL,
        DEFAULT_RERANKER_MODEL,
        Config,
        LiveReindexConfig,
        SourceConfig,
    )

    (root / 'docs').mkdir(parents=True)
    for index in range(files):
        (root / 'docs' / f'{index:04}.md').write_text(_GUIDE, encoding='utf-8')
    return Config(
        repo_root=root, config_path=None, index_path=root / 'index.db',
        embedder_model=DEFAULT_EMBED_MODEL, reranker_model=DEFAULT_RERANKER_MODEL,
        sources=(SourceConfig(name='docs', path='docs', files=('*.md',), parser='auto'),),
        live_reindex=LiveReindexConfig(), workspace_id='budget-workspace',
    )


def test_each_file_of_a_complete_list_build_parses_under_its_own_budget(tmp_path, monkeypatch):
    """Files that each fit the parser budget are not refused for fitting it only one at a time."""
    from daecore.retrieval.build.ingest import collect_chunks

    config = _markdown_workspace(tmp_path, 6)
    with input_budget.parsing_budget(tmp_path / 'docs' / '0000.md') as budget:
        single = auto.parse_auto_outcome(tmp_path / 'docs' / '0000.md', 'docs', {}, tmp_path)
    objects = input_budget.PARSE_OBJECTS - budget.objects
    monkeypatch.setattr(input_budget, 'PARSE_OBJECTS', 2 * objects)

    chunks = collect_chunks(config)
    assert len(chunks) == 6 * len(single.chunks)


def test_a_complete_list_build_bounds_the_utf8_text_it_retains(tmp_path, monkeypatch):
    """The list holds every chunk until publication, so its retained text is bounded and refused, not truncated."""
    from daecore.retrieval.build.ingest import collect_chunks

    config = _markdown_workspace(tmp_path, 3)
    characters = sum(len(chunk['content']) for chunk in collect_chunks(config))
    # The text fits as characters; its UTF-8 bytes, which the budget counts, do not.
    monkeypatch.setattr(input_budget, 'RETAINED_OUTPUT_BYTES', characters)
    with pytest.raises(InputBudgetExceeded, match='retained chunk text budget'):
        collect_chunks(config)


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
    with pytest.raises(InputBudgetExceeded, match='wide.csv.*allocation'):
        builtin.parse_csv_records_outcome(path, 'docs', {}, tmp_path)


def _seeded_note(tmp_path):
    from tests.indexing.test_indexer_delta import BODY_A, _make_config, _seeded_index

    (tmp_path / 'docs').mkdir()
    # A second note small enough for every parser limit keeps builds non-empty.
    (tmp_path / 'docs/small.md').write_text('## Small\n\nTiny.\n', encoding='utf-8')
    path = tmp_path / 'docs/note.md'
    config = _make_config(tmp_path)
    _seeded_index(config, path, f'## Existing\n\n{BODY_A}\n')
    return config, path


@pytest.mark.parametrize('operation', ['delta', 'full'])
def test_a_file_over_its_parser_limit_is_left_out_of_delta_and_full_builds(
    tmp_path, monkeypatch, operation, generation_publication_authority,
):
    from daecore.retrieval.delta import delta_update_for_file
    from daecore.storage.index import connections
    from daecore.storage.index.ingestion_reports import read_ingestion_report_anomalies
    from tests.indexing.test_indexer_delta import _seed_via_global_core, _stub_embedder

    def indexed_paths():
        conn = connections.open_db(config.index_path)
        try:
            return {row[0] for row in conn.execute('SELECT source_path FROM chunks WHERE memory_id IS NULL')}
        finally:
            conn.close()

    config, path = _seeded_note(tmp_path)
    assert indexed_paths() == {'docs/note.md', 'docs/small.md'}
    path.write_text('## Changed\n\n' + 'new material ' * 200, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 4096)
    with _stub_embedder():
        if operation == 'delta':
            delta_update_for_file(config, path)
        else:
            _seed_via_global_core(config)
    # The index matches the files: the note's older rows are gone.
    assert indexed_paths() == {'docs/small.md'}
    conn = connections.open_db(config.index_path)
    try:
        anomalies, _ = read_ingestion_report_anomalies(conn)
    finally:
        conn.close()
    assert [(item.source_path, item.parser_disposition, item.reason) for item in anomalies] == [
        ('docs/note.md', 'unsupported', 'parser allocation limit exceeded (4,096 bytes)')]


def test_a_shared_budget_refusal_preserves_the_served_generation_and_its_rows(
    tmp_path, monkeypatch, generation_publication_authority,
):
    from daecore.storage.index.pointer import pointer_path
    from tests.indexing.test_indexer_delta import (
        _projection_snapshot,
        _seed_via_global_core,
        _stub_embedder,
    )

    config, path = _seeded_note(tmp_path)
    prior_rows = _projection_snapshot(config.index_path)
    pointer = pointer_path(config.index_path)
    prior_pointer = pointer.read_bytes()
    path.write_text('## Changed\n\n' + 'new material ' * 200, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'CAPTURE_BYTES', 64)
    with _stub_embedder(), pytest.raises(InputBudgetExceeded, match='note.md.*snapshot read budget'):
        _seed_via_global_core(config)
    assert pointer.read_bytes() == prior_pointer
    assert _projection_snapshot(config.index_path) == prior_rows
