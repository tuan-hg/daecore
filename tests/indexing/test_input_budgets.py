"""Adversarial inputs are refused before allocation, copying or publication."""
import tracemalloc

import pytest

from daecore import input_budget, source_capture
from daecore.admission.discovery import DiscoveryContentSnapshotStore
from daecore.input_budget import InputBudgetExceeded
from daecore.parsers import auto


def test_text_allocation_budget_is_checked_before_the_first_read(tmp_path, monkeypatch):
    path = tmp_path / 'large.txt'
    path.write_bytes(b'x' * 1024)
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 1024)
    monkeypatch.setattr(source_capture.os, 'read', lambda *_: pytest.fail('oversized input was read'))
    with pytest.raises(InputBudgetExceeded, match='large.txt.*allocation'):
        auto.parse_auto_outcome(path, 'docs', {}, tmp_path)


def test_json_format_cap_applies_before_snapshot_copy(tmp_path, monkeypatch):
    path = tmp_path / 'large.json'
    with path.open('wb') as stream:
        stream.truncate(input_budget.JSON_MAX_INPUT_BYTES + 1)
    store = DiscoveryContentSnapshotStore()
    root = store._root
    monkeypatch.setattr(source_capture.os, 'read', lambda *_: pytest.fail('oversized JSON was read'))
    with pytest.raises(InputBudgetExceeded, match='large.json.*format'):
        store.freeze_source_plan(tmp_path, {'docs': (path,)})
    assert store.closed and not root.exists()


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
        with pytest.raises(InputBudgetExceeded, match=r'record\..*budget'):
            auto.parse_auto_outcome(path, 'docs', {}, tmp_path)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Refusal must precede the large amplification, not just notice it later.
    assert peak < 12 * 1024 * 1024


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
    from daecore.parsers import builtin

    path = tmp_path / 'wide.csv'
    large_row = ','.join('x' for _ in range(1000)) + '\n'
    path.write_text('heading\n' + large_row, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 32 * 1024)
    reader = builtin.csv.reader

    def guarded_reader(lines, **kwargs):
        def admitted_lines():
            for line in lines:
                assert line != large_row, 'over-budget fields reached CSV allocation'
                yield line
        return reader(admitted_lines(), **kwargs)

    monkeypatch.setattr(builtin.csv, 'reader', guarded_reader)
    with pytest.raises(InputBudgetExceeded, match='wide.csv.*allocation'):
        builtin.parse_csv_records_outcome(path, 'docs', {}, tmp_path)


@pytest.mark.parametrize('operation', ['delta', 'full'])
def test_budget_refusal_preserves_the_served_generation_and_its_rows(
    tmp_path, monkeypatch, operation, generation_publication_authority,
):
    from daecore.retrieval.delta import delta_update_for_file
    from daecore.storage.index.pointer import pointer_path
    from tests.indexing.test_indexer_delta import (
        BODY_A,
        _facet_snapshot,
        _make_config,
        _seed_via_global_core,
        _seeded_index,
        _stub_embedder,
    )

    (tmp_path / 'docs').mkdir()
    path = tmp_path / 'docs/note.md'
    config = _make_config(tmp_path)
    _seeded_index(config, path, f'## Existing\n\n{BODY_A}\n')
    prior_rows = _facet_snapshot(config.index_path)
    pointer = pointer_path(config.index_path)
    prior_pointer = pointer.read_bytes()
    path.write_text('## Changed\n\n' + 'new material ' * 200, encoding='utf-8')
    monkeypatch.setattr(input_budget, 'PARSE_ALLOCATION_BYTES', 1024)
    with _stub_embedder(), pytest.raises(InputBudgetExceeded, match='note.md.*budget'):
        if operation == 'delta':
            delta_update_for_file(config, path)
        else:
            _seed_via_global_core(config)
    assert pointer.read_bytes() == prior_pointer
    assert _facet_snapshot(config.index_path) == prior_rows
