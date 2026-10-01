"""Rename maps carry baseline entries through moves without admitting growth."""
from __future__ import annotations

import json

import pytest

from tests.architecture import (
    _census,
    _import_graph,
    _renames,
    test_hygiene_ratchets,
    test_import_edges,
    test_import_loops,
    test_private_crossings,
    test_private_reach,
)


def _map(tmp_path, **sections) -> _renames.RenameMap:
    path = tmp_path / 'renames.json'
    path.write_text(json.dumps(sections), encoding='utf-8')
    return _renames.load(path)


def _baseline(tmp_path, monkeypatch, module, recorded) -> object:
    path = tmp_path / 'baseline.json'
    path.write_text(json.dumps(recorded), encoding='utf-8')
    monkeypatch.setattr(module, 'BASELINE_PATH', path)
    return path


def _read(path) -> object:
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.mark.parametrize('sections', [
    {'moved': {}},
    {'modules': ['daecore.a']},
    {'modules': {'daecore.a': []}},
    {'names': {'daecore.a._x': 'daecore.b._x'}},
])
def test_malformed_maps_are_refused(tmp_path, sections):
    with pytest.raises(ValueError):
        _map(tmp_path, **sections)


def test_writer_arguments_accept_only_write_with_an_optional_map(tmp_path):
    path = tmp_path / 'renames.json'
    path.write_text('{"modules": {"daecore.a": "daecore.b"}}', encoding='utf-8')

    assert _renames.writer_arguments(['--write'], 'usage') is _renames.EMPTY
    assert _renames.writer_arguments(['--write', '--rename', str(path)], 'usage').module(
        'daecore.a') == ('daecore.b',)
    with pytest.raises(SystemExit):
        _renames.writer_arguments(['--rename', str(path)], 'usage')


@pytest.mark.parametrize(('recorded', 'current', 'moves', 'growth'), [
    (['a'], ['a'], {}, []),
    (['a'], ['a1', 'a2'], {'a': ('a1', 'a2')}, ['a2']),
    (['a', 'b'], ['ab'], {'a': ('ab',), 'b': ('ab',)}, []),
    (['a', 'a'], ['a', 'a', 'a'], {}, ['a']),
    # 'x' must move from the first entry to the second for both to fit.
    (['p', 'q'], ['x', 'y'], {'p': ('x', 'y'), 'q': ('x',)}, []),
])
def test_each_recorded_entry_accounts_for_one_current_entry(recorded, current, moves, growth):
    unaccounted = _renames.unaccounted(recorded, current, lambda entry: moves.get(entry, (entry,)))

    assert unaccounted == growth


def _pairs(tmp_path, monkeypatch, recorded, current):
    path = tmp_path / 'pairs.json'
    path.write_text(json.dumps(recorded), encoding='utf-8')
    monkeypatch.setattr(test_import_loops, 'PAIRS_PATH', path)
    monkeypatch.setattr(_import_graph, 'deferred_package_loop_pairs', lambda: current)
    return path


def test_a_moved_loop_member_is_recorded_and_a_split_one_stays_in_one_part(tmp_path, monkeypatch):
    path = _baseline(tmp_path, monkeypatch, test_import_loops, {
        'daemon': ['daecore.daemon.lock', 'daecore.daemon.pidfile'],
    })
    _pairs(tmp_path, monkeypatch, [], [])
    moved = {'daemon': ['daecore.daemon.pidfile'], 'storage': ['daecore.storage.process_lock']}
    monkeypatch.setattr(_import_graph, 'loops_by_package', lambda: moved)

    assert test_import_loops.write_baseline(
        _map(tmp_path, modules={'daecore.daemon.lock': 'daecore.storage.process_lock'}),
    ) == 0
    assert _read(path) == moved

    split = {'daemon': ['daecore.daemon.pidfile'],
             'storage': ['daecore.storage.lock_a', 'daecore.storage.lock_b']}
    monkeypatch.setattr(_import_graph, 'loops_by_package', lambda: split)
    renames = _map(tmp_path, modules={
        'daecore.storage.process_lock': ['daecore.storage.lock_a', 'daecore.storage.lock_b'],
    })

    assert test_import_loops.write_baseline(renames) == 1
    assert _read(path) == moved


def test_a_renamed_package_pair_keeps_its_place_and_a_split_one_cannot_double(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, test_import_loops, {})
    monkeypatch.setattr(_import_graph, 'loops_by_package', lambda: {})
    path = _pairs(tmp_path, monkeypatch, ['operations->cli'], ['retrieval->cli'])
    renames = _map(tmp_path, pairs={'operations->cli': 'retrieval->cli'})

    assert test_import_loops.write_baseline(renames) == 0
    assert _read(path) == ['retrieval->cli']

    _pairs(tmp_path, monkeypatch, ['retrieval->cli'], ['retrieval->cli', 'retrieval->server'])
    split = _map(tmp_path, pairs={'retrieval->cli': ['retrieval->cli', 'retrieval->server']})
    assert test_import_loops.write_baseline(split) == 1


def test_merged_crossings_keep_every_consumer_and_one_seam(tmp_path, monkeypatch):
    path = _baseline(tmp_path, monkeypatch, test_private_crossings, {
        'daecore.storage.a': {'_open': {'seam': 'storage', 'consumers': ['daecore.cli.x']}},
        'daecore.storage.b': {'_open': {'seam': 'storage', 'consumers': ['daecore.server.y']}},
    })
    renames = _map(tmp_path, modules={
        'daecore.storage.a': 'daecore.storage.database',
        'daecore.storage.b': 'daecore.storage.database',
    })
    monkeypatch.setattr(_census, 'private_crossings_by_owner', lambda: {
        'daecore.storage.database': {'_open': ['daecore.cli.x', 'daecore.server.y']},
    })

    assert test_private_crossings.write_baseline(renames) == 0
    assert _read(path) == {'daecore.storage.database': {
        '_open': {'seam': 'storage', 'consumers': ['daecore.cli.x', 'daecore.server.y']},
    }}


def test_merged_crossings_from_different_seams_are_refused(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, test_private_crossings, {
        'daecore.storage.a': {'_open': {'seam': 'storage', 'consumers': ['daecore.cli.x']}},
        'daecore.storage.b': {'_open': {'seam': 'memory', 'consumers': ['daecore.cli.x']}},
    })
    renames = _map(tmp_path, modules={
        'daecore.storage.a': 'daecore.storage.database',
        'daecore.storage.b': 'daecore.storage.database',
    })
    monkeypatch.setattr(_census, 'private_crossings_by_owner', lambda: {
        'daecore.storage.database': {'_open': ['daecore.cli.x']},
    })

    assert test_private_crossings.write_baseline(renames) == 1


def test_a_split_consumer_may_keep_a_crossing_in_one_part(tmp_path, monkeypatch):
    _baseline(tmp_path, monkeypatch, test_private_crossings, {
        'daecore.retrieval.indexer': {
            '_stale': {'seam': 'retrieval', 'consumers': ['daecore.server.watcher']},
        },
    })
    renames = _map(tmp_path, modules={
        'daecore.server.watcher': ['daecore.server.watch', 'daecore.server.events'],
    })
    monkeypatch.setattr(_census, 'private_crossings_by_owner', lambda: {
        'daecore.retrieval.indexer': {'_stale': ['daecore.server.events', 'daecore.server.watch']},
    })

    assert test_private_crossings.write_baseline(renames) == 1


def test_private_reach_names_follow_their_module_or_an_explicit_name_move(tmp_path, monkeypatch):
    path = _baseline(tmp_path, monkeypatch, test_private_reach, {
        'daecore.config.loader': ['_build_config'], 'daecore.storage': ['_check_model_allowed'],
    })
    renames = _map(
        tmp_path,
        modules={'daecore.config.loader': 'daecore.config.authority'},
        names={'daecore.storage:_check_model_allowed': 'daecore.storage.policy:_check'},
    )
    monkeypatch.setattr(test_private_reach, '_current', lambda: {
        'daecore.config.authority': {'_build_config': ['tests/test_config.py']},
        'daecore.storage.policy': {'_check': ['tests/test_storage.py']},
    })

    assert test_private_reach.write_baseline(renames) == 0
    assert _read(path) == {
        'daecore.config.authority': ['_build_config'], 'daecore.storage.policy': ['_check'],
    }


def test_a_moved_source_file_carries_its_reverse_edge_to_its_new_package(tmp_path, monkeypatch):
    path = _baseline(tmp_path, monkeypatch, test_import_edges, {
        'setup->cli': ['setup/cli.py', 'setup/other.py'],
        'operations->backup': ['operations/recovery.py'],
    })
    renames = _map(
        tmp_path,
        files={'src/daecore/setup/cli.py': 'src/daecore/workspace/cli_bridge.py'},
        pairs={'operations->backup': 'operations->storage'},
    )
    moved = {
        'operations->storage': ['operations/recovery.py'],
        'setup->cli': ['setup/other.py'],
        'workspace->cli': ['workspace/cli_bridge.py'],
    }
    monkeypatch.setattr(_census, 'reverse_function_local_edges', lambda: moved)

    assert test_import_edges.write_baseline(renames) == 0
    assert _read(path) == moved

    monkeypatch.setattr(_census, 'reverse_function_local_edges', lambda: {
        **moved, 'workspace->cli': ['workspace/cli_bridge.py', 'workspace/cli_more.py'],
    })
    split = _map(tmp_path, files={
        'src/daecore/workspace/cli_bridge.py': [
            'src/daecore/workspace/cli_bridge.py', 'src/daecore/workspace/cli_more.py',
        ],
    })
    assert test_import_edges.write_baseline(split) == 1


def test_a_moved_test_file_keeps_its_recorded_size_and_never_rises(tmp_path, monkeypatch):
    baseline = tmp_path / 'test_file_lines.json'
    baseline.write_text(json.dumps({
        'tests/old/test_big.py': 1500, 'tests/test_shrunk.py': 1400,
    }), encoding='utf-8')
    monkeypatch.setattr(test_hygiene_ratchets, '_BASELINE_PATH', baseline)
    monkeypatch.setattr(_census, 'physical_line_counts', lambda: {
        'tests/new/test_big.py': 1600, 'tests/test_shrunk.py': 1300,
    })

    test_hygiene_ratchets.write_baseline(
        _map(tmp_path, files={'tests/old/test_big.py': 'tests/new/test_big.py'}),
    )

    assert json.loads(baseline.read_text(encoding='utf-8')) == {
        'tests/new/test_big.py': 1500, 'tests/test_shrunk.py': 1300,
    }
