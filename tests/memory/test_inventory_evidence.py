"""Inventory evidence blocks: lifecycle, annotations, usage, projection health.

The projection block is the one that earns its place operationally: the index
is a derived projection of the store, so `projectable` and `indexed_rows`
must agree. A silent divergence there is how a published generation drops a
population without any error surfacing.
"""
from __future__ import annotations

from daecore.cli.memory_commands import _inventory_evidence_rows
from daecore.memory.inventory import _projection_health


def _rows(report):
    return {label: value for _mark, label, value in
            _inventory_evidence_rows(report, arrow='->')}


def test_projection_mismatch_is_reported_loudly_with_a_fix():
    rows = _rows({'projection': {
        'projectable_records': 1189, 'indexed_rows': 882, 'missing_from_index': 307,
    }})
    assert 'Projection' in rows
    assert '307 MISSING' in rows['Projection']
    assert 'daecore refresh' in rows['Projection']


def test_stale_index_rows_are_also_reported_as_a_projection_mismatch():
    rows = _rows({'projection': {
        'projectable_records': 7,
        'indexed_rows': 9,
        'missing_from_index': 0,
        'extra_in_index': 2,
    }})

    assert '2 EXTRA' in rows['Projection']
    assert 'daecore refresh' in rows['Projection']


def test_projection_mismatch_reports_missing_and_stale_rows_together():
    rows = _rows({'projection': {
        'projectable_records': 7,
        'indexed_rows': 7,
        'missing_from_index': 1,
        'extra_in_index': 1,
    }})

    assert '1 MISSING' in rows['Projection']
    assert '1 EXTRA' in rows['Projection']


def test_projection_row_appears_even_when_healthy():
    """Reporting only on mismatch restores the blind spot this row closes."""
    rows = _rows({'projection': {
        'projectable_records': 1189, 'indexed_rows': 1189, 'missing_from_index': 0,
    }})
    assert 'Projection' in rows
    assert 'MISSING' not in rows['Projection']
    assert '1189 indexed' in rows['Projection']


def test_unavailable_index_is_stated_not_guessed():
    rows = _rows({'projection': {
        'projectable_records': 12, 'indexed_rows': None, 'missing_from_index': None,
    }})
    assert 'index unavailable' in rows['Projection']


def test_annotation_classes_are_named():
    rows = _rows({'annotations': {
        'annotated_records': 7,
        'unannotated_current': 1183,
        'by_class': {'grounded': 2, 'confirmed': 3, 'conflicts_with': 2},
    }})
    assert 'confirmed 3' in rows['Annotated']
    assert '1183 untested' in rows['Annotated']


def test_silent_blocks_are_omitted_when_they_carry_no_signal():
    rows = _rows({
        'lifecycle': {'retired_revisions': 0, 'retired_by_correction': 0,
                      'current_corrections': 0},
        'annotations': {'annotated_records': 0, 'unannotated_current': 5,
                        'by_class': {}},
        'usage': {'recalled': 0, 'successfully_used': 0, 'validated': 0,
                  'conflicted': 0, 'inert': 0},
    })
    assert rows == {}, 'a young store should not render empty evidence rows'


def test_an_older_report_shape_renders_instead_of_raising():
    assert _rows({}) == {}


def test_lifecycle_and_usage_surface_their_counts():
    rows = _rows({
        'lifecycle': {
            'retired_revisions': 211,
            'retired_by_correction': 209,
            'current_corrections': 21,
            'retired_with_successor': 209,
            'current_correction_results': 21,
        },
        'usage': {'recalled': 567, 'successfully_used': 0, 'validated': 0,
                  'conflicted': 1, 'inert': 623,
                  'current': {
                      'recalled_records': 567,
                      'recall_count_total': 19160,
                      'successfully_used_records': 0,
                      'successful_use_count_total': 0,
                      'validated_records': 0,
                      'validated_use_count_total': 0,
                      'conflicted_records': 1,
                      'conflict_count_total': 2,
                      'inert_records': 623,
                  },
                  'retained': {
                      'records': 1878,
                      'recalled_records': 599,
                      'recall_count_total': 46660,
                      'successfully_used_records': 0,
                      'successful_use_count_total': 0,
                      'validated_records': 0,
                      'validated_use_count_total': 0,
                      'conflicted_records': 5,
                      'conflict_count_total': 6,
                  }},
    })
    assert '21 current records with correction provenance' in rows['Lifecycle']
    assert '209 linked to replacements' in rows['Lifecycle']
    assert '19,160 on current records' in rows['Usage']
    assert '46,660 across retained history' in rows['Usage']
    assert '567 / 1,240 current records' not in rows['Usage']
    assert '623 inert' in rows['Usage']


def test_projection_health_reads_the_live_committed_wal_snapshot(monkeypatch):
    """A normal serving WAL must not turn projection telemetry unavailable."""
    opened: dict[str, object] = {}

    class _Cursor:
        @staticmethod
        def fetchall():
            return [(f'm-{index}',) for index in range(7)]

    class _Connection:
        @staticmethod
        def execute(_sql):
            return _Cursor()

        @staticmethod
        def close():
            return None

    def _open(path, **kwargs):
        opened['path'] = path
        opened.update(kwargs)
        return _Connection()

    monkeypatch.setattr(
        'daecore.config.load_config',
        lambda: type('Config', (), {'index_path': 'index.db'})(),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.index_exists', lambda _path: True,
    )
    monkeypatch.setattr('daecore.storage.open_db_readonly', _open)

    health = _projection_health({f'm-{index}' for index in range(9)})

    assert opened['allow_wal'] is True
    assert health == {
        'projectable_records': 9,
        'indexed_rows': 7,
        'missing_from_index': 2,
        'extra_in_index': 0,
    }


def test_projection_health_detects_equal_count_identity_drift(monkeypatch):
    """One missing row plus one stale row must not cancel out as healthy."""

    class _Cursor:
        @staticmethod
        def fetchone():
            return (1,)

        @staticmethod
        def fetchall():
            return [('m-stale',)]

    class _Connection:
        @staticmethod
        def execute(_sql):
            return _Cursor()

        @staticmethod
        def close():
            return None

    monkeypatch.setattr(
        'daecore.config.load_config',
        lambda: type('Config', (), {'index_path': 'index.db'})(),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.index_exists', lambda _path: True,
    )
    monkeypatch.setattr(
        'daecore.storage.open_db_readonly',
        lambda *_args, **_kwargs: _Connection(),
    )

    health = _projection_health({'m-live'})

    assert health['projectable_records'] == 1
    assert health['indexed_rows'] == 1
    assert health['missing_from_index'] == 1
    assert health['extra_in_index'] == 1


def test_projection_health_honors_the_callers_configured_index(monkeypatch):
    opened: dict[str, object] = {}

    class _Cursor:
        @staticmethod
        def fetchall():
            return [('m-live',)]

    class _Connection:
        @staticmethod
        def execute(_sql):
            return _Cursor()

        @staticmethod
        def close():
            return None

    monkeypatch.setattr(
        'daecore.config.load_config',
        lambda: (_ for _ in ()).throw(AssertionError('default config must not load')),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.index_exists', lambda _path: True,
    )

    def _open(path, **kwargs):
        opened['path'] = path
        opened.update(kwargs)
        return _Connection()

    monkeypatch.setattr('daecore.storage.open_db_readonly', _open)

    health = _projection_health({'m-live'}, index_path='custom-index.db')

    assert opened['path'] == 'custom-index.db'
    assert health['missing_from_index'] == 0
    assert health['extra_in_index'] == 0
