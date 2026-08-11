"""Memory-store versus served-index projection health."""
from __future__ import annotations

from daecore.memory.inventory import _projection_health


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
