"""SQLCipher compatibility spike tests."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPIKE = ROOT / 'scripts' / 'sqlcipher_spike.py'


def _load_spike_module():
    spec = importlib.util.spec_from_file_location('sqlcipher_spike', SPIKE)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_spike_reports_missing_sqlcipher_driver_as_scoped_down_decision(tmp_path):
    """No SQLCipher driver is a completed spike outcome, not a traceback."""
    mod = _load_spike_module()

    def missing_driver():
        raise mod.SpikeDependencyError('sqlcipher driver unavailable')

    result = mod.run_spike(tmp_path, sqlcipher_driver_loader=missing_driver)

    assert result.status == 'failed'
    assert result.reason == 'sqlcipher_driver_unavailable'
    assert result.assurance_scope == 'unavailable_without_sqlcipher'
    assert result.checks['sqlcipher_driver'] == 'missing'
    assert 'install a SQLCipher DB-API driver' in result.next_action


def test_spike_result_json_is_operator_readable(tmp_path):
    """The CLI/report body must be stable enough to paste into docs."""
    mod = _load_spike_module()

    def missing_driver():
        raise mod.SpikeDependencyError('sqlcipher driver unavailable')

    result = mod.run_spike(tmp_path, sqlcipher_driver_loader=missing_driver)
    payload = json.loads(result.to_json())

    assert payload['schema_version'] == 1
    assert payload['status'] == 'failed'
    assert payload['reason'] == 'sqlcipher_driver_unavailable'
    assert payload['assurance_scope'] == 'unavailable_without_sqlcipher'
    assert payload['checks']['sqlcipher_driver'] == 'missing'


class _FakeCursor:
    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeSqliteVec:
    @staticmethod
    def load(_conn):
        return None

    @staticmethod
    def serialize_float32(values):
        return bytes(str(values), 'utf-8')


class _FakeConnection:
    def __init__(self, module, path):
        self._module = module
        self._path = path
        self._state = module.states.setdefault(path, {'rows': 0})

    def execute(self, sql, _params=None):
        if sql.startswith('PRAGMA key'):
            return _FakeCursor(None)
        if sql == 'PRAGMA journal_mode=WAL':
            return _FakeCursor(('wal',))
        if sql.startswith('CREATE VIRTUAL TABLE'):
            return _FakeCursor(None)
        if sql.startswith('INSERT INTO vec_chunks'):
            self._state['rows'] += 1
            return _FakeCursor(None)
        if sql.startswith('SELECT rowid, distance FROM vec_chunks'):
            return _FakeCursor((1, 0.0))
        if sql.startswith('SELECT count(*) FROM vec_chunks'):
            if self._module.corrupt_backup_reopen and 'backup' in self._path:
                return _FakeCursor((0,))
            return _FakeCursor((self._state['rows'],))
        raise AssertionError(f'unexpected SQL: {sql}')

    def commit(self):
        return None

    def backup(self, other):
        other._state['rows'] = self._state['rows']

    def close(self):
        return None


class _FakeDriverModule:
    def __init__(self, *, corrupt_backup_reopen=False):
        self.states = {}
        self.corrupt_backup_reopen = corrupt_backup_reopen

    def connect(self, path):
        return _FakeConnection(self, path)


def test_spike_fails_when_backup_cannot_be_reopened(tmp_path):
    mod = _load_spike_module()
    fake_module = _FakeDriverModule(corrupt_backup_reopen=True)
    driver = mod.DriverInfo('fake-sqlcipher', fake_module, 'fake-4')

    result = mod.run_spike(
        tmp_path,
        sqlcipher_driver_loader=lambda: driver,
        sqlite_vec_loader=lambda: _FakeSqliteVec,
    )

    assert result.status == 'failed'
    assert result.reason == 'sqlcipher_stack_incompatible'
    assert result.checks['backup_restore'] == 'pending'
