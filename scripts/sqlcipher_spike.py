#!/usr/bin/env python
"""Validate the sqlite-vec + WAL + SQLCipher compatibility stack.

This is a compatibility risk spike, not production storage integration. It
returns a structured decision body even when the local machine lacks a
SQLCipher DB-API driver, because that absence is itself the ship-scope signal
for the encrypted-storage workstream.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType


class SpikeDependencyError(RuntimeError):
    """Raised when a required optional dependency is unavailable."""


@dataclass(frozen=True)
class DriverInfo:
    """DB-API module selected for the SQLCipher probe."""

    name: str
    module: ModuleType
    cipher_version: str


@dataclass
class SpikeResult:
    """Operator-readable result for the SQLCipher compatibility spike."""

    status: str
    reason: str
    assurance_scope: str
    checks: dict[str, str]
    next_action: str
    detail: str = ''
    driver: str | None = None
    schema_version: int = 1

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _scalar(conn, sql: str):
    row = conn.execute(sql).fetchone()
    if row is None:
        return None
    return row[0]


def _driver_cipher_version(module: ModuleType) -> str | None:
    try:
        conn = module.connect(':memory:')
        try:
            value = _scalar(conn, 'PRAGMA cipher_version')
            return str(value) if value else None
        finally:
            conn.close()
    except Exception:
        return None


def load_sqlcipher_driver() -> DriverInfo:
    """Return the first available SQLCipher-capable DB-API module."""
    tried: list[str] = []
    for module_name in ('pysqlcipher3.dbapi2', 'sqlcipher3'):
        tried.append(module_name)
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cipher_version = _driver_cipher_version(module)
        if cipher_version:
            return DriverInfo(module_name, module, cipher_version)

    # Some Python builds expose SQLCipher through stdlib sqlite3. Most do not,
    # but probing it keeps the script portable across distro-packaged builds.
    tried.append('sqlite3')
    cipher_version = _driver_cipher_version(sqlite3)
    if cipher_version:
        return DriverInfo('sqlite3', sqlite3, cipher_version)

    raise SpikeDependencyError(
        'No SQLCipher-capable DB-API driver found; tried ' + ', '.join(tried)
    )


def load_sqlite_vec() -> ModuleType:
    try:
        return importlib.import_module('sqlite_vec')
    except ImportError as exc:
        raise SpikeDependencyError('sqlite_vec is not importable') from exc


def _connect_with_key(driver: DriverInfo, db_path: Path, key: bytes):
    conn = driver.module.connect(str(db_path))
    conn.execute(f"PRAGMA key = \"x'{key.hex()}'\"")
    return conn


def _assert_vec_table_readable(conn, sqlite_vec: ModuleType, *, expected_rows: int) -> None:
    sqlite_vec.load(conn)
    count = int(_scalar(conn, 'SELECT count(*) FROM vec_chunks') or 0)
    if count != expected_rows:
        raise RuntimeError(f'expected {expected_rows} vec row(s), saw {count}')


def _assert_vector_match(conn, sqlite_vec: ModuleType) -> None:
    row = conn.execute(
        'SELECT rowid, distance FROM vec_chunks '
        'WHERE embedding MATCH ? AND k = 1 ORDER BY distance',
        (sqlite_vec.serialize_float32([1.0, 0.0, 0.0, 0.0]),),
    ).fetchone()
    if row is None or int(row[0]) != 1:
        raise RuntimeError(f'vector query returned wrong top row: {row!r}')


def _verify_backup_restore(
    backup_path: Path,
    *,
    driver: DriverInfo,
    sqlite_vec: ModuleType,
    key: bytes,
) -> None:
    reopened_backup = _connect_with_key(driver, backup_path, key)
    try:
        _assert_vec_table_readable(reopened_backup, sqlite_vec, expected_rows=2)
        _assert_vector_match(reopened_backup, sqlite_vec)
    except RuntimeError as exc:
        raise RuntimeError(f'backup reopen/read failed: {exc}') from exc
    finally:
        reopened_backup.close()


def _run_stack_probe(workdir: Path, driver: DriverInfo, sqlite_vec: ModuleType) -> dict[str, str]:
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = workdir / 'sqlcipher-spike.db'
    backup_path = workdir / 'sqlcipher-spike-backup.db'
    key = hashlib.sha256(b'daecore-sqlcipher-spike-v1').digest()
    checks: dict[str, str] = {
        'sqlcipher_driver': f'ok:{driver.name}:{driver.cipher_version}',
        'sqlite_vec': 'pending',
        'wal_mode': 'pending',
        'vector_match': 'pending',
        'concurrent_read': 'pending',
        'encrypted_reopen': 'pending',
        'backup_restore': 'pending',
    }

    conn = _connect_with_key(driver, db_path, key)
    try:
        journal_mode = str(_scalar(conn, 'PRAGMA journal_mode=WAL') or '').lower()
        if journal_mode != 'wal':
            raise RuntimeError(f'journal_mode did not switch to WAL: {journal_mode!r}')
        checks['wal_mode'] = 'ok'

        sqlite_vec.load(conn)
        checks['sqlite_vec'] = 'ok'
        conn.execute('CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[4] distance_metric=cosine)')
        conn.execute(
            'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
            (1, sqlite_vec.serialize_float32([1.0, 0.0, 0.0, 0.0])),
        )
        conn.execute(
            'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
            (2, sqlite_vec.serialize_float32([0.0, 1.0, 0.0, 0.0])),
        )
        conn.commit()

        _assert_vector_match(conn, sqlite_vec)
        checks['vector_match'] = 'ok'

        reader = _connect_with_key(driver, db_path, key)
        try:
            _assert_vec_table_readable(reader, sqlite_vec, expected_rows=2)
            checks['concurrent_read'] = 'ok'
        finally:
            reader.close()

        backup = _connect_with_key(driver, backup_path, key)
        try:
            if not hasattr(conn, 'backup'):
                raise RuntimeError('driver connection lacks sqlite backup API')
            conn.backup(backup)
            backup.commit()
        finally:
            backup.close()

        _verify_backup_restore(
            backup_path,
            driver=driver,
            sqlite_vec=sqlite_vec,
            key=key,
        )
        checks['backup_restore'] = 'ok'
    finally:
        conn.close()

    reopened = _connect_with_key(driver, db_path, key)
    try:
        _assert_vec_table_readable(reopened, sqlite_vec, expected_rows=2)
        checks['encrypted_reopen'] = 'ok'
    finally:
        reopened.close()

    return checks


def run_spike(
    workdir: str | Path | None = None,
    *,
    sqlcipher_driver_loader: Callable[[], DriverInfo] | None = None,
    sqlite_vec_loader: Callable[[], ModuleType] | None = None,
) -> SpikeResult:
    """Run the compatibility spike and return an operator-readable result."""
    sqlcipher_driver_loader = sqlcipher_driver_loader or load_sqlcipher_driver
    sqlite_vec_loader = sqlite_vec_loader or load_sqlite_vec
    checks: dict[str, str] = {'sqlcipher_driver': 'pending', 'sqlite_vec': 'pending'}

    try:
        driver = sqlcipher_driver_loader()
    except SpikeDependencyError as exc:
        checks['sqlcipher_driver'] = 'missing'
        return SpikeResult(
            status='failed',
            reason='sqlcipher_driver_unavailable',
            assurance_scope='unavailable_without_sqlcipher',
            checks=checks,
            detail=str(exc),
            next_action=(
                'install a SQLCipher DB-API driver such as pysqlcipher3 or '
                'provide a Python sqlite3 build compiled with SQLCipher; rerun '
                'scripts/sqlcipher_spike.py before enabling encrypted assurance storage.'
            ),
        )

    try:
        sqlite_vec = sqlite_vec_loader()
    except SpikeDependencyError as exc:
        checks['sqlcipher_driver'] = f'ok:{driver.name}:{driver.cipher_version}'
        checks['sqlite_vec'] = 'missing'
        return SpikeResult(
            status='failed',
            reason='sqlite_vec_unavailable',
            assurance_scope='unavailable_without_sqlcipher',
            checks=checks,
            detail=str(exc),
            driver=driver.name,
            next_action='Install sqlite-vec in the Daecore runtime and rerun the spike.',
        )

    temp_ctx = None
    if workdir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix='daecore-sqlcipher-spike-')
        workdir_path = Path(temp_ctx.name)
    else:
        workdir_path = Path(workdir)

    try:
        checks = _run_stack_probe(workdir_path, driver, sqlite_vec)
    except Exception as exc:
        if temp_ctx is not None:
            temp_ctx.cleanup()
        checks = {
            'sqlcipher_driver': checks.get(
                'sqlcipher_driver',
                f'ok:{driver.name}:{driver.cipher_version}',
            ),
            'sqlite_vec': checks.get('sqlite_vec', 'ok'),
            'wal_mode': checks.get('wal_mode', 'pending'),
            'vector_match': checks.get('vector_match', 'pending'),
            'concurrent_read': checks.get('concurrent_read', 'pending'),
            'encrypted_reopen': checks.get('encrypted_reopen', 'pending'),
            'backup_restore': checks.get('backup_restore', 'pending'),
        }
        return SpikeResult(
            status='failed',
            reason='sqlcipher_stack_incompatible',
            assurance_scope='unavailable_without_sqlcipher',
            checks=checks,
            detail=f'{type(exc).__name__}: {exc}',
            driver=driver.name,
            next_action=(
                'Treat encrypted assurance evidence and page-checksum detection '
                'as unavailable; choose an alternative encryption path or driver.'
            ),
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return SpikeResult(
        status='passed',
        reason='sqlcipher_stack_compatible',
        assurance_scope='available',
        checks=checks,
        driver=driver.name,
        next_action=(
            'Proceed with encrypted assurance evidence and page-checksum work '
            'using this driver stack.'
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, help='Directory for temporary probe databases')
    args = parser.parse_args(argv)
    result = run_spike(args.workdir)
    print(result.to_json())
    return 0 if result.status == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
