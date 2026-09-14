"""Cache retirement changes reuse and disk cost, not admission evidence."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing

import pytest

from daecore.admission import cache as module
from daecore.admission.cache import AdmissionCachedDecision, AdmissionDecisionCache, PrototypeCache


def identity(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


DECISION = AdmissionCachedDecision('admit', 'stage3', 'prototype margin 0.42', 0.42, False)
POLICY = '1' * 64


def test_a_missing_decision_cache_is_a_read_only_miss(tmp_path):
    cache = AdmissionDecisionCache(tmp_path / 'absent' / 'decisions.sqlite3')
    assert cache.lookup(identity(0), POLICY) is None
    assert not cache.path.parent.exists()


def test_explicit_prototype_roots_and_selected_homes_do_not_resolve_the_login_home(tmp_path, monkeypatch):
    def unavailable():
        raise AssertionError('an explicit cache location must not resolve the login home')

    monkeypatch.setattr(module, 'home', unavailable)
    custom = PrototypeCache(tmp_path / 'evaluation')
    assert custom.write('one', {'fingerprint': 'one', 'vectors': [1]})
    assert custom.read('one')['vectors'] == [1]
    assert custom.collect(now=time.time() + module.MAX_IDLE_SECONDS + 1)[0].status == 'retained'
    owned = PrototypeCache(owner_home=tmp_path / 'selected-home')
    assert owned.write('one', {'fingerprint': 'one', 'vectors': [1]})
    assert owned.read('one')['vectors'] == [1]
    assert owned.collect(now=time.time() + module.MAX_IDLE_SECONDS + 1)[0].status == 'removed'


@pytest.mark.usefixtures('artifact_prune_authority')
@pytest.mark.parametrize('failure', ['commit', 'vacuum', 'close'])
def test_cache_cleanup_reports_only_committed_removals_through_later_failures(tmp_path, monkeypatch, failure):
    from daecore.storage.janitor import collect_disposable

    owner = tmp_path / 'home'
    now = [1_800_000_000.0]
    cache = AdmissionDecisionCache(owner / 'admission' / 'decisions.sqlite3', clock=lambda: now[0])
    assert cache.store_many(tuple((identity(i), POLICY, DECISION) for i in range(2))) == 2
    now[0] += module.MAX_IDLE_SECONDS + 1
    connect = sqlite3.connect

    class FailingConnection(sqlite3.Connection):
        def commit(self):
            if failure == 'commit':
                raise sqlite3.OperationalError('database is locked')
            return super().commit()

        def execute(self, sql, *args, **kwargs):
            if failure == 'vacuum' and sql.startswith('PRAGMA incremental_vacuum'):
                raise sqlite3.OperationalError('injected compaction failure')
            return super().execute(sql, *args, **kwargs)

        def close(self):
            super().close()
            if failure == 'close':
                raise OSError('injected connection close failure')

    with monkeypatch.context() as fault:
        fault.setattr(sqlite3, 'connect', lambda *args, **kwargs: connect(*args, factory=FailingConnection, **kwargs))
        report = collect_disposable(owner, owner_collections=((cache.path, lambda: (cache.collect(),)),))
    removed = 0 if failure == 'commit' else 2
    assert report['cache_entries_removed'] == removed
    [outcome] = [item for item in report['outcomes'] if item.path == cache.path]
    assert outcome.status == ('deferred' if failure == 'commit' else 'failed')
    assert outcome.entries_removed == removed
    with closing(connect(cache.path)) as connection:
        assert connection.execute('SELECT COUNT(*) FROM decisions_v2').fetchone()[0] == 2 - removed
    records = [json.loads(line) for line in (owner / 'prune_audit.jsonl').read_text().splitlines()]
    if removed:
        [record] = records
        assert record['kind'] == 'cache_entries'
        assert record['reason'].startswith('2 admission decisions removed;')
    else:
        assert records == []


def test_a_corrupt_oversized_cache_row_is_refused_before_decoding(tmp_path, monkeypatch):
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    assert cache.store(identity(0), POLICY, DECISION)
    with closing(sqlite3.connect(cache.path)) as connection, connection:
        connection.execute('UPDATE decisions_v2 SET payload_json = ?', ('x' * (module._MAX_PAYLOAD_BYTES * 2),))
    monkeypatch.setattr(module.json, 'loads', lambda *_args, **_kwargs: pytest.fail('oversized payload reached JSON decoding'))
    assert cache.lookup(identity(0), POLICY) is None


@pytest.mark.parametrize('invalid_time', [float('nan'), float('inf')])
def test_invalid_clocks_do_not_authorize_cache_retirement(tmp_path, invalid_time):
    now = [1_800_000_000.0]
    decisions = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3', clock=lambda: now[0])
    assert decisions.store(identity(0), POLICY, DECISION)
    before = decisions.path.read_bytes()
    now[0] = invalid_time
    assert decisions.collect().status == 'failed'
    assert decisions.path.read_bytes() == before
    prototypes = PrototypeCache(owner_home=tmp_path / 'home')
    payload = {'fingerprint': 'one', 'vectors': [1]}
    assert prototypes.write('one', payload)
    before = prototypes.path_for('one').read_bytes()
    assert prototypes.collect(now=invalid_time)[0].status == 'failed'
    assert prototypes.path_for('one').read_bytes() == before


@pytest.mark.skipif(os.name != 'nt', reason='native Windows directory junctions')
def test_a_managed_prototype_cache_refuses_a_linked_admission_parent(tmp_path):
    import subprocess

    owner, outside = tmp_path / 'home', tmp_path / 'outside'
    owner.mkdir()
    outside.mkdir()
    cache = PrototypeCache(owner_home=owner)
    protected = outside / 'prototype_cache' / cache.path_for('one').name
    protected.parent.mkdir()
    protected.write_text(json.dumps({'fingerprint': 'one', 'vectors': [1]}, sort_keys=True, separators=(',', ':')))
    before = protected.read_bytes()
    link = owner / 'admission'
    def quote(path):
        return "'" + str(path).replace("'", "''") + "'"
    made = subprocess.run([
        'powershell', '-NoProfile', '-NonInteractive', '-Command',
        f'New-Item -ItemType Junction -Path {quote(link)} -Target {quote(outside)} | Out-Null',
    ], capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    assert made.returncode == 0, made.stderr
    try:
        assert cache.read('one') is None
        assert not cache.write('one', {'fingerprint': 'one', 'vectors': [2]})
        assert cache.collect(now=time.time() + module.MAX_IDLE_SECONDS + 1)[0].status == 'failed'
        assert protected.read_bytes() == before
        assert list(protected.parent.iterdir()) == [protected]
    finally:
        link.rmdir()


def test_hot_lookup_reuses_schema_validation_but_rejects_a_later_schema_change(tmp_path, monkeypatch):
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    assert cache.store(identity(0), POLICY, DECISION)
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', traced)
    assert cache.lookup(identity(0), POLICY) == DECISION
    assert not any('CREATE ' in sql or 'ALTER ' in sql or 'sqlite_master' in sql for sql in statements)
    with closing(connect(cache.path)) as connection, connection:
        connection.execute('CREATE TABLE unknown_owner (data TEXT)')
    assert cache.lookup(identity(0), POLICY) is None


def test_a_new_reader_of_a_current_cache_does_not_issue_schema_writes(tmp_path, monkeypatch):
    path = tmp_path / 'decisions.sqlite3'
    assert AdmissionDecisionCache(path).store(identity(0), POLICY, DECISION)
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, 'connect', traced)
    assert AdmissionDecisionCache(path).lookup(identity(0), POLICY) == DECISION
    assert not any('CREATE ' in sql or 'ALTER ' in sql for sql in statements)


@pytest.mark.parametrize('replacement', ['cache', 'foreign', 'corrupt'])
def test_a_replaced_database_cannot_reuse_a_previous_schema_check(tmp_path, replacement):
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    assert cache.store(identity(0), POLICY, DECISION)
    assert cache.lookup(identity(0), POLICY) == DECISION
    fresh = tmp_path / 'replacement.sqlite3'
    if replacement == 'cache':
        successor = AdmissionDecisionCache(fresh)
        assert successor.store(identity(1), POLICY, DECISION)
    elif replacement == 'foreign':
        with closing(sqlite3.connect(fresh)) as connection, connection:
            connection.execute('CREATE TABLE private_notes(body TEXT)')
    else:
        fresh.write_bytes(b'unreadable cache')
    expected = fresh.read_bytes()
    fresh.replace(cache.path)
    assert cache.lookup(identity(0), POLICY) is None
    assert cache.lookup(identity(1), POLICY) == (DECISION if replacement == 'cache' else None)
    if replacement != 'cache':
        assert cache.collect().status == 'failed'
        assert cache.path.read_bytes() == expected


def test_the_database_stays_within_its_physical_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'MAX_CACHE_BYTES', 1024 * 1024)
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    large = AdmissionCachedDecision('admit', 'stage3', 'evidence ' * 500, 0.4, False)
    written = 0
    for index in range(350):
        written += cache.store(identity(index), POLICY, large)
        assert cache.path.stat().st_size <= module.MAX_CACHE_BYTES
    assert written > 200, 'the cache stopped accepting writes near its capacity'
    assert cache.lookup(identity(349), POLICY) == large
    assert cache.lookup(identity(0), POLICY) is None
    assert cache.collect().status in {'retained', 'removed'}
    assert cache.path.stat().st_size <= module.MAX_CACHE_BYTES


def test_capacity_keeps_recent_use_and_eviction_is_an_exact_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(module, 'MAX_CACHE_ENTRIES', 3)
    now = [1_800_000_000.0]
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3', clock=lambda: now[0])
    cache.store_many(tuple((identity(i), POLICY, DECISION) for i in range(3)))
    now[0] += module._USAGE_INTERVAL_SECONDS + 1
    assert cache.lookup(identity(0), POLICY) == DECISION
    now[0] += 10
    assert cache.store(identity(3), POLICY, DECISION)
    hits = cache.lookup_many(tuple(identity(i) for i in range(4)), POLICY)
    assert len(hits) == 3
    assert hits[identity(0)] == hits[identity(3)] == DECISION
    assert all(value == DECISION for value in hits.values())
    missing = set(identity(i) for i in range(4)) - hits.keys()
    assert len(missing) == 1
    assert cache.lookup(missing.pop(), POLICY) is None


def test_expiry_and_compaction_preserve_recent_decisions(tmp_path):
    now = [1_800_000_000.0]
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3', clock=lambda: now[0])
    large = AdmissionCachedDecision('reject', 'stage3', 'junk ' * 1200, -0.4, False)
    assert cache.store_many(tuple((identity(i), POLICY, large) for i in range(1500))) == 1500
    before = cache.path.stat().st_size
    now[0] += module.MAX_IDLE_SECONDS - 1
    assert cache.lookup(identity(0), POLICY) == large
    now[0] += 2
    result = cache.collect()
    assert result.status == 'removed', result
    assert result.bytes_removed > 0
    assert cache.path.stat().st_size < before
    assert cache.lookup(identity(0), POLICY) == large
    assert cache.lookup(identity(1), POLICY) is None


def test_existing_v2_entries_keep_their_exact_payload_and_receive_a_grace_period(tmp_path):
    original = AdmissionDecisionCache(tmp_path / 'producer.sqlite3')
    original.store(identity(0), POLICY, DECISION)
    with original._connect() as connection:
        row = connection.execute('SELECT cache_key, input_sha256, policy_fingerprint, payload_json, payload_sha256 FROM decisions_v2').fetchone()
    legacy = tmp_path / 'legacy.sqlite3'
    with closing(sqlite3.connect(legacy)) as connection, connection:
        connection.execute('CREATE TABLE decisions_v2 (cache_key TEXT PRIMARY KEY, input_sha256 TEXT NOT NULL, policy_fingerprint TEXT NOT NULL, payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL) WITHOUT ROWID')
        connection.execute('INSERT INTO decisions_v2 VALUES (?, ?, ?, ?, ?)', tuple(row))
    now = [1_800_000_000.0]
    cache = AdmissionDecisionCache(legacy, clock=lambda: now[0])
    assert cache.lookup(identity(0), POLICY) == DECISION
    with cache._connect() as connection:
        after = connection.execute('SELECT cache_key, input_sha256, policy_fingerprint, payload_json, payload_sha256 FROM decisions_v2').fetchone()
        assert tuple(after) == tuple(row)
    result = cache.collect()
    assert result.status in {'retained', 'removed'}
    with cache._connect() as connection:
        assert connection.execute('PRAGMA auto_vacuum').fetchone()[0] == 2
    assert cache.lookup(identity(0), POLICY) == DECISION
    now[0] += module.MAX_IDLE_SECONDS + 1
    assert cache.collect().status == 'removed'
    assert cache.lookup(identity(0), POLICY) is None


def test_an_unrecognized_database_is_preserved(tmp_path):
    path = tmp_path / 'decisions.sqlite3'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute('CREATE TABLE user_data (body TEXT)')
        connection.execute("INSERT INTO user_data VALUES ('keep')")
    before = path.read_bytes()
    cache = AdmissionDecisionCache(path)
    assert cache.lookup(identity(0), POLICY) is None
    assert not cache.store(identity(0), POLICY, DECISION)
    assert cache.collect().status == 'failed'
    assert path.read_bytes() == before


def test_busy_cache_defers_without_losing_decisions(tmp_path):
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    assert cache.store(identity(0), POLICY, DECISION)
    connection = sqlite3.connect(cache.path)
    try:
        connection.execute('BEGIN EXCLUSIVE')
        assert cache.collect().status == 'deferred'
    finally:
        connection.rollback()
        connection.close()
    assert cache.lookup(identity(0), POLICY) == DECISION


def test_oversized_evidence_is_left_uncached(tmp_path):
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3')
    value = AdmissionCachedDecision('admit', 'stage3', 'x' * module._MAX_PAYLOAD_BYTES, 0.4, False)
    assert not cache.store(identity(0), POLICY, value)
    assert cache.lookup(identity(0), POLICY) is None


def test_repeated_hits_do_not_rewrite_recent_usage(tmp_path):
    now = [1_800_000_000.0]
    cache = AdmissionDecisionCache(tmp_path / 'decisions.sqlite3', clock=lambda: now[0])
    assert cache.store(identity(0), POLICY, DECISION)
    before = cache.path.read_bytes()
    now[0] += 30
    assert cache.lookup(identity(0), POLICY) == DECISION
    assert cache.path.read_bytes() == before


def test_prototype_limits_keep_recent_entries_and_preserve_unknown_files(monkeypatch):
    monkeypatch.setattr(module, 'MAX_PROTOTYPE_FILES', 2)
    cache = PrototypeCache()
    now = time.time()
    for index in range(4):
        fingerprint = f'prototype-{index}'
        assert cache.write(fingerprint, {'fingerprint': fingerprint, 'vectors': [index]})
        os.utime(cache.path_for(fingerprint), (now - 100 + index, now - 100 + index))
    unknown = cache.root / ('a' * 24 + '.json')
    unknown.write_bytes(b'owned by someone else')
    assert cache.read('prototype-0')['vectors'] == [0]
    results = cache.collect(now=now)
    assert sum(result.status == 'removed' for result in results) == 2
    assert cache.read('prototype-0') is not None
    assert cache.read('prototype-3') is not None
    assert cache.read('prototype-1') is None
    assert unknown.read_bytes() == b'owned by someone else'


def test_an_oversized_prototype_directory_converges_and_keeps_unknown_files():
    cache = PrototypeCache()
    cache.root.mkdir(parents=True)
    for index in range(4100):
        fingerprint = f'old-prototype-{index}'
        cache.path_for(fingerprint).write_text(json.dumps(
            {'fingerprint': fingerprint, 'vectors': [index]},
            sort_keys=True, separators=(',', ':'),
        ))
    unknown = cache.root / ('a' * 24 + '.json')
    unknown.write_bytes(b'\xffunrecognized header')
    for _ in range(4):
        results = cache.collect()
        assert not any(result.status == 'failed' for result in results), results
        if len(tuple(cache.root.glob('*.json'))) <= module.MAX_PROTOTYPE_FILES + 1:
            break
    assert len(tuple(cache.root.glob('*.json'))) == module.MAX_PROTOTYPE_FILES + 1
    assert unknown.read_bytes() == b'\xffunrecognized header'


def test_prototype_byte_and_inactivity_limits_apply_without_vector_loading(monkeypatch):
    cache = PrototypeCache()
    assert cache.write('old', {'fingerprint': 'old', 'vectors': [1] * 100})
    assert cache.write('new', {'fingerprint': 'new', 'vectors': [2] * 100})
    now = time.time()
    os.utime(cache.path_for('old'), (now - module.MAX_IDLE_SECONDS - 1,) * 2)
    monkeypatch.setattr(module, 'MAX_PROTOTYPE_BYTES', cache.path_for('new').stat().st_size)
    results = cache.collect(now=now)
    assert any(result.path == cache.path_for('old') and result.status == 'removed' for result in results)
    assert cache.read('new')['vectors'] == [2] * 100
    monkeypatch.setattr(module, 'MAX_PROTOTYPE_BYTES', 1)
    assert any(result.status == 'removed' for result in cache.collect(now=now))
    assert cache.read('new') is None


@pytest.mark.parametrize('lock_present', [False, True])
def test_prototype_reads_need_no_writable_metadata(monkeypatch, lock_present):
    cache = PrototypeCache()
    payload = {'fingerprint': 'one', 'vectors': [1]}
    assert cache.write('one', payload)
    if not lock_present:
        (cache.root / '.cache.lock').unlink()
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache.root.iterdir()}
    original_open = os.open

    def deny_write(path, flags, *args, **kwargs):
        if os.path.dirname(os.fspath(path)) == str(cache.root) and flags & (os.O_CREAT | os.O_RDWR | os.O_WRONLY | os.O_TRUNC):
            raise PermissionError('cache metadata is read only')
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', deny_write)
    monkeypatch.setattr(os, 'utime', lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError('read-only usage stamp')))
    assert cache.read('one') == payload
    assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache.root.iterdir()} == before


def test_prototype_reader_blocks_collection_and_custom_caches_are_preserved(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cache = PrototypeCache()
    assert cache.write('one', {'fingerprint': 'one', 'vectors': [1]})
    entered, release = threading.Event(), threading.Event()
    load = module.json.loads

    def decode(*args, **kwargs):
        value = load(*args, **kwargs)
        if isinstance(value, dict) and value.get('fingerprint') == 'one':
            entered.set()
            assert release.wait(5)
        return value

    monkeypatch.setattr(module.json, 'loads', decode)
    with ThreadPoolExecutor(1) as readers:
        result = readers.submit(cache.read, 'one')
        try:
            assert entered.wait(5)
            results = cache.collect(now=time.time() + module.MAX_IDLE_SECONDS + 1)
            assert results[0].status == 'deferred'
            assert cache.path_for('one').is_file()
        finally:
            release.set()
        assert result.result(5)['vectors'] == [1]
    custom = PrototypeCache(tmp_path / 'evaluation')
    assert custom.write('one', {'fingerprint': 'one', 'vectors': [1]})
    assert custom.collect(now=time.time() + module.MAX_IDLE_SECONDS + 1)[0].status == 'retained'
    assert custom.path_for('one').is_file()
