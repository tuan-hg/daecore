"""Check that a keyword index written by one core build reopens in another.

Run ``write DIR`` with the previous core installed: it builds an encrypted store
with a keyword index and records its rankings. Then run ``read DIR`` with the
new core: it reopens that index, ranks the same queries, ranks a fresh index of
the same texts, and fails unless all three agree.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from daecore_core import _native, sqlcipher
from smoke import Directory

KEY = bytes(range(32)).hex()
TEXTS = (
    'The index rebuild takes eight minutes on the reference machine.',
    'Deploys must rebuild the index first, then restart the daemon.',
    'Rebuild rebuild rebuild: repeated words count once per query term.',
    'An archived plan describes the old rebuild procedure in detail.',
    'Encryption keys never leave the operating system keyring.',
    'The daemon restarts after an update and reloads the index.',
    'Keyword search ranks with exact BM25 over Tantivy postings.',
    'CAFÉ and Straße fold to lowercase without accents in tokens.',
)
QUERIES = ([('rebuild', 1)], [('index', 1), ('daemon', 1)], [('keyword', 1), ('tantivy', 1), ('bm25', 1)],
           [('cafe', 1)], [('absent', 1)])


def _connect(path: Path):
    connection = sqlcipher.connect(path, check_same_thread=False)
    connection.execute(f"PRAGMA key=\"x'{KEY}'\"")
    return connection


def _build(path: Path) -> None:
    connection = _connect(path)
    try:
        connection.execute('CREATE TABLE evidence(text TEXT)')
        connection.execute('CREATE TABLE files(name TEXT PRIMARY KEY, data BLOB NOT NULL)')
        connection.executemany('INSERT INTO evidence VALUES(?)', [(text,) for text in TEXTS])
        words = _native.open_tokenizer(connection, _native.__file__)
        documents = [{'atom': atom, 'hash': hashlib.sha256(text.encode()).hexdigest(), 'content': text,
                      'tokens': words.tokens(text)} for atom, text in enumerate(TEXTS, 1)]
        del words  # The tokenizer is connection-owned and must close before it.
        writer = _native.Writer(Directory(connection), 15_000_000, 65_536)
        writer.apply(json.dumps(documents), [])
        del writer
        connection.commit()
    finally:
        connection.close()


def _rank(path: Path) -> list:
    connection = _connect(path)
    try:
        keywords = _native.Reader(Directory(connection), len(TEXTS), 65_536)
        mask = bytes([0xFF]) + bytes(_native.BLOCK_ROWS // 8 - 1)
        rankings = []
        for query in QUERIES:
            ranked, = keywords.rank([query], 5 / 3, [(0, mask)], _native.BLOCK_ROWS, 50, [])
            rankings.append([[atom, round(score, 9), rank] for atom, score, rank in ranked])
        del keywords
        return rankings
    finally:
        connection.close()


def main(mode: str, directory: str) -> None:
    root = Path(directory)
    store, record = root / 'previous.enc', root / 'previous.json'
    policy = json.loads(_native.ranking_policy())
    if mode == 'write':
        root.mkdir(parents=True, exist_ok=True)
        _build(store)
        record.write_text(json.dumps({'policy': policy, 'rankings': _rank(store)}), encoding='utf-8')
        print(f'Wrote a keyword index and its rankings to {root}.')
        return
    recorded = json.loads(record.read_text(encoding='utf-8'))
    fresh = root / 'fresh.enc'
    fresh.unlink(missing_ok=True)
    _build(fresh)
    assert recorded['policy'] == policy, 'the ranking policy changed'
    assert _rank(store) == recorded['rankings'], 'the previous index no longer ranks as it did'
    assert _rank(fresh) == recorded['rankings'], 'a fresh index ranks differently from the previous one'
    print('The previous index reopens and ranks the same; a fresh index agrees.')


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('write', 'read'):
        raise SystemExit('usage: python core/reopen_check.py write|read DIR')
    main(sys.argv[1], sys.argv[2])
