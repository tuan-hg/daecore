"""Exercise both extensions from the installed wheel on every release platform."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from daecore_core import _native, sqlcipher


def main():
    policy = json.loads(_native.ranking_policy())
    assert policy['engine'] == 'tantivy-exact-bm25'
    assert policy['query_term_limit'] == 32 and policy['repeated_terms'] == 'once'
    assert 'native_version' not in policy, 'package releases must not invalidate an unchanged score mapping'
    key = bytes(range(32)).hex()
    with tempfile.TemporaryDirectory(prefix='daecore-core-') as root:
        path = Path(root) / 'store.enc'
        conn = sqlcipher.connect(path)
        try:
            conn.execute(f"PRAGMA key=\"x'{key}'\"")
            assert conn.execute('PRAGMA cipher_version').fetchone()[0] == '4.17.0 community'
            assert conn.execute('PRAGMA cipher_provider_version').fetchone()[0].startswith('OpenSSL 3.5.8 ')
            conn.execute('CREATE TABLE evidence(text TEXT)')
            conn.execute('INSERT INTO evidence VALUES(?)', ('PrivateNativeSmokeSentinel',))
            conn.commit()
            assert not conn.execute('PRAGMA cipher_integrity_check').fetchall()
            words = _native.open_tokenizer(conn, _native.__file__)
            assert [row[0] for row in words.tokens('CAFÉ Straße')] == ['cafe', 'straße']
            del words  # The tokenizer is connection-owned and must close before it.
        finally:
            conn.close()
        assert b'PrivateNativeSmokeSentinel' not in path.read_bytes()
        reader = sqlcipher.connect(path)
        try:
            reader.execute(f"PRAGMA key=\"x'{key}'\"")
            assert reader.execute('SELECT text FROM evidence').fetchone()[0] == 'PrivateNativeSmokeSentinel'
        finally:
            reader.close()
        plain = sqlite3.connect(path)
        try:
            try:
                plain.execute('SELECT * FROM evidence').fetchall()
            except sqlite3.DatabaseError:
                pass
            else:
                raise AssertionError('the encrypted database was readable without its key')
        finally:
            plain.close()
    print('Native encryption and keyword tokenizer passed.')


if __name__ == '__main__':
    main()
