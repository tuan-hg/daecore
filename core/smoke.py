"""Exercise both extensions from the installed wheel on every release platform."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import tempfile
from pathlib import Path
from threading import RLock

from daecore_core import _native, sqlcipher


class Directory:
    """Small SQL-backed file adapter for exercising the wheel without Daecore."""

    def __init__(self, connection):
        self.connection = connection
        self.lock = RLock()

    def size(self, name):
        with self.lock:
            row = self.connection.execute('SELECT length(data) FROM files WHERE name=?', (name,)).fetchone()
            return row[0] if row else None

    def read(self, name, start, end):
        with self.lock:
            return self.connection.execute(
                'SELECT substr(data,?,?) FROM files WHERE name=?', (start + 1, end - start, name),
            ).fetchone()[0]

    def create(self, name):
        with self.lock:
            self.connection.execute('INSERT INTO files VALUES(?,?)', (name, b''))

    def write(self, name, offset, data):
        with self.lock:
            assert self.size(name) == offset
            self.connection.execute('UPDATE files SET data=cast(data || ? AS BLOB) WHERE name=?', (data, name))

    def finish(self, name, length):
        assert self.size(name) == length

    def delete(self, name):
        with self.lock:
            self.connection.execute('DELETE FROM files WHERE name=?', (name,))

    def replace(self, name, data):
        with self.lock:
            self.connection.execute('INSERT OR REPLACE INTO files VALUES(?,?)', (name, data))

    def hash(self, atom):
        with self.lock:
            text = self.connection.execute('SELECT text FROM evidence WHERE rowid=?', (atom,)).fetchone()[0]
            return hashlib.sha256(text.encode()).digest()


def vocabulary_file():
    """The smallest file with the rules of the search model's vocabulary: two letters, every byte and one merge."""
    ids = {piece: number for number, piece in enumerate(
        ['<pad>', '<eos>', '<bos>', 'a', 'b', 'ab', *(f'<0x{byte:02X}>' for byte in range(256))])}
    return json.dumps({
        'padding': {'direction': 'Right', 'pad_id': 0},
        'added_tokens': [{'id': number, 'content': piece, 'single_word': False, 'lstrip': False, 'rstrip': False,
                          'normalized': False} for piece, number in list(ids.items())[:3]],
        'normalizer': {'type': 'Replace', 'pattern': {'String': ' '}, 'content': '\u2581'},
        'pre_tokenizer': None,
        'post_processor': {
            'single': [{'SpecialToken': {'id': '<bos>'}}, {'Sequence': {'id': 'A'}}, {'SpecialToken': {'id': '<eos>'}}],
            'special_tokens': {'<bos>': {'ids': [2]}, '<eos>': {'ids': [1]}}},
        'model': {'type': 'BPE', 'dropout': None, 'continuing_subword_prefix': None, 'end_of_word_suffix': None,
                  'byte_fallback': True, 'ignore_merges': False, 'vocab': ids, 'merges': [['a', 'b']]},
    }).encode()


def main():
    vocabulary = _native.Vocabulary(vocabulary_file())
    ids, spans = vocabulary.split('ab<eos>\u00e9')
    assert vocabulary.template == (2, 1, 0)
    assert struct.unpack('4I', ids) == (5, 1, 6 + 0xC3, 6 + 0xA9)
    assert struct.unpack('8I', spans) == (0, 2, 2, 7, 7, 8, 7, 8)
    policy = json.loads(_native.ranking_policy())
    assert policy['engine'] == 'tantivy-exact-bm25'
    assert policy['query_term_limit'] == 32 and policy['repeated_terms'] == 'once'
    assert 'native_version' not in policy, 'package releases must not invalidate an unchanged score mapping'
    # Enough cells to exercise the worker pool as well as the serial path.
    codes = (bytes(8) + b'\x01' + bytes(7) + b'\xff' * 8) * 1025
    queries = bytes(8) + b'\xff' * 8
    expected = struct.pack('<3Q', 0, 1, 64) * 1025 + struct.pack('<3Q', 64, 63, 0) * 1025
    for threads in (1, 2):
        assert _native.hamming_distances(codes, 8, queries, threads) == expected
    key = bytes(range(32)).hex()
    texts = ('PrivateNativeSmokeSentinel', 'anchor anchor', 'anchor other')
    with tempfile.TemporaryDirectory(prefix='daecore-core-') as root:
        path = Path(root) / 'store.enc'
        conn = sqlcipher.connect(path, check_same_thread=False)
        try:
            conn.execute(f"PRAGMA key=\"x'{key}'\"")
            assert conn.execute('PRAGMA cipher_version').fetchone()[0] == '4.22.0 community'
            assert conn.execute('PRAGMA cipher_provider_version').fetchone()[0].startswith('OpenSSL 3.5.10 ')
            conn.execute('CREATE TABLE evidence(text TEXT)')
            conn.execute('CREATE TABLE files(name TEXT PRIMARY KEY, data BLOB NOT NULL)')
            conn.executemany('INSERT INTO evidence VALUES(?)', [(text,) for text in texts])
            words = _native.open_tokenizer(conn, _native.__file__)
            assert [row[0] for row in words.tokens('CAFÉ Straße')] == ['cafe', 'straße']
            writer = _native.Writer(Directory(conn), 15_000_000, 65_536)
            # Core cuts the words of a text unless the caller hands over its own.
            lengths, terms = writer.apply(words, [
                (atom, hashlib.sha256(text.encode()).hexdigest(), text, words.tokens(text) if atom == 3 else None)
                for atom, text in enumerate(texts, 1)], [])
            assert lengths == [1, 2, 2]
            assert terms == [('anchor', 2), ('other', 1), ('privatenativesmokesentinel', 1)]
            del words, writer  # The tokenizer is connection-owned and must close before it.
            conn.commit()
            assert not conn.execute('PRAGMA cipher_integrity_check').fetchall()
        finally:
            conn.close()
        assert b'PrivateNativeSmokeSentinel' not in path.read_bytes()
        reader = sqlcipher.connect(path, check_same_thread=False)
        try:
            reader.execute(f"PRAGMA key=\"x'{key}'\"")
            assert reader.execute('SELECT text FROM evidence WHERE rowid=1').fetchone()[0] == texts[0]
            keywords = _native.Reader(Directory(reader), len(texts), 65_536)
            mask = bytes([0b1110]) + bytes(_native.BLOCK_ROWS // 8 - 1)
            ranked, = keywords.rank([[('anchor', 2)]], 5 / 3, [(0, mask)], _native.BLOCK_ROWS, 50, [])
            assert [atom for atom, _, _ in ranked] == [2, 3]
            assert ranked[0][1] > ranked[1][1] > 0
            assert [rank for _, _, rank in ranked] == [1., 2.]
            assert keywords.matching(['absent'], _native.BLOCK_ROWS) == []
            del keywords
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
    print('Native encryption, keyword round trip, Hamming sweep and vocabulary passed.')


if __name__ == '__main__':
    main()
