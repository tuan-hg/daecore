"""storage.py — chunk_id stability, schema, meta helpers."""
import os
import sqlite3
import sys
import types
import unittest


def _stub_sqlite_vec():
    """Stub sqlite_vec so `from daecore import storage` works without the C ext."""
    if 'sqlite_vec' not in sys.modules:
        mod = types.ModuleType('sqlite_vec')
        mod.load = lambda _conn: None
        mod.serialize_float32 = lambda values: values
        sys.modules['sqlite_vec'] = mod


_stub_sqlite_vec()
from daecore import storage  # noqa: E402


def _current_chunks_ddl() -> str:
    column_types = {
        'id': 'TEXT PRIMARY KEY',
        'facet_confidence': 'REAL',
        'provisional': 'INTEGER',
        'created_at': 'INTEGER',
        'updated_at': 'INTEGER',
    }
    columns = ', '.join(
        f'{name} {column_types.get(name, "TEXT")}'
        for name in storage.CHUNK_COLUMNS
    )
    return f'CREATE TABLE chunks ({columns}); CREATE TABLE chunk_parents ({columns})'


class ChunkIdTests(unittest.TestCase):
    def test_stable_and_path_sensitive(self):
        base = storage.chunk_id('same text', 'docs/file.md', '## Heading')
        same = storage.chunk_id('same text', 'docs/file.md', '## Heading')
        different_path = storage.chunk_id('same text', 'docs/other.md', '## Heading')
        different_section = storage.chunk_id('same text', 'docs/file.md', '## Other')
        different_content = storage.chunk_id('different', 'docs/file.md', '## Heading')

        self.assertEqual(base, same)
        self.assertNotEqual(base, different_path)
        self.assertNotEqual(base, different_section)
        self.assertNotEqual(base, different_content)
        self.assertEqual(len(base), 32)


class CountAndMetaTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row

    def tearDown(self):
        self.conn.close()

    def test_count_helpers(self):
        # chunk_references (and get_reference_count) dissolved with the graph
        # lane; the chunk counter is the surviving count helper.
        self.conn.execute('CREATE TABLE chunks (id TEXT)')
        self.conn.executemany('INSERT INTO chunks(id) VALUES (?)', [('a',), ('b',)])

        self.assertEqual(storage.get_chunk_count(self.conn), 2)

    def test_meta_create_and_update(self):
        self.assertIsNone(storage.get_meta(self.conn, 'indexed_at'))
        storage.set_meta(self.conn, 'indexed_at', '123')
        storage.set_meta(self.conn, 'indexed_at', '456')
        self.assertEqual(storage.get_meta(self.conn, 'indexed_at'), '456')


class SchemaVersionTests(unittest.TestCase):
    def test_constant_is_one_integer_schema_truth(self):
        self.assertIsInstance(storage.SCHEMA_VERSION, int)
        self.assertGreaterEqual(storage.SCHEMA_VERSION, 1)

    def test_dim_inference_for_known_models(self):
        self.assertEqual(storage.infer_embed_dim('BAAI/bge-base-en-v1.5'), 768)
        self.assertEqual(storage.infer_embed_dim('daecore/bge-base-lora'), 768)
        self.assertEqual(storage.infer_embed_dim('BAAI/bge-large-en-v1.5'), 1024)
        self.assertEqual(storage.infer_embed_dim('BAAI/bge-small-en-v1.5'), 384)
        self.assertEqual(storage.infer_embed_dim('mixedbread-ai/mxbai-embed-large-v1'), 1024)
        # Unknown model → conservative fallback
        self.assertEqual(storage.infer_embed_dim('some/random-model'), 768)


class VerifySchemaTests(unittest.TestCase):
    """Reader paths call `verify_schema` (read-only), NOT `init_schema`.

    Both paths refuse schema drift, but readers must remain strictly
    non-mutating while reporting the recovery action.

    These tests build a minimal schema by hand so they don't require
    the real `sqlite_vec` C extension to be installed (the stub above
    only neutralizes the Python-side `load()` call, not the `vec0` SQL
    module that `init_schema`'s `CREATE VIRTUAL TABLE` depends on).
    """

    def _build_minimal_schema(self, version: str = None, *, with_fts: bool = True):
        """Hand-built fake of init_schema — chunks + vec_chunks + meta + (optional) FTS5.

        `with_fts=False` lets a test exercise the chunks_fts presence check
        in `verify_schema` (NF-4). Default is `True` so the rest of the
        suite has a complete fixture.
        """
        if version is None:
            version = str(storage.SCHEMA_VERSION)
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        if with_fts:
            # FTS5 ships with stock SQLite on the supported Python builds
            # shipped default — no extension needed.
            self.conn.executescript(
                'CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);'
            )
        storage.set_meta(self.conn, 'schema_version', version)
        self.conn.commit()

    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row

    def tearDown(self):
        self.conn.close()

    def test_no_chunks_table_raises_clean(self):
        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn)
        self.assertIn('daecore refresh', str(ctx.exception))

    def test_correct_version_passes(self):
        self._build_minimal_schema()
        # No raise = pass.
        storage.verify_schema(self.conn)

    def test_unexpected_chunk_column_refuses(self):
        self._build_minimal_schema()
        self.conn.execute('ALTER TABLE chunks ADD COLUMN obsolete_field TEXT')

        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn)

        self.assertIn('obsolete_field', str(ctx.exception))

    def test_version_mismatch_surfaces_error(self):
        self._build_minimal_schema(version='999')
        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn)
        self.assertIn('999', str(ctx.exception))

    def test_verify_does_not_drop_chunks(self):
        """The whole point: a failed verify must leave the corpus intact."""
        self._build_minimal_schema()
        self.conn.execute('''
            INSERT INTO chunks (id, source, content, created_at, updated_at)
            VALUES ('a', 'docs', 'body', 0, 0)
        ''')
        self.conn.commit()
        # Force a mismatch by mutating the version meta.
        storage.set_meta(self.conn, 'schema_version', '999')
        with self.assertRaises(storage.SchemaMismatchError):
            storage.verify_schema(self.conn)
        # Chunk MUST still be there (the bug being prevented).
        self.assertEqual(storage.get_chunk_count(self.conn), 1)

    def test_embed_dim_mismatch_raises(self):
        # Building the index with one embedder, then querying with a
        # different-dim embedder, must surface as a SchemaMismatchError
        # (not as a sqlite-vec runtime crash or — worse — silent garbage
        # similarities).
        self._build_minimal_schema()
        storage.set_meta(self.conn, 'embedder_dim', '768')
        # Caller is now configured for a 1024-dim model.
        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn, embed_dim=1024)
        self.assertIn('768', str(ctx.exception))
        self.assertIn('1024', str(ctx.exception))

    def test_embed_dim_match_passes(self):
        self._build_minimal_schema()
        storage.set_meta(self.conn, 'embedder_dim', '768')
        # No raise.
        storage.verify_schema(self.conn, embed_dim=768)

    def test_missing_dim_meta_is_tolerated(self):
        # Older indexes built before `embedder_dim` was a recorded meta
        # field MUST still pass verify_schema (the schema_version check
        # would already have rejected truly-incompatible indexes).
        self._build_minimal_schema()
        # Don't write embedder_dim.
        storage.verify_schema(self.conn, embed_dim=768)

    def test_missing_chunks_fts_raises(self):
        """NF-4: a chunks/vec_chunks-only index must surface, not silently
        downgrade BM25 to dense-only at query time."""
        self._build_minimal_schema(with_fts=False)
        storage.set_meta(self.conn, 'embedder_dim', '768')
        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn, embed_dim=768)
        self.assertIn('chunks_fts', str(ctx.exception))
        self.assertIn('BM25', str(ctx.exception))


class EmbedderMismatchTests(unittest.TestCase):
    """Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
    different latent spaces; querying a LoRA-built DB with default BGE
    silently returns near-random retrieval. The check must hard-fail
    unless explicitly bypassed.
    """

    def setUp(self):
        self.conn = sqlite3.connect(':memory:')
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);
        ''')
        storage.set_meta(self.conn, 'schema_version', str(storage.SCHEMA_VERSION))
        storage.set_meta(self.conn, 'embedder_dim', '768')
        storage.set_meta(self.conn, 'embedder_model', 'daecore/bge-base-lora')
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        os.environ.pop('DAECORE_ALLOW_EMBEDDER_MISMATCH', None)

    def test_mismatch_raises(self):
        with self.assertRaises(storage.EmbedderMismatchError) as ctx:
            storage.verify_schema(
                self.conn, embed_dim=768, embedder_model='BAAI/bge-base-en-v1.5',
            )
        self.assertIn('daecore/bge-base-lora', str(ctx.exception))
        self.assertIn('BAAI/bge-base-en-v1.5', str(ctx.exception))
        self.assertIn('DAECORE_ALLOW_EMBEDDER_MISMATCH', str(ctx.exception))

    def test_match_passes(self):
        # Same model = no raise.
        storage.verify_schema(
            self.conn, embed_dim=768, embedder_model='daecore/bge-base-lora',
        )

    def test_bypass_allows_mismatch(self):
        os.environ['DAECORE_ALLOW_EMBEDDER_MISMATCH'] = '1'
        # No raise — operator opted into garbage retrieval for forensics.
        storage.verify_schema(
            self.conn, embed_dim=768, embedder_model='BAAI/bge-base-en-v1.5',
        )

    def test_missing_model_meta_is_tolerated(self):
        # Older indexes that didn't record embedder_model must not fail
        # the new check — only fail when both sides are populated and
        # disagree.
        c2 = sqlite3.connect(':memory:')
        c2.row_factory = sqlite3.Row
        c2.executescript(f'''
            {_current_chunks_ddl()};
            CREATE TABLE vec_chunks (rowid INTEGER PRIMARY KEY, embedding BLOB);
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE chunks_fts USING fts5(content, section_path);
        ''')
        storage.set_meta(c2, 'schema_version', str(storage.SCHEMA_VERSION))
        storage.set_meta(c2, 'embedder_dim', '768')
        c2.commit()
        try:
            storage.verify_schema(c2, embed_dim=768, embedder_model='anything')
        finally:
            c2.close()

    def test_no_embedder_arg_skips_check(self):
        # Callers that pass embedder_model=None (legacy / non-search paths)
        # must not get the new check forced on them.
        storage.verify_schema(self.conn, embed_dim=768)  # no kwarg
        storage.verify_schema(self.conn, embed_dim=768, embedder_model=None)


class ModelAllowListTests(unittest.TestCase):
    """Model identifiers go through an allow-list at download time.

    Defends against an unapproved configuration-authority model identifier
    causing Daecore to pull arbitrary HF content. Local LoRA bundles
    (`daecore/...`) are always allowed; arbitrary IDs require explicit opt-in.
    """

    def test_default_embedder_allowed(self):
        # No raise.
        storage._check_model_allowed(
            'BAAI/bge-base-en-v1.5',
            storage.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )

    def test_default_reranker_allowed(self):
        # No raise.
        storage._check_model_allowed(
            storage.DEFAULT_RERANKER_MODEL,
            storage.ALLOWED_RERANKER_MODELS,
            'reranker',
        )

    def test_local_lora_always_allowed(self):
        storage._check_model_allowed(
            'daecore/whatever-lora',
            storage.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )

    def test_random_model_rejected(self):
        with self.assertRaises(ValueError):
            storage._check_model_allowed(
                'random/model',
                storage.ALLOWED_EMBEDDER_MODELS,
                'embedder',
            )

    def test_escape_hatch_allows_random(self):
        import os
        os.environ['DAECORE_ALLOW_ARBITRARY_MODELS'] = '1'
        try:
            # No raise.
            storage._check_model_allowed(
                'random/model',
                storage.ALLOWED_EMBEDDER_MODELS,
                'embedder',
            )
        finally:
            del os.environ['DAECORE_ALLOW_ARBITRARY_MODELS']

    def test_allowed_remote_rerankers_are_fastembed_supported(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        supported = {
            str(model['model'])
            for model in TextCrossEncoder.list_supported_models()
        }
        unsupported = sorted(
            model
            for model in storage.ALLOWED_RERANKER_MODELS
            if not model.startswith('daecore/') and model not in supported
        )
        self.assertEqual(unsupported, [])

    def test_allowed_remote_rerankers_have_default_safe_licenses(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        licenses_by_model = {
            str(model['model']): str(model.get('license', '')).lower()
            for model in TextCrossEncoder.list_supported_models()
        }
        noncommercial = sorted(
            model
            for model in storage.ALLOWED_RERANKER_MODELS
            if 'nc' in licenses_by_model.get(model, '')
        )
        self.assertEqual(noncommercial, [])


class InsertChunkFullRebuildFlagTests(unittest.TestCase):
    """PST-009: insert_chunk full_rebuild guard.

    Runs against the real current schema (`init_schema` over an encrypted
    in-memory db with the real sqlite-vec extension) because the current writer
    accepts only fully projected rows — a hand-built non-current layout can no
    longer host `insert_chunk`. Fixtures go through the shared projected-chunk
    helper, the same `CorpusProjector` stamping the indexer uses.
    """

    _DIM = 4

    def setUp(self):
        from tests._helpers.crypto import TEST_KEY
        self.conn = storage.open_db(':memory:', encryption_key=TEST_KEY)
        storage.init_schema(self.conn, embed_dim=self._DIM)

    def tearDown(self):
        self.conn.close()

    def _embedding(self) -> list[float]:
        return [0.1] * self._DIM

    def _projected_chunk(self, content: str = 'test content') -> dict:
        from tests._helpers.chunks import projected_chunk
        return projected_chunk(content)

    def test_full_rebuild_true_default_works(self):
        """Existing call shape (no full_rebuild kwarg) still works — default True."""
        rowid = storage.insert_chunk(
            self.conn,
            chunk=self._projected_chunk(),
            embedding=self._embedding(),
            now_epoch=1000,
        )
        self.assertGreater(rowid, 0)

    def test_full_rebuild_false_raises_not_implemented(self):
        """Explicit opt-out into incremental mode must raise NotImplementedError."""
        with self.assertRaises(NotImplementedError) as cm:
            storage.insert_chunk(
                self.conn,
                chunk=self._projected_chunk('incremental content'),
                embedding=self._embedding(),
                now_epoch=1000,
                full_rebuild=False,
            )
        self.assertIn('DELETE from chunks_fts', str(cm.exception))

    def test_full_rebuild_true_explicit_works(self):
        """Explicit full_rebuild=True is equivalent to the default."""
        rowid = storage.insert_chunk(
            self.conn,
            chunk=self._projected_chunk('explicit true content'),
            embedding=self._embedding(),
            now_epoch=2000,
            full_rebuild=True,
        )
        self.assertGreater(rowid, 0)

    def test_unprojected_chunk_is_refused(self):
        """The current writer refuses a chunk missing its projection identity."""
        with self.assertRaises(ValueError) as cm:
            storage.insert_chunk(
                self.conn,
                chunk={
                    'source': 'test_source',
                    'source_path': 'docs/test.md',
                    'section_path': '## Section',
                    'content': 'bare pre-projection payload',
                },
                embedding=self._embedding(),
                now_epoch=1000,
            )
        self.assertIn('not fully projected', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
