"""storage.py — chunk_id stability, schema, meta helpers."""
import unittest

import pytest

from daecore import storage
from daecore.storage.search_atoms import code_table_ddl, init_search_schema
from tests._helpers.chunks import VECTOR_REFERENCE_DDL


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


@pytest.fixture(autouse=True)
def _index_directory(request, tmp_path):
    if request.instance is not None:
        request.instance.db_path = tmp_path / 'index.db'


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
        self.assertTrue(base.startswith('corp_'))
        self.assertEqual(len(base), len('corp_') + 64)


class CountAndMetaTests(unittest.TestCase):
    def setUp(self):
        self.conn = storage.open_db(self.db_path, encryption_key=b'x' * 32)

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

    def test_dim_inference_for_release_and_synthetic_models(self):
        self.assertEqual(storage.infer_embed_dim(storage.DEFAULT_EMBED_MODEL), 768)
        # Synthetic evaluation fixtures retain a conservative geometry value;
        # model admission is enforced separately.
        self.assertEqual(storage.infer_embed_dim('some/random-model'), 768)


class VerifySchemaTests(unittest.TestCase):
    """Reader paths call `verify_schema` (read-only), NOT `init_schema`.

    Both paths refuse schema drift, but readers must remain strictly
    non-mutating while reporting the recovery action.

    Fixtures isolate read-only validation from vector execution.
    """

    def _build_minimal_schema(self, version: str = None, *, with_lexical: bool = True):
        """Current layout, optionally missing the keyword catalog for validation."""
        if version is None:
            version = str(storage.SCHEMA_VERSION)
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(self.conn)
        from daecore.storage.index_payloads import initialize_retention

        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_parents'").fetchone():
            initialize_retention(self.conn)
        storage.set_meta(self.conn, 'schema_version', version)
        storage.set_meta(self.conn, 'embedder_dim', '768')
        self.conn.commit()
        if not with_lexical:
            self.conn.execute('BEGIN')
            self.conn.execute('DROP TABLE lexical_documents')
            self.conn.execute('COMMIT')  # Inject committed damage outside publication.

    def setUp(self):
        self.conn = storage.open_db(self.db_path, encryption_key=b'x' * 32)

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
        reference = self.conn.payloads.stage(b'body').hex()
        self.conn.execute('''
            INSERT INTO chunks (id, source, content_ref, content_length, created_at, updated_at)
            VALUES ('a', 'docs', ?, 4, 0, 0)
        ''', (reference,))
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
        # (not as a vector shape error or — worse — silent garbage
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

    def test_missing_vector_geometry_refuses_current_schema(self):
        # Shared references have no inline vector width. The generation's
        # geometry is required even when its schema version is current.
        self._build_minimal_schema()
        self.conn.execute("DELETE FROM daecore_meta WHERE key='embedder_dim'")
        with self.assertRaises(storage.SchemaMismatchError):
            storage.verify_schema(self.conn, embed_dim=768)

    def test_missing_lexical_documents_raises(self):
        """A strict schema check must report a missing keyword catalog."""
        self._build_minimal_schema(with_lexical=False)
        storage.set_meta(self.conn, 'embedder_dim', '768')
        with self.assertRaises(storage.SchemaMismatchError) as ctx:
            storage.verify_schema(self.conn, embed_dim=768)
        self.assertIn('lexical_documents', str(ctx.exception))


class EmbedderMismatchTests(unittest.TestCase):
    """Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
    different latent spaces; querying a LoRA-built DB with default BGE
    silently returns near-random retrieval. The check must hard-fail
    unless explicitly bypassed.
    """

    def setUp(self):
        self.conn = storage.open_db(self.db_path, encryption_key=b'x' * 32)
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(self.conn)
        from daecore.storage.index_payloads import initialize_retention

        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_parents'").fetchone():
            initialize_retention(self.conn)
        storage.set_meta(self.conn, 'schema_version', str(storage.SCHEMA_VERSION))
        storage.set_meta(self.conn, 'embedder_dim', '768')
        storage.set_meta(self.conn, 'embedder_model', 'daecore/bge-base-lora')
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def test_mismatch_raises(self):
        with self.assertRaises(storage.EmbedderMismatchError) as ctx:
            storage.verify_schema(
                self.conn, embed_dim=768, embedder_model='BAAI/bge-base-en-v1.5',
            )
        self.assertIn('daecore/bge-base-lora', str(ctx.exception))
        self.assertIn('BAAI/bge-base-en-v1.5', str(ctx.exception))
        self.assertIn('refresh', str(ctx.exception))

    def test_match_passes(self):
        # Same model = no raise.
        storage.verify_schema(
            self.conn, embed_dim=768, embedder_model='daecore/bge-base-lora',
        )

    def test_missing_model_meta_is_tolerated(self):
        # Older indexes that didn't record embedder_model must not fail
        # the new check — only fail when both sides are populated and
        # disagree.
        c2 = storage.open_db(self.db_path.with_name('other.db'), encryption_key=b'x' * 32)
        c2.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(c2)
        from daecore.storage.index_payloads import initialize_retention

        initialize_retention(c2)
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
    """Only the exact release models can reach a production loader."""

    def test_default_embedder_allowed(self):
        # No raise.
        storage._check_model_allowed(
            storage.DEFAULT_EMBED_MODEL,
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

    def test_release_sets_are_singletons(self):
        self.assertEqual(
            storage.ALLOWED_EMBEDDER_MODELS,
            frozenset({storage.DEFAULT_EMBED_MODEL}),
        )
        self.assertEqual(
            storage.ALLOWED_RERANKER_MODELS,
            frozenset({storage.DEFAULT_RERANKER_MODEL}),
        )

    def test_random_model_rejected(self):
        with self.assertRaises(ValueError):
            storage._check_model_allowed(
                'random/model',
                storage.ALLOWED_EMBEDDER_MODELS,
                'embedder',
            )

class InsertChunkFullRebuildFlagTests(unittest.TestCase):
    """PST-009: insert_chunk full_rebuild guard.

    Runs against the real current schema (`init_schema` over an encrypted
    in-memory database) because the current writer
    accepts only fully projected rows — a hand-built non-current layout can no
    longer host `insert_chunk`. Fixtures go through the shared projected-chunk
    helper, the same `CorpusProjector` stamping the indexer uses.
    """

    _DIM = 4

    def setUp(self):
        from tests._helpers.crypto import TEST_KEY
        self.conn = storage.open_db(self.db_path, encryption_key=TEST_KEY)
        storage.init_schema(self.conn, embed_dim=self._DIM)

    def tearDown(self):
        self.conn.close()

    def _embedding(self) -> list[float]:
        return [0.1] * self._DIM

    def _projected_chunk(self, content: str = 'test content') -> dict:
        from tests._helpers.chunks import projected_chunk
        return projected_chunk(content)

    def test_repeated_insert_preserves_one_search_entry(self):
        chunk = self._projected_chunk()
        first = storage.insert_chunk(
            self.conn, chunk=chunk, embedding=self._embedding(), now_epoch=1000,
        )
        second = storage.insert_chunk(
            self.conn, chunk=chunk, embedding=self._embedding(), now_epoch=2000,
        )
        self.assertEqual(first, second)
        for table in ('chunks', 'search_atoms', 'vec_chunks'):
            self.assertEqual(self.conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0], 1)
        from daecore.retrieval.lexical import retrieve
        from daecore.retrieval.selection import ChunkSelection

        self.conn.commit()
        self.assertEqual(len(retrieve(lambda: self.conn, None, ['test'], ChunkSelection())[0]), 1)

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
