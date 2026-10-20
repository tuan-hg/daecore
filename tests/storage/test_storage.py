"""storage.py — chunk_id stability, schema, meta helpers."""

import pytest

from daecore.storage.index import (
    chunk_projection,
    connections,
    errors,
    metadata,
    model_policy,
    profiles,
    schema,
)
from daecore.storage.index.document_state import init_document_schema
from daecore.storage.index.search_atoms import code_table_ddl, init_search_schema
from tests._helpers.chunks import VECTOR_REFERENCE_DDL


@pytest.fixture(autouse=True)
def _index_directory(instance_index_path):
    """Give each test ``self.db_path`` before its class's setup_method reads it."""


def _current_chunks_ddl() -> str:
    from daecore.storage.index.schema import chunks_ddl

    return chunks_ddl('chunks') + ';' + chunks_ddl('chunk_parents')


class ChunkIdTests:
    def test_stable_and_path_sensitive(self):
        base = chunk_projection.chunk_id('same text', 'docs/file.md', '## Heading')
        same = chunk_projection.chunk_id('same text', 'docs/file.md', '## Heading')
        different_path = chunk_projection.chunk_id('same text', 'docs/other.md', '## Heading')
        different_section = chunk_projection.chunk_id('same text', 'docs/file.md', '## Other')
        different_content = chunk_projection.chunk_id('different', 'docs/file.md', '## Heading')

        assert base == same
        assert base != different_path
        assert base != different_section
        assert base != different_content
        assert base.startswith('corp_')
        assert len(base) == len('corp_') + 64


class CountAndMetaTests:
    def setup_method(self):
        self.conn = connections.open_db(self.db_path, encryption_key=b'x' * 32)

    def teardown_method(self):
        self.conn.close()

    def test_count_helpers(self):
        # chunk_references (and get_reference_count) dissolved with the graph
        # lane; the chunk counter is the surviving count helper.
        self.conn.execute('CREATE TABLE chunks (id TEXT)')
        self.conn.executemany('INSERT INTO chunks(id) VALUES (?)', [('a',), ('b',)])

        assert profiles.get_chunk_count(self.conn) == 2

    def test_workspace_chunk_counts_leave_memory_rows_apart(self):
        self.conn.execute('CREATE TABLE chunks (id TEXT, workspace_id TEXT, memory_id TEXT)')
        self.conn.executemany('INSERT INTO chunks VALUES (?, ?, ?)', [
            ('a', 'ws-a', None), ('b', 'ws-a', None), ('c', 'ws-b', None), ('m', 'ws-a', 'mem-1'),
        ])

        assert profiles.get_workspace_chunk_counts(self.conn) == {'ws-a': 2, 'ws-b': 1}

    def test_meta_create_and_update(self):
        assert metadata.get_meta(self.conn, 'indexed_at') is None
        metadata.set_meta(self.conn, 'indexed_at', '123')
        metadata.set_meta(self.conn, 'indexed_at', '456')
        assert metadata.get_meta(self.conn, 'indexed_at') == '456'


class SchemaVersionTests:
    def test_constant_is_one_integer_schema_truth(self):
        assert isinstance(schema.SCHEMA_VERSION, int)
        assert schema.SCHEMA_VERSION >= 1

    def test_dim_inference_for_release_and_synthetic_models(self):
        assert model_policy.infer_embed_dim(model_policy.DEFAULT_EMBED_MODEL) == 768
        # Synthetic evaluation fixtures retain a conservative geometry value;
        # model admission is enforced separately.
        assert model_policy.infer_embed_dim('some/random-model') == 768


class VerifySchemaTests:
    """Reader paths call `verify_schema` (read-only), NOT `init_schema`.

    Both paths refuse schema drift, but readers must remain strictly
    non-mutating while reporting the recovery action.

    Fixtures isolate read-only validation from vector execution.
    """

    def _build_minimal_schema(self, version: str = None, *, with_lexical: bool = True):
        """Current layout, optionally missing the keyword catalog for validation."""
        if version is None:
            version = str(schema.SCHEMA_VERSION)
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(self.conn)
        init_document_schema(self.conn)
        from daecore.storage.index.payloads import initialize_retention

        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_parents'").fetchone():
            initialize_retention(self.conn)
        metadata.set_meta(self.conn, 'schema_version', version)
        metadata.set_meta(self.conn, 'embedder_dim', '768')
        self.conn.commit()
        if not with_lexical:
            self.conn.execute('BEGIN')
            self.conn.execute('DROP TABLE lexical_documents')
            self.conn.execute('COMMIT')  # Inject committed damage outside publication.

    def setup_method(self):
        self.conn = connections.open_db(self.db_path, encryption_key=b'x' * 32)

    def teardown_method(self):
        self.conn.close()

    def test_no_chunks_table_raises_clean(self):
        with pytest.raises(errors.SchemaMismatchError) as ctx:
            profiles.verify_schema(self.conn)
        assert 'daecore refresh' in str(ctx.value)

    def test_correct_version_passes(self):
        self._build_minimal_schema()
        # No raise = pass.
        profiles.verify_schema(self.conn)

    def test_unexpected_chunk_column_refuses(self):
        self._build_minimal_schema()
        self.conn.execute('ALTER TABLE chunks ADD COLUMN obsolete_field TEXT')

        with pytest.raises(errors.SchemaMismatchError) as ctx:
            profiles.verify_schema(self.conn)

        assert 'obsolete_field' in str(ctx.value)

    def test_version_mismatch_surfaces_error(self):
        self._build_minimal_schema(version='999')
        with pytest.raises(errors.SchemaMismatchError) as ctx:
            profiles.verify_schema(self.conn)
        assert '999' in str(ctx.value)

    def test_verify_does_not_drop_chunks(self):
        """The whole point: a failed verify must leave the corpus intact."""
        self._build_minimal_schema()
        from tests._helpers.chunks import make_chunk, project_chunks

        chunk = project_chunks([make_chunk('body', source='docs')], source_name='docs')[0]
        chunk_projection.insert_chunk(self.conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=0)
        self.conn.commit()
        # Force a mismatch by mutating the version meta.
        metadata.set_meta(self.conn, 'schema_version', '999')
        with pytest.raises(errors.SchemaMismatchError):
            profiles.verify_schema(self.conn)
        # Chunk MUST still be there (the bug being prevented).
        assert profiles.get_chunk_count(self.conn) == 1

    def test_embed_dim_mismatch_raises(self):
        # Building the index with one embedder, then querying with a
        # different-dim embedder, must surface as a SchemaMismatchError
        # (not as a vector shape error or — worse — silent garbage
        # similarities).
        self._build_minimal_schema()
        metadata.set_meta(self.conn, 'embedder_dim', '768')
        # Caller is now configured for a 1024-dim model.
        with pytest.raises(errors.SchemaMismatchError) as ctx:
            profiles.verify_schema(self.conn, embed_dim=1024)
        assert '768' in str(ctx.value)
        assert '1024' in str(ctx.value)

    def test_embed_dim_match_passes(self):
        self._build_minimal_schema()
        metadata.set_meta(self.conn, 'embedder_dim', '768')
        # No raise.
        profiles.verify_schema(self.conn, embed_dim=768)

    def test_missing_vector_geometry_refuses_current_schema(self):
        # Shared references have no inline vector width. The generation's
        # geometry is required even when its schema version is current.
        self._build_minimal_schema()
        self.conn.execute("DELETE FROM daecore_meta WHERE key='embedder_dim'")
        with pytest.raises(errors.SchemaMismatchError):
            profiles.verify_schema(self.conn, embed_dim=768)

    def test_missing_lexical_documents_raises(self):
        """A strict schema check must report a missing keyword catalog."""
        self._build_minimal_schema(with_lexical=False)
        metadata.set_meta(self.conn, 'embedder_dim', '768')
        with pytest.raises(errors.SchemaMismatchError) as ctx:
            profiles.verify_schema(self.conn, embed_dim=768)
        assert 'lexical_documents' in str(ctx.value)


class EmbedderMismatchTests:
    """Same-dim embedders (BGE-base 768 vs LoRA-fine-tune 768) live in
    different latent spaces; querying a LoRA-built DB with default BGE
    silently returns near-random retrieval. The check must hard-fail
    unless explicitly bypassed.
    """

    def setup_method(self):
        self.conn = connections.open_db(self.db_path, encryption_key=b'x' * 32)
        self.conn.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(self.conn)
        init_document_schema(self.conn)
        from daecore.storage.index.payloads import initialize_retention

        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_parents'").fetchone():
            initialize_retention(self.conn)
        metadata.set_meta(self.conn, 'schema_version', str(schema.SCHEMA_VERSION))
        metadata.set_meta(self.conn, 'embedder_dim', '768')
        metadata.set_meta(self.conn, 'embedder_model', 'daecore/bge-base-lora')
        self.conn.commit()

    def teardown_method(self):
        self.conn.close()

    def test_mismatch_raises(self):
        with pytest.raises(errors.EmbedderMismatchError) as ctx:
            profiles.verify_schema(
                self.conn, embed_dim=768, embedder_model='BAAI/bge-base-en-v1.5',
            )
        assert 'daecore/bge-base-lora' in str(ctx.value)
        assert 'BAAI/bge-base-en-v1.5' in str(ctx.value)
        assert 'refresh' in str(ctx.value)

    def test_match_passes(self):
        # Same model = no raise.
        profiles.verify_schema(
            self.conn, embed_dim=768, embedder_model='daecore/bge-base-lora',
        )

    def test_missing_model_meta_is_tolerated(self):
        # Older indexes that didn't record embedder_model must not fail
        # the new check — only fail when both sides are populated and
        # disagree.
        c2 = connections.open_db(self.db_path.with_name('other.db'), encryption_key=b'x' * 32)
        c2.executescript(f'''
            {_current_chunks_ddl()};
            {VECTOR_REFERENCE_DDL};
            {'; '.join(code_table_ddl(768))};
            CREATE TABLE daecore_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        init_search_schema(c2)
        init_document_schema(c2)
        from daecore.storage.index.payloads import initialize_retention

        initialize_retention(c2)
        metadata.set_meta(c2, 'schema_version', str(schema.SCHEMA_VERSION))
        metadata.set_meta(c2, 'embedder_dim', '768')
        c2.commit()
        try:
            profiles.verify_schema(c2, embed_dim=768, embedder_model='anything')
        finally:
            c2.close()

    def test_no_embedder_arg_skips_check(self):
        # Callers that pass embedder_model=None (legacy / non-search paths)
        # must not get the new check forced on them.
        profiles.verify_schema(self.conn, embed_dim=768)  # no kwarg
        profiles.verify_schema(self.conn, embed_dim=768, embedder_model=None)


class ModelAllowListTests:
    """Only the exact release models can reach a production loader."""

    def test_default_embedder_allowed(self):
        # No raise.
        model_policy.check_model_allowed(
            model_policy.DEFAULT_EMBED_MODEL,
            model_policy.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )

    def test_default_reranker_allowed(self):
        # No raise.
        model_policy.check_model_allowed(
            model_policy.DEFAULT_RERANKER_MODEL,
            model_policy.ALLOWED_RERANKER_MODELS,
            'reranker',
        )

    def test_random_model_rejected(self):
        with pytest.raises(ValueError):
            model_policy.check_model_allowed(
                'random/model',
                model_policy.ALLOWED_EMBEDDER_MODELS,
                'embedder',
            )

class InsertChunkFullRebuildFlagTests:
    """PST-009: insert_chunk full_rebuild guard.

    Runs against the real current schema (`init_schema` over an encrypted
    in-memory database) because the current writer
    accepts only fully projected rows — a hand-built non-current layout can no
    longer host `insert_chunk`. Fixtures go through the shared projected-chunk
    helper, the same `CorpusProjector` stamping the indexer uses.
    """

    _DIM = 4

    def setup_method(self):
        from tests._helpers.crypto import TEST_KEY
        self.conn = connections.open_db(self.db_path, encryption_key=TEST_KEY)
        chunk_projection.init_schema(self.conn, embed_dim=self._DIM)

    def teardown_method(self):
        self.conn.close()

    def _embedding(self) -> list[float]:
        return [0.1] * self._DIM

    def _projected_chunk(self, content: str = 'test content') -> dict:
        from tests._helpers.chunks import projected_chunk
        return projected_chunk(content)

    def test_repeated_insert_preserves_one_search_entry(self):
        chunk = self._projected_chunk()
        first = chunk_projection.insert_chunk(
            self.conn, chunk=chunk, embedding=self._embedding(), now_epoch=1000,
        )
        second = chunk_projection.insert_chunk(
            self.conn, chunk=chunk, embedding=self._embedding(), now_epoch=2000,
        )
        assert first == second
        for table in ('chunks', 'search_atoms', 'vec_chunks'):
            assert self.conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 1
        from daecore.retrieval.lexical import retrieve
        from daecore.retrieval.selection import ChunkSelection

        self.conn.commit()
        assert len(retrieve(lambda: self.conn, None, ['test'], ChunkSelection())[0]) == 1

    def test_unprojected_chunk_is_refused(self):
        """The current writer refuses a chunk missing its projection identity."""
        with pytest.raises(ValueError) as cm:
            chunk_projection.insert_chunk(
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
        assert 'not fully projected' in str(cm.value)
