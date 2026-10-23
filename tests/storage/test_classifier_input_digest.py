"""The index's physical input-key contract, independent of payload storage."""
from __future__ import annotations

import sqlite3

import pytest

from daecore.chunking.contract import GEOMETRY_VERSION
from daecore.classifier_inputs import input_digest
from daecore.storage.index import chunk_projection, schema
from tests._helpers.chunks import projected_chunk


@pytest.mark.parametrize('table', ['chunks', 'chunk_parents'])
@pytest.mark.parametrize('value', [None, 'a' * 32, b'', b'a' * 31, b'a' * 33, 32])
def test_physical_schema_requires_a_32_byte_blob(table, value):
    chunk = projected_chunk('exact\r\ninput')
    chunk_id = chunk_projection.resolve_chunk_id(chunk)
    chunk.update(id=chunk_id, geometry_version=GEOMETRY_VERSION, parent_id=chunk_id,
                 parent_qrel_target_id=chunk['qrel_target_id'], parent_content_hash=chunk['passage_content_hash'],
                 passage_ordinal=0, passage_count=1, content_length=len(chunk['content']), header_length=0,
                 content_ref=input_digest(chunk['content']).hex(), created_at=1, written_at=1)
    for name in schema.CHUNK_DIGEST_COLUMNS:
        chunk[schema.digest_column(name)] = schema.digest_bytes(name, chunk[name])
    values = [chunk.get(column) for column in schema.CHUNK_COLUMNS]
    assert values[schema.CHUNK_COLUMNS.index('classifier_input_digest')] == input_digest('exact\r\ninput')
    with sqlite3.connect(':memory:') as conn:
        conn.execute(schema.chunks_ddl(table))
        columns = ','.join(schema.CHUNK_COLUMNS)
        placeholders = ','.join('?' for _ in values)
        statement = f'INSERT INTO {table} ({columns}) VALUES ({placeholders})'
        conn.execute(statement, values)
        conn.execute(f'DELETE FROM {table}')
        values[schema.CHUNK_COLUMNS.index('classifier_input_digest')] = value
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(statement, values)


@pytest.mark.parametrize('table', ['chunks', 'chunk_parents'])
def test_physical_schema_has_no_classifier_outputs(table):
    with sqlite3.connect(':memory:') as conn:
        conn.execute(schema.chunks_ddl(table))
        names = {row[1] for row in conn.execute(f'PRAGMA table_info({table})')}
    assert 'classifier_input_digest' in names
    assert 'corpus_date' in names
    assert not names & {'content_type', 'content_types', 'facet_confidence', 'facet_posteriors',
                        'classifier_version', 'tau_version'}
