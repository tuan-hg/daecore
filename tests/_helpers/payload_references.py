"""Every shared payload an index refers to, read from its tables."""
from __future__ import annotations


def payload_references(conn) -> set[bytes]:
    references = set()
    for table, column in (
        ('search_atoms', 'text_sha256_bytes'), ('vec_chunks', 'embedding_ref'), ('lexical_pages', 'reference'),
        ('documents', 'text_sha256_bytes'), ('documents', 'record_units_ref_bytes'),
    ):
        references.update(bytes(row[0]) for row in conn.execute(f'SELECT {column} FROM {table} WHERE {column} IS NOT NULL'))
    references.update(bytes.fromhex(row[0]) for row in conn.execute('SELECT text_sha256 FROM lexical_pending'))
    return references
