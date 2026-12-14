"""Prove that the accepted members are still the exact result of parsing these source bytes.

Only the parser and token counter can be skipped. The importer still checks the capture again,
matches identities, validates the records, clears absence and handles publication as usual.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence

from daecore import input_budget
from daecore.chunking import contract
from daecore.chunking.geometry import PassageGeometry
from daecore.digests import is_sha256
from daecore.documents import readers
from daecore.memory.canonical.imported_file_schema import FileMember
from daecore.memory.canonical.record_holds import runtime_identity
from daecore.memory.native_import.contracts import NativeMemoryChunk, NativeMemorySource
from daecore.memory.records.origin_rights import (
    CHUNK_HASH_KEY,
    HEADER_LENGTH_KEY,
    PARSER_SECTION_PATH_KEY,
    SOURCE_CONSENT_KEY,
    SOURCE_ID_KEY,
    SOURCE_KIND_KEY,
    SOURCE_PATH_KEY,
    SOURCE_RELATIVE_PATH_KEY,
    SOURCE_WRITTEN_AT_KEY,
)


def _digest(parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()


def packing_input(source: NativeMemorySource, source_id: str, source_path: str, relative_path: str,
                  digest: str, geometry: PassageGeometry, byte_limit: int) -> str | None:
    """A parser, packing or tokenizer change must earn a fresh receipt, even for the same bytes."""
    import markdown_it
    import tokenizers
    import yaml

    counter = geometry.counter
    if not is_sha256(getattr(counter, 'identity', None)):
        return None
    return _digest([
        source_id, source.consent_key, source.kind, source.workspace_id, source_path, relative_path, digest,
        runtime_identity(), readers.READER_CONTRACT_VERSION, contract.CHUNKING_CONTRACT_VERSION, sys.version_info[:3],
        markdown_it.__version__, yaml.__version__, tokenizers.__version__,
        counter.identity, counter.offset_tokenizer, geometry.max_total_tokens, byte_limit,
        input_budget.MAX_SECTION_CHARS, input_budget.PARSE_WORK_UNITS, input_budget.PARSE_OBJECTS,
        input_budget.PARSE_ALLOCATION_BYTES, input_budget.PARSE_OUTPUT_BYTES, input_budget.PARSE_SECONDS,
    ])


def packing_receipt(inputs: str | None, members: Sequence[FileMember], chunks: list[NativeMemoryChunk]) -> str | None:
    if inputs is None or not members:
        return None
    return _digest([inputs, [
        (member.record_id, member.incarnation_id, member.passage_digest, member.words_start, member.words_end,
         chunk.header_length, chunk.section_path)
        for member, chunk in zip(members, chunks, strict=True)
    ]])


def verified_chunks(database, source: NativeMemorySource, source_id: str, source_path: str, relative_path: str,
                    digest: str, inputs: str) -> list[NativeMemoryChunk] | None:
    candidate = database.read_packing_candidate(source_id, relative_path, digest)
    if candidate is None:
        return None
    receipt, accepted, records = candidate
    chunks = []
    for index, (member, record) in enumerate(zip(accepted.members, records, strict=True)):
        meta = record.metadata
        if (record.id != member.record_id or record.incarnation_id != member.incarnation_id
                or record.workspace_id != source.workspace_id or meta.get(SOURCE_ID_KEY) != source_id
                or meta.get(SOURCE_KIND_KEY) != source.kind or meta.get(SOURCE_WRITTEN_AT_KEY) is None
                or meta.get(SOURCE_CONSENT_KEY) != source.consent_key or meta.get(SOURCE_PATH_KEY) != source_path
                or meta.get(SOURCE_RELATIVE_PATH_KEY) != relative_path
                or meta.get(CHUNK_HASH_KEY) != 'sha256:' + member.passage_digest
                or hashlib.sha256(record.content.encode('utf-8')).hexdigest() != member.passage_digest):
            return None
        chunks.append(NativeMemoryChunk(
            content=record.content,
            index=index,
            chunk_hash=meta[CHUNK_HASH_KEY],
            section_path=meta.get(PARSER_SECTION_PATH_KEY),
            header_length=meta.get(HEADER_LENGTH_KEY, 0),
            words_start=member.words_start,
            words_end=member.words_end,
        ))
    return chunks if packing_receipt(inputs, accepted.members, chunks) == receipt else None
