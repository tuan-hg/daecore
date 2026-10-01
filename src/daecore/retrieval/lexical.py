"""Exact keyword scoring and complete membership over the native posting store."""
from __future__ import annotations

import json
import re

import numpy as np

from daecore.retrieval import dense
from daecore.retrieval.channel_fusion import RERANK_MAX
from daecore.retrieval.dense import _eligibility_mask
from daecore.storage.index import lexical as storage

MAX_TERMS = 32
# A pooled keyword reader keeps decrypted pages up to this share of the live
# dense ceiling, never more than its components hold, so a reader built under
# memory pressure fits the shrunk ceiling; whenever the ceiling changes the
# reader is dropped and rebuilt at the live share. Row residency leaves 15
# percent of the configured ceiling free for the reader and cold reloads
# together, so the reader's share stays well inside it.
READER_PAGE_SHARE = 16


def ranking_policy():
    return json.loads(storage.native_module().ranking_policy())


def _terms(conn, queries, *, chronology=False):
    words = storage.tokenizer(conn)
    result = []
    for text in queries:
        parts = [text] if chronology else dict.fromkeys(re.findall(r'\w{2,}', text))
        terms = list(dict.fromkeys(word for part in parts for word, _, _ in words.tokens(part)))
        if chronology and len(terms) > MAX_TERMS:
            raise ValueError('keyword queries accept at most 32 distinct terms')
        result.append(terms[:MAX_TERMS])
    return result


def _reader(connection, owner):
    conn = connection()
    revision, count, length = storage.read_state(conn)

    def load():
        bound = storage.PAGE_CACHE_BYTES if owner is None else min(
            storage.native_bytes(conn), max(storage.PAGE_CACHE_BYTES, dense.DENSE_CACHE.capacity // READER_PAGE_SHARE))
        try:
            return storage.native_module().Reader(storage.Directory(connection), count, bound)
        except storage.native_module().LexicalIndexError as exc:
            raise storage.SchemaMismatchError('Index keyword components are unreadable; run `daecore refresh --all`.') from exc

    reader = load() if owner is None else dense.DENSE_CACHE.get(
        (owner, 'lexical-reader', 0, revision), load,
        lambda value: value.resident_bytes + value.cache_capacity + 8192)
    return reader, count, length


def retrieve(connection, owner, queries, selection, *, eligibility_revision=None, stats=None, watched=()):
    """Score each keyword head and its dense-nominated peers at the cutoff tie."""
    conn = connection()
    reader, count, length = _reader(connection, owner)
    terms = _terms(conn, queries)
    unique = list(dict.fromkeys(term for form in terms for term in form))
    frequencies = dict(conn.execute('SELECT term,documents FROM lexical_terms '
                                   'WHERE term IN (SELECT value FROM json_each(?))', (json.dumps(unique),)))
    forms = [[(term, frequencies.get(term, 0)) for term in form] for form in terms]
    masks = []
    mask_bytes = 0
    for (block,) in conn.execute('SELECT block FROM lexical_blocks ORDER BY block'):
        def load(block=block):
            return _eligibility_mask(conn, selection, block)

        mask = load() if owner is None or eligibility_revision is None else dense.DENSE_CACHE.get(
            (owner, 'mask', selection, block, *eligibility_revision), load, lambda value: value.nbytes + 256)
        mask_bytes += mask.nbytes + 256
        if mask.any():
            masks.append((block, np.packbits(mask, bitorder='little').tobytes()))
    ranked = reader.rank(forms, length / count if count else 0, masks, storage.BLOCK_ROWS, RERANK_MAX, list(watched))
    if stats is not None:
        # Both figures reserve the page-cache bound: the live one is what the
        # envelope charges now, the peak the most the reader has ever held or
        # reserved, so the peak never reads below the live figure.
        live = reader.resident_bytes + reader.cache_capacity
        stats.update(reader_bytes=live + 8192,
                     peak_reader_bytes=max(reader.peak_bytes, live) + 8192, mask_bytes=mask_bytes)
    return ranked


def matching(connection, queries, *, owner=None):
    """All matching identities as compact blocks, for chronology and diagnostics."""
    terms = list(dict.fromkeys(term for form in _terms(connection(), queries, chronology=True) for term in form))
    if len(terms) > MAX_TERMS:
        raise ValueError('keyword queries accept at most 32 distinct terms')
    reader, _, _ = _reader(connection, owner)
    return reader.matching(terms, storage.BLOCK_ROWS)


def matching_every(connection, query, *, owner=None):
    """All identities carrying every word of ``query``, as the same compact blocks.

    The posting store answers one word at a time, so membership for a
    conjunction is the intersection of each word's block bitmaps. One reader
    and one tokenizer serve the whole query, and a word no passage carries
    empties the result before the remaining words are read at all.
    """
    words = list(dict.fromkeys(
        term for form in _terms(connection(), [query], chronology=True) for term in form
    ))
    if not words:
        return []
    reader, _, _ = _reader(connection, owner)
    blocks: dict[int, np.ndarray] | None = None
    for word in words:
        current = {
            int(block): np.frombuffer(bytes(bits), dtype=np.uint8)
            for block, bits in reader.matching([word], storage.BLOCK_ROWS)
        }
        if blocks is None:
            blocks = current
        else:
            blocks = {block: common for block, bits in blocks.items()
                      if block in current and (common := bits & current[block]).any()}
        if not blocks:
            return []
    return [(block, bits.tobytes()) for block, bits in sorted(blocks.items()) if bits.any()]


def word_reader(conn):
    """Read any text as the words it contributes to the keyword index, in order.

    Callers compare sequences through this so a confirmation agrees with the
    index on case, accents and word boundaries instead of re-deciding them.
    Opening the index tokenizer is the cost, so one reader serves a whole page
    rather than one passage.
    """
    words = storage.tokenizer(conn)
    return lambda text: [word for word, _, _ in words.tokens(text)]


def word_sequence_at(words: list[str], sequence: list[str]) -> bool:
    """Whether ``words`` contains ``sequence`` as consecutive indexed words."""
    if not sequence:
        return False
    span = len(sequence)
    return any(words[start:start + span] == sequence for start in range(len(words) - span + 1))


def match_parameter(masks):
    """Bind compact match bits to the read-only native SQL membership table."""
    return b''.join(int(block).to_bytes(8, 'little') + bytes(bits) for block, bits in masks)
