"""Exact keyword scoring and complete membership over the native posting store."""
from __future__ import annotations

import json
import re

import numpy as np

from daecore.retrieval import dense
from daecore.retrieval.channel_fusion import LANE_DEPTH
from daecore.storage import native
from daecore.storage.index import lexical as storage

MAX_TERMS = 32
# How far down a form's keyword order a text's rank is read. Only the first
# LANE_DEPTH are nominated; the deeper ranks say where the meaning lane's
# nominees stand here.
RANK_DEPTH = 1000
# A pooled keyword reader keeps decrypted pages up to this share of the live
# dense ceiling, never more than its components hold, so a reader built under
# memory pressure fits the shrunk ceiling; whenever the ceiling changes the
# reader is dropped and rebuilt at the live share. Row residency leaves 15
# percent of the configured ceiling free for the reader and cold reloads
# together, so the reader's share stays well inside it.
READER_PAGE_SHARE = 16


def ranking_policy():
    """The core's scoring rules, with how the words it scores are cut."""
    return {**json.loads(native.load().ranking_policy()), 'tokens': storage.WORD_RULE}


def _terms(conn, queries, *, chronology=False):
    words = storage.tokenizer(conn)
    result = []
    for text in queries:
        parts = [text] if chronology else dict.fromkeys(re.findall(r'\w{2,}', text))
        terms = list(dict.fromkeys(word for part in parts for word, _, _ in storage.index_tokens(words, part)))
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
            return native.load().Reader(storage.Directory(connection), count, bound)
        except native.load().LexicalIndexError as exc:
            raise storage.SchemaMismatchError('Index keyword components are unreadable; run `daecore refresh --all`.') from exc

    reader = load() if owner is None else dense.DENSE_CACHE.get(
        (owner, 'lexical-reader', 0, revision), load,
        lambda value: value.resident_bytes + value.cache_capacity + 8192)
    return reader, count, length


def retrieve(connection, owner, queries, selection, *, eligibility_revision=None, stats=None, watched=()):
    """Rank each form's best texts, with the watched ones tied at the cutoff."""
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
            return dense.eligibility_mask(conn, selection, block)

        mask = load() if owner is None or eligibility_revision is None else dense.DENSE_CACHE.get(
            (owner, 'mask', selection, block, *eligibility_revision), load, lambda value: value.nbytes + 256)
        mask_bytes += mask.nbytes + 256
        if mask.any():
            masks.append((block, np.packbits(mask, bitorder='little').tobytes()))
    ranked = reader.rank(forms, length / count if count else 0, masks, native.BLOCK_ROWS, RANK_DEPTH, list(watched))
    if stats is not None:
        # Both figures reserve the page-cache bound: the live one is what the
        # envelope charges now, the peak the most the reader has ever held or
        # reserved, so the peak never reads below the live figure.
        live = reader.resident_bytes + reader.cache_capacity
        stats.update(reader_bytes=live + 8192,
                     peak_reader_bytes=max(reader.peak_bytes, live) + 8192, mask_bytes=mask_bytes)
    return ranked


def nominations(ranked, watched):
    """The lane's nominees for one form: its best LANE_DEPTH texts and the watched ones tied with the last of them."""
    head = ranked[:LANE_DEPTH]
    return head + [hit for hit in ranked[LANE_DEPTH:] if hit[1] == head[-1][1] and hit[0] in watched]


def matching(connection, queries, *, owner=None):
    """All matching identities as compact blocks, for chronology and diagnostics."""
    terms = list(dict.fromkeys(term for form in _terms(connection(), queries, chronology=True) for term in form))
    if len(terms) > MAX_TERMS:
        raise ValueError('keyword queries accept at most 32 distinct terms')
    reader, _, _ = _reader(connection, owner)
    return reader.matching(terms, native.BLOCK_ROWS)


def matching_query(connection, query, *, owner=None):
    """Candidate atoms for a compiled predicate, or None when no safe word narrows it.

    Intersect the rarest components first, then union the alternatives. This
    changes posting work, never chronological result order.
    """
    # A text that holds one of the predicate's whole words holds every word the index cut it into.
    groups = [[part for word in group for part in storage.split_word(word)] for group in query.candidate_groups]
    if any(not group for group in groups):
        return None
    conn = connection()
    # Also installs the read-only SQL membership table on this provider.
    storage.tokenizer(conn)
    unique = list(dict.fromkeys(word for group in groups for word in group))
    frequencies = dict(conn.execute('SELECT term,documents FROM lexical_terms '
                                   'WHERE term IN (SELECT value FROM json_each(?))', (json.dumps(unique),)))
    reader, _, _ = _reader(connection, owner)
    result: dict[int, np.ndarray] = {}
    for group in groups:
        blocks = None
        for word in sorted(set(group), key=lambda value: (frequencies.get(value, 0), value)):
            if not frequencies.get(word, 0):
                blocks = {}
                break
            current = {int(block): np.frombuffer(bytes(bits), dtype=np.uint8)
                       for block, bits in reader.matching([word], native.BLOCK_ROWS)}
            if blocks is None:
                blocks = current
            else:
                blocks = {block: common for block, bits in blocks.items()
                          if block in current and (common := bits & current[block]).any()}
            if not blocks:
                break
        for block, bits in (blocks or {}).items():
            result[block] = result[block] | bits if block in result else bits
    return [(block, bits.tobytes()) for block, bits in sorted(result.items())]


def match_parameter(masks):
    """Bind compact match bits to the read-only native SQL membership table."""
    return b''.join(int(block).to_bytes(8, 'little') + bytes(bits) for block, bits in masks)
