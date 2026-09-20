"""Read-only corpus resolution shared by the mutating tools.

A mutation that cites a source occurrence must prove the occurrence is
currently served without starting an index build. The resolver reads the already-published generation through the
searcher's snapshot. A passage that is not served is unavailable; a
generation that cannot be read is a retryable lookup failure, and a
reference matching several occurrences is its own refusal, because a
caller told "not a current occurrence" would drop a citation the index
could have resolved a moment later.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from daecore.evidence_identity import (
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
)
from daecore.memory import reference as _reference
from daecore.memory.citations import CitationError, CitationInput
from daecore.server.lifecycle import get_context

# The currency every corpus read applies: not a memory projection, not
# withdrawn, not superseded by a later generation, and not sealed.
_CURRENT_OCCURRENCE_SQL = (
    'SELECT rowid, * FROM chunks WHERE id = ? AND memory_id IS NULL '
    "AND invalid_at IS NULL AND served_to IS NULL AND corpus_state = 'live' LIMIT 1"
)


def corpus_citation_resolver(inputs: Sequence[CitationInput]) -> Callable[[str], dict | None]:
    """Lazily read a write's corpus targets together, before its durable commit.

    Creating the resolver does no IO: a stale write token can refuse first.
    The first lookup completes and verifies one snapshot, then all citations
    in this write share its bounded results. Never retain it across writes.
    """
    references = tuple(dict.fromkeys(item.target_id for item in inputs
                                    if parse_lookup(item.target_id).kind is EvidenceKind.CORPUS))
    resolved = None

    def resolve(ref: str) -> dict | None:
        nonlocal resolved
        if ref not in references:
            raise CitationError('invalid_citation', 'citation target was not included in this write\'s lookup batch')
        if resolved is None:
            resolved = _resolve_corpus_targets(references)
        return resolved[ref]

    return resolve


def _resolve_corpus_targets(references: tuple[str, ...]) -> dict[str, dict | None]:
    """Resolve one complete list; a retired snapshot retries the whole list."""
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.index_payloads import hydrate_text_rows

    for _attempt in range(2):
        try:
            searcher = get_context().searcher(allow_build=False)
            if searcher is None:
                raise CitationError('citation_lookup_failed',
                                    'no serving source index is available; retry when the index is ready',
                                    retryable=True)
            with searcher.read_snapshot(include_memory=False, include_vectors=False):
                canonical_by_ref, rows = {}, {}
                for ref in references:
                    try:
                        canonical = _reference.resolve_evidence_reference(ref, index_conn=searcher.conn)
                    except AmbiguousEvidenceReference as exc:
                        raise CitationError(
                            'citation_target_ambiguous',
                            f'{ref} names several source occurrences ({", ".join(exc.matches)}); cite one exact id',
                        ) from exc
                    except EvidenceIdentityError:
                        canonical_by_ref[ref] = None
                        continue
                    canonical_by_ref[ref] = canonical
                    if canonical not in rows:
                        rows[canonical] = searcher.conn.execute(_CURRENT_OCCURRENCE_SQL, (canonical,)).fetchone()
                targets = {}
                current_rows = [row for row in rows.values() if row is not None]
                # Missing or sealed occurrences require no payload access.
                hydrated = hydrate_text_rows(searcher.conn, current_rows) if current_rows else ()
                for row in hydrated:
                    if not row.get('source_uid') or not row.get('passage_content_hash'):
                        raise CitationError('citation_lookup_failed',
                                            'the source index lacks a complete passage binding; rebuild the index',
                                            retryable=True)
                    targets[row['id']] = {key: row[key] for key in ('id', 'content', 'source_uid', 'passage_content_hash')}
                result = {ref: targets.get(canonical) for ref, canonical in canonical_by_ref.items()}
            return result
        except RetrievalStateChanged:
            continue
        except CitationError:
            raise
        except Exception as exc:  # noqa: BLE001 - an unreadable generation is not a missing passage
            raise CitationError(
                'citation_lookup_failed',
                'citations could not be looked up because the source index could not be read; retry',
                retryable=True,
            ) from exc
    raise CitationError(
        'citation_lookup_failed',
        'citations could not be looked up because the source index changed during the lookup; retry',
        retryable=True,
    )


__all__ = ['corpus_citation_resolver']
