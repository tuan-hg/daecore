"""Resolving a typed reference a person typed to the evidence it names.

A caller may write the canonical reference or the abbreviation Daecore
printed. Both arrive here. This module's whole job is finding the candidates;
the decision -- one match, none, or an ambiguity that must be refused with the
exact longer references -- belongs to the identity authority and is made there,
so there is exactly one resolution rule in the system.

Candidates come from a bounded prefix range over the identity column's own
index, never a scan of everything the store holds: an abbreviation is a prefix
by construction, and only a couple of matches need to be seen to know whether
it is ambiguous.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from daecore.evidence_identity import (
    EvidenceKind,
    UnknownEvidenceReference,
    parse_lookup,
    require_kind,
    resolve,
)

_MATCH_LIMIT = 6
"""Enough matches to report an ambiguity honestly without reading the store."""


def _candidates(
    conn: Any, table: str, column: str, prefix: str, *,
    selection: tuple[str, tuple] | None = None, parent: str | None = None,
) -> list[str]:
    """Return up to ``_MATCH_LIMIT`` stored references starting with ``prefix``."""
    if table == 'records' and selection is None:
        from daecore.memory.consent import consent_state
        from daecore.memory.policy import canonical_selection_sql

        eligible, parameters = canonical_selection_sql(consent_state())
        selection = f'SELECT r.id FROM record_queries r WHERE {eligible}', parameters
    upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
    eligible = (
        f'AND EXISTS (SELECT 1 FROM ({selection[0]}) eligible_reference '
        f'WHERE eligible_reference.id={table}.{parent or column}) '
    ) if selection is not None else ''
    parameters = selection[1] if selection is not None else ()
    rows = conn.execute(
        f"SELECT {column} AS value FROM {table} "  # noqa: S608 - fixed identifiers
        f"WHERE {column} >= ? AND {column} < ? {eligible}ORDER BY {column} LIMIT ?",
        (prefix, upper, *parameters, _MATCH_LIMIT),
    ).fetchall()
    return [str(row["value"]) for row in rows]


def resolve_record_reference(
    store: Any,
    reference: object,
    *,
    expected: EvidenceKind | Iterable[EvidenceKind],
    operation: str,
) -> str:
    """Return the one canonical stored-record reference ``reference`` names.

    Refuses before touching the store when the namespace itself denies the
    operation, so an imported or corpus reference never reaches an owned-memory
    write path by way of a lookup that happened to succeed.
    """
    parsed = require_kind(reference, expected, operation=operation)
    if parsed.is_canonical:
        # A canonical reference needs no expansion, and existence is the
        # mutation owner's verdict to give -- probing here would add a read
        # to every mutation and decide nothing the operation does not decide
        # better itself.
        return parsed.text
    return resolve(
        parsed.text,
        _candidates(store.database._connection(), "records", "id", parsed.text),
        operation=operation,
    )


def resolve_erasure_reference(connection: Any, reference: object) -> str:
    """Resolve owned identity for erasure, including held and unpublished rows."""
    operation = 'permanent erasure'
    parsed = require_kind(reference, EvidenceKind.MEMORY, operation=operation)
    if parsed.is_canonical:
        return parsed.text
    return resolve(
        parsed.text,
        _candidates(connection, 'records', 'id', parsed.text,
                    selection=('SELECT id FROM records', ())),
        operation=operation,
    )


def resolve_correction_reference(store: Any, reference: object, *, operation: str) -> str:
    """Return the one canonical correction id ``reference`` names.

    An abbreviated decision ID resolves among corrections whose owned subjects are visible to the reader.
    """
    parsed = require_kind(reference, EvidenceKind.CORRECTION, operation=operation)
    if parsed.is_canonical:
        return parsed.text
    return resolve(parsed.text, store.database.matching_correction_ids(parsed.text, limit=_MATCH_LIMIT),
                   operation=operation)


def resolve_evidence_reference(
    reference: object,
    *,
    store: Any | None = None,
    index_conn: Any | None = None,
    selections: Mapping[EvidenceKind, tuple[str, tuple]] | None = None,
) -> str:
    """Resolve any typed reference against whichever lane owns its kind.

    Inspection reads both owned memory and corpus evidence, so an abbreviation
    is resolved by the authority its namespace names -- never by trying one
    lane and falling through to the other. Reader selections name eligible ids;
    the document selection names files, admitting their headings too. Apply
    these before the match limit, so hidden candidates neither disclose ids
    nor crowd out visible matches. Memory always enforces consent and holds.
    """
    parsed = parse_lookup(reference)
    selection = (selections or {}).get(parsed.kind)
    if parsed.is_canonical and selection is None:
        return parsed.text
    if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
        if store is None:
            raise UnknownEvidenceReference(
                parsed, f"the memory store is unavailable, so {parsed.text} cannot be resolved",
                reason='store_unavailable',
            )
        conn, table = store.database._connection(), "records"
    elif parsed.kind in (EvidenceKind.CORPUS, EvidenceKind.DOCUMENT):
        if index_conn is None:
            raise UnknownEvidenceReference(
                parsed, f"no corpus index is served, so {parsed.text} cannot be resolved",
                reason='index_unavailable',
            )
        if parsed.kind is EvidenceKind.DOCUMENT:
            if selection is None:
                raise UnknownEvidenceReference(parsed, 'document abbreviations require a visible-file selection',
                                               reason='selection_required')
            # A text document's handles are its outline entries, the first of
            # which shares the file's id; a records file has only its row.
            candidates = sorted({
                *_candidates(index_conn, "documents", "id", parsed.text, selection=selection),
                *_candidates(index_conn, "document_outline", "id", parsed.text,
                             selection=selection, parent='document_id'),
            })[:_MATCH_LIMIT]
            return resolve(parsed.text, candidates, operation="inspection")
        conn, table = index_conn, "chunks"
    else:
        raise UnknownEvidenceReference(
            parsed, f"{parsed.text} is {parsed.kind.label} and is not an inspectable reference", reason='uninspectable',
        )
    return resolve(
        parsed.text,
        _candidates(conn, table, "id", parsed.text, selection=selection),
        operation="inspection",
    )


__all__ = [
    "resolve_correction_reference",
    "resolve_erasure_reference",
    "resolve_evidence_reference",
    "resolve_record_reference",
]
