"""Readable, valid evidence references for tests.

A test that needs "the dormant record" wants a name it can read in an
assertion, not a literal digest. These factories turn a short label into the
one canonical reference its kind would really carry, so fixtures stay legible
while every id under test satisfies the same grammar production does.

Labels are stable: the same label always yields the same reference within a
kind, and never across kinds. Use the literal spelling of a reference only
where the grammar itself is the subject -- parsing, refusal, collision, and
migration tests.
"""

from __future__ import annotations

from daecore.evidence_identity import EvidenceKind, derive

# Two real saved texts whose content hashes both begin with da682d06.
MEMORIES_WITH_SHARED_PREFIX = ('City archive shelf 10957.', 'City archive shelf 49392.')


def _labelled(kind: EvidenceKind, label: str) -> str:
    return derive(kind, f"daecore.test-fixture/{kind.value}/{label}")


def mem_ref(label: str = "default") -> str:
    """One Daecore-owned memory reference for ``label``."""
    return _labelled(EvidenceKind.MEMORY, label)


def imp_ref(label: str = "default") -> str:
    """One imported source-owned memory reference for ``label``."""
    return _labelled(EvidenceKind.IMPORTED, label)


def corp_ref(label: str = "default") -> str:
    """One corpus-evidence reference for ``label``."""
    return _labelled(EvidenceKind.CORPUS, label)


def doc_ref(label: str = "default") -> str:
    """One indexed document reference for ``label``."""
    return _labelled(EvidenceKind.DOCUMENT, label)


def evt_ref(label: str = "default") -> str:
    """One lifecycle-event reference for ``label``.

    Real events are minted from entropy; a labelled event id is a fixture
    convenience for tests that must name the same event twice.
    """
    return _labelled(EvidenceKind.EVENT, label)


def corr_ref(label: str = "default") -> str:
    """One correction-operation reference for ``label``."""
    return _labelled(EvidenceKind.CORRECTION, label)


def shown(reference: str) -> str:
    """How a tool response names ``reference`` when nothing it shows collides."""
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, parse_canonical

    parsed = parse_canonical(reference)
    return f"{parsed.kind.prefix}{parsed.body[:DISPLAY_BODY_LENGTH]}"


def stored(store, reference: str) -> str:
    """The canonical memory or correction reference a tool response's
    shortened ``reference`` names; refuses one that names none or several."""
    from daecore.evidence_identity import parse_lookup
    from daecore.memory.reference import resolve_correction_reference, resolve_record_reference

    if parse_lookup(reference).kind is EvidenceKind.CORRECTION:
        return resolve_correction_reference(store, reference, operation="test lookup")
    return resolve_record_reference(store, reference, expected=(EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
                                    operation="test lookup")


def colliding_refs(kind: EvidenceKind, shared_body: str, *suffixes: str) -> tuple[str, ...]:
    """Build references that deliberately share an abbreviated prefix.

    Collision behavior cannot be demonstrated with real digests, so ambiguity
    tests construct the reference set directly instead of relying on a
    production path that would have to be weakened to produce one.
    """
    from daecore.evidence_identity import CANONICAL_BODY_LENGTH

    built = []
    for suffix in suffixes:
        body = (shared_body + suffix).ljust(CANONICAL_BODY_LENGTH, "0")
        if len(body) != CANONICAL_BODY_LENGTH:
            raise ValueError("colliding reference body exceeds the canonical width")
        built.append(f"{kind.prefix}{body}")
    return tuple(built)


__all__ = [
    "MEMORIES_WITH_SHARED_PREFIX",
    "colliding_refs",
    "corp_ref",
    "corr_ref",
    "evt_ref",
    "imp_ref",
    "mem_ref",
    "shown",
    "stored",
]
