"""The typed evidence-identity authority.

Every durable evidence reference Daecore mints, stores, resolves, or prints
uses one grammar: a namespace prefix, an underscore, and a lowercase
hexadecimal body. The prefix states which authority owns the referent, so a
reference carries its own permissions instead of borrowing them from whichever
table the row happens to sit in.

The canonical body is a full SHA-256 width. Ordinary human output abbreviates
it to 128 bits, which stays copyable while remaining far beyond accidental
collision at any supported corpus size. A short form that would name two
different referents is an integrity condition: rendering lengthens it and
lookup refuses it. No resolver here selects a first match.

Domain modules keep their own derivation rules -- what content, source, or
geometry a hash is taken over -- and call this module only to mint, parse,
render, and resolve. That split keeps semantic identity where its meaning
lives while giving callers and tests one reference interface to learn.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Literal

CANONICAL_BODY_LENGTH = 64
"""Width of a canonical body: one full SHA-256 digest in hexadecimal."""

ABBREVIATED_BODY_LENGTH = 32
"""Ordinary human width: 128 bits, lengthened only to break a collision."""

DISPLAY_BODY_LENGTH = 16
"""Width in an agent's tool responses: 64 bits, lengthened to stay unambiguous
among the references one response shows. Any unique prefix resolves on input."""

MINIMUM_LOOKUP_LENGTH = 8
"""Shortest body a caller may type; anything shorter is under-specified."""

_ENTROPY_BYTES = CANONICAL_BODY_LENGTH // 2

_BODY_PATTERN = re.compile(r"[0-9a-f]+")


class EvidenceKind(Enum):
    """One evidence authority and the namespace that names it."""

    MEMORY = "mem"
    IMPORTED = "imp"
    CORPUS = "corp"
    EVENT = "evt"
    CORRECTION = "corr"
    EDGE = "edge"
    DOCUMENT = "doc"

    @property
    def prefix(self) -> str:
        return f"{self.value}_"

    @property
    def label(self) -> str:
        return _KIND_LABELS[self]


_KIND_LABELS: dict[EvidenceKind, str] = {
    EvidenceKind.MEMORY: "Daecore-owned memory",
    EvidenceKind.IMPORTED: "imported source-owned memory",
    EvidenceKind.CORPUS: "corpus evidence",
    EvidenceKind.EVENT: "memory lifecycle event",
    EvidenceKind.CORRECTION: "correction operation",
    EvidenceKind.EDGE: "typed relationship",
    EvidenceKind.DOCUMENT: "indexed document item",
}

OWNED_MEMORY_KINDS = frozenset({EvidenceKind.MEMORY})
"""Kinds that may enter correction, tier, and forget operations."""

_BY_VALUE: dict[str, EvidenceKind] = {kind.value: kind for kind in EvidenceKind}


def _assert_disjoint_namespaces() -> None:
    """Refuse a namespace that prefixes another; ambiguity would start here."""
    values = sorted(_BY_VALUE)
    for outer in values:
        for inner in values:
            if outer != inner and inner.startswith(outer):
                raise AssertionError(f"evidence namespace {inner!r} shadows {outer!r}")


_assert_disjoint_namespaces()


class EvidenceIdentityError(ValueError):
    """An evidence reference could not be used as the caller intended.

    ``code`` is the public refusal code of the cause, the same in every tool.
    """

    code = 'invalid_id'


class MalformedEvidenceReference(EvidenceIdentityError):
    """The text does not satisfy the evidence-reference grammar."""


class EvidenceKindMismatch(EvidenceIdentityError):
    """A well-formed reference names a kind the operation does not accept."""

    def __init__(self, reference: EvidenceReference, operation: str, accepted: frozenset[EvidenceKind]) -> None:
        self.reference = reference
        self.operation = operation
        self.accepted = accepted
        wanted = ", ".join(sorted(kind.prefix for kind in accepted))
        super().__init__(
            f"{reference.text} is {reference.kind.label} and cannot enter {operation}; "
            f"that operation accepts {wanted} references. {_redirect(reference.kind)}"
        )


class UnknownEvidenceReference(EvidenceIdentityError):
    """No known referent matches the reference."""

    code = 'not_found'

    def __init__(self, reference: EvidenceReference, message: str | None = None, *,
                 reason: Literal['no_match', 'store_unavailable', 'index_unavailable',
                                 'selection_required', 'uninspectable'] = 'no_match') -> None:
        self.reference = reference
        self.reason = reason
        super().__init__(message or f"no {reference.kind.label} matches {reference.text}")


class AmbiguousEvidenceReference(EvidenceIdentityError):
    """Several referents match; the caller must name one exactly."""

    code = 'ambiguous_id'

    def __init__(self, reference: EvidenceReference, matches: tuple[str, ...]) -> None:
        self.reference = reference
        self.matches = matches
        shown = ", ".join(matches[:5])
        more = "" if len(matches) <= 5 else ", and more"
        super().__init__(
            f"{reference.text} matches more than one {reference.kind.label} reference; "
            f"name one exactly: {shown}{more}"
        )


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """One parsed reference: its owning kind and its hexadecimal body.

    Constructed only by :func:`parse_lookup`, which has already validated the
    body. Re-checking it here would run the grammar twice on every parse for
    no added safety, since nothing outside this module builds one.
    """

    kind: EvidenceKind
    body: str

    @property
    def text(self) -> str:
        """The reference exactly as written."""
        return f"{self.kind.prefix}{self.body}"

    @property
    def is_canonical(self) -> bool:
        return len(self.body) == CANONICAL_BODY_LENGTH

    def __str__(self) -> str:
        return self.text


def _format_namespaces() -> str:
    """Render the namespace vocabulary for an error or help message."""
    return ", ".join(kind.prefix for kind in EvidenceKind)


def _split(reference: object) -> tuple[EvidenceKind, str]:
    if not isinstance(reference, str):
        raise MalformedEvidenceReference(
            f"evidence reference must be a string, got {type(reference).__name__}"
        )
    text = reference.strip()
    prefix, separator, body = text.partition("_")
    if not separator:
        raise MalformedEvidenceReference(
            "the reference is not a typed evidence reference; expected one of "
            f"{_format_namespaces()}"
        )
    kind = _BY_VALUE.get(prefix)
    if kind is None:
        raise MalformedEvidenceReference(
            "the reference names no evidence namespace; expected one of "
            f"{_format_namespaces()}"
        )
    if not _BODY_PATTERN.fullmatch(body):
        raise MalformedEvidenceReference(
            "the reference has a non-hexadecimal body; evidence bodies are "
            "lowercase hexadecimal"
        )
    return kind, body


def parse_lookup(reference: object) -> EvidenceReference:
    """Parse a reference a caller typed, which may be an abbreviation."""
    kind, body = _split(reference)
    if len(body) < MINIMUM_LOOKUP_LENGTH:
        raise MalformedEvidenceReference(
            "the reference is too short to identify anything; "
            f"give at least {MINIMUM_LOOKUP_LENGTH} hexadecimal characters"
        )
    if len(body) > CANONICAL_BODY_LENGTH:
        raise MalformedEvidenceReference(
            "the reference is longer than a canonical evidence "
            f"reference ({CANONICAL_BODY_LENGTH} hexadecimal characters)"
        )
    return EvidenceReference(kind, body)


def parse_canonical(reference: object) -> EvidenceReference:
    """Parse one full-width durable reference, refusing abbreviations."""
    parsed = parse_lookup(reference)
    if not parsed.is_canonical:
        raise MalformedEvidenceReference(
            "the reference is an abbreviation; durable evidence references "
            f"require all {CANONICAL_BODY_LENGTH} hexadecimal characters"
        )
    if reference != parsed.text:
        raise MalformedEvidenceReference(
            f"the reference is not the exact canonical spelling {parsed.text!r}"
        )
    return parsed


def classify(reference: object) -> EvidenceKind | None:
    """Return the reference's kind, or ``None`` when it is not one of ours.

    Bounded exactly as ``parse_lookup`` is. A caller that routes on the answer
    must not be handed a kind for text no resolver would ever accept.
    """
    try:
        return parse_lookup(reference).kind
    except MalformedEvidenceReference:
        return None


def _redirect(kind: EvidenceKind) -> str:
    if kind is EvidenceKind.IMPORTED:
        return "Imported memory changes through its source agent."
    if kind is EvidenceKind.CORPUS:
        return (
            "Corpus evidence changes at its source, not through memory mutations. "
            "Use exact inspection for the full source location if needed, then "
            "read the actual source with the host's tools. Repair it only within "
            "existing authorization; otherwise report the conflict and blocker."
        )
    if kind is EvidenceKind.EVENT:
        return "A lifecycle event records what happened; it is not a target."
    if kind is EvidenceKind.CORRECTION:
        return "A correction reference names one reversible operation."
    if kind is EvidenceKind.EDGE:
        return "An edge names one typed relationship between records; it is not a record."
    if kind is EvidenceKind.DOCUMENT:
        return (
            "A document item names an indexed file or one of its headings; it changes "
            "only at its source."
        )
    return "Use the exact owned-memory reference instead."


def require_kind(
    reference: object,
    expected: EvidenceKind | Iterable[EvidenceKind],
    *,
    operation: str,
) -> EvidenceReference:
    """Admit a reference only when its namespace grants the operation.

    This is the fail-closed cross-kind gate. It runs before any store lookup,
    so an operation reserved for owned memory refuses a source-owned reference
    on the reference alone rather than on whichever table answered first.
    """
    accepted = (
        frozenset({expected})
        if isinstance(expected, EvidenceKind)
        else frozenset(expected)
    )
    if not accepted:
        raise ValueError("require_kind needs at least one accepted kind")
    parsed = parse_lookup(reference)
    if parsed.kind not in accepted:
        raise EvidenceKindMismatch(parsed, operation, accepted)
    return parsed


def require_canonical_kind(
    reference: object,
    expected: EvidenceKind | Iterable[EvidenceKind],
    *,
    operation: str,
) -> EvidenceReference:
    """Require both the owning namespace and full durable width."""
    parsed = require_kind(reference, expected, operation=operation)
    if not parsed.is_canonical:
        raise MalformedEvidenceReference(
            f"the reference is an abbreviation; {operation} requires the "
            f"full {CANONICAL_BODY_LENGTH}-character evidence body"
        )
    if reference != parsed.text:
        raise MalformedEvidenceReference(
            f"the reference is not the exact canonical spelling {parsed.text!r}; "
            f"{operation} stores references without normalization"
        )
    return parsed


def derive(kind: EvidenceKind, preimage: str) -> str:
    """Mint a deterministic reference over a domain-supplied preimage.

    The caller owns the preimage: what it includes, its domain-separation
    token, and its normalization are semantic decisions belonging to the
    domain, not to this module. The preimage may be content, source provenance,
    geometry, or typed endpoints; this authority supplies only the hash width
    and namespace grammar.
    """
    digest = hashlib.sha256(preimage.encode("utf-8")).hexdigest()
    return f"{kind.prefix}{digest}"


def mint(kind: EvidenceKind) -> str:
    """Mint a non-repeating reference for a kind with no stable preimage.

    Ordinary lifecycle events and correction operations are occurrences, not
    content: two of them may agree in every observable field and still be
    different facts, so their identity is entropy rather than a digest. A
    replayable operation that already owns a unique durable operation id may
    instead call :func:`derive` with that id in a domain-separated preimage;
    this preserves one event occurrence across crash/retry without conflating
    separate operations.
    """
    return f"{kind.prefix}{secrets.token_hex(_ENTROPY_BYTES)}"


def _canonical_peers(among: Iterable[object]) -> tuple[EvidenceReference, ...]:
    parsed: list[EvidenceReference] = []
    for peer in among:
        try:
            parsed.append(parse_canonical(peer))
        except MalformedEvidenceReference:
            continue
    return tuple(parsed)


def _common_prefix_length(left: str, right: str) -> int:
    width = 0
    for left_char, right_char in zip(left, right, strict=True):
        if left_char != right_char:
            break
        width += 1
    return width


def abbreviate_many(
    references: Iterable[object],
    *,
    minimum: int = ABBREVIATED_BODY_LENGTH,
) -> tuple[str, ...]:
    """Render canonical peers in one near-linear pass.

    Immediate neighbours in sorted digest order are the only values that can
    share a reference's longest prefix. Parsing and sorting happen once, so a
    large human listing does not repeatedly rescan the same peer set.
    """

    parsed = tuple(parse_canonical(reference) for reference in references)
    if not parsed:
        return ()
    floor = max(MINIMUM_LOOKUP_LENGTH, min(minimum, CANONICAL_BODY_LENGTH))
    widths: dict[tuple[EvidenceKind, str], int] = {}
    by_kind: dict[EvidenceKind, set[str]] = {}
    for reference in parsed:
        by_kind.setdefault(reference.kind, set()).add(reference.body)
    for kind, unique_bodies in by_kind.items():
        bodies = sorted(unique_bodies)
        for index, body in enumerate(bodies):
            shared = 0
            if index:
                shared = max(shared, _common_prefix_length(body, bodies[index - 1]))
            if index + 1 < len(bodies):
                shared = max(shared, _common_prefix_length(body, bodies[index + 1]))
            widths[(kind, body)] = min(len(body), max(floor, shared + 1))
    return tuple(
        f"{reference.kind.prefix}"
        f"{reference.body[:widths[(reference.kind, reference.body)]]}"
        for reference in parsed
    )


def abbreviate(
    reference: object,
    *,
    among: Iterable[object] = (),
    minimum: int = ABBREVIATED_BODY_LENGTH,
) -> str:
    """Render a reference for a person, lengthening to stay unambiguous.

    ``among`` contains canonical references displayed in the same context.
    When a peer of the same kind shares the abbreviated body, the rendering
    grows until it names one referent. Use :func:`abbreviate_many` when
    rendering a collection; calling this once per row would rescan the peers.
    """
    parsed = parse_canonical(reference)
    peers = tuple(
        peer.text
        for peer in _canonical_peers(among)
        if peer.text != parsed.text
    )
    return abbreviate_many((parsed.text, *peers), minimum=minimum)[0]


def resolve(
    reference: object,
    candidates: Iterable[object],
    *,
    expected: EvidenceKind | Iterable[EvidenceKind] | None = None,
    operation: str = "this operation",
) -> str:
    """Resolve a possibly abbreviated reference against known referents.

    Returns the one canonical reference that matches. Several matches is an
    integrity condition rather than a ranking problem, so this raises with the
    exact longer references a caller can use instead of choosing among them.
    """
    parsed = (
        require_kind(reference, expected, operation=operation)
        if expected is not None
        else parse_lookup(reference)
    )
    canonical_candidates = tuple(parse_canonical(candidate) for candidate in candidates)
    matches = sorted({
        candidate.text
        for candidate in canonical_candidates
        if candidate.kind is parsed.kind and candidate.body.startswith(parsed.body)
    })
    if not matches:
        raise UnknownEvidenceReference(parsed)
    if len(matches) > 1:
        raise AmbiguousEvidenceReference(parsed, tuple(matches))
    return matches[0]


def sql_reference_check(
    column: str,
    kinds: EvidenceKind | Iterable[EvidenceKind],
    *,
    lookup: bool = False,
) -> str:
    """Render a SQLite CHECK expression admitting only typed references.

    Persisted identity columns enforce the same grammar the parser does, so a
    row carrying an untyped or wrong-width reference cannot be written even by
    a path that bypassed the application layer. The expression is explicitly
    false for NULL: a SQLite CHECK passes on NULL, and a TEXT PRIMARY KEY does
    not imply NOT NULL, so a column relying on this alone would otherwise
    accept a missing identity -- repeatedly. With ``lookup`` the reference may
    be shortened as ``parse_lookup`` allows.
    """
    accepted = (
        (kinds,) if isinstance(kinds, EvidenceKind) else tuple(dict.fromkeys(kinds))
    )
    if not accepted:
        raise ValueError("sql_reference_check needs at least one kind")
    clauses = []
    for kind in accepted:
        width = len(kind.prefix) + CANONICAL_BODY_LENGTH
        start = len(kind.prefix) + 1
        length = (f"length({column}) BETWEEN {len(kind.prefix) + MINIMUM_LOOKUP_LENGTH} AND {width}"
                  if lookup else f"length({column}) = {width}")
        clauses.append(
            f"({column} IS NOT NULL AND {length}"
            f" AND substr({column}, 1, {len(kind.prefix)}) = '{kind.prefix}'"
            f" AND substr({column}, {start}) NOT GLOB '*[^0-9a-f]*')"
        )
    return "(\n        " + "\n        OR ".join(clauses) + "\n    )"


__all__ = [
    "ABBREVIATED_BODY_LENGTH",
    "CANONICAL_BODY_LENGTH",
    "DISPLAY_BODY_LENGTH",
    "MINIMUM_LOOKUP_LENGTH",
    "OWNED_MEMORY_KINDS",
    "AmbiguousEvidenceReference",
    "EvidenceIdentityError",
    "EvidenceKind",
    "EvidenceKindMismatch",
    "MalformedEvidenceReference",
    "UnknownEvidenceReference",
    "abbreviate",
    "abbreviate_many",
    "classify",
    "derive",
    "mint",
    "parse_canonical",
    "parse_lookup",
    "require_canonical_kind",
    "require_kind",
    "resolve",
    "sql_reference_check",
]
