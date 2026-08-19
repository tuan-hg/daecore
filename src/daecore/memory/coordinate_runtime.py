"""Permanent coordinate producer and correction-rights policies."""

from __future__ import annotations

from daecore.memory.coordinates import Origin, normalize_origin_subtype

PRODUCER_KINDS = frozenset({
    "agent_write",
    "cascade_discovery",
    "coactivation",
    "convention_discovery",
    "declared_source",
    "native_import",
})


class CoordinateRuntimeError(ValueError):
    """A coordinate producer or transition violates the current contract."""


def stamp_origin(kind: str, *, producer: str | None = None) -> tuple[str, str | None]:
    """Return the immutable entry channel for one trusted producer."""

    if kind not in PRODUCER_KINDS:
        raise CoordinateRuntimeError(f"unknown coordinate producer kind {kind!r}")
    if kind == "declared_source":
        return Origin.DECLARED.value, None
    if kind == "cascade_discovery":
        return Origin.DISCOVERED.value, "cascade"
    if kind == "convention_discovery":
        return Origin.DISCOVERED.value, "convention"
    if kind == "coactivation":
        return Origin.DERIVED.value, "coactivation"
    if not str(producer or "").strip():
        raise CoordinateRuntimeError(f"{kind} requires a trusted producer identity")
    origin = Origin.AUTHORED if kind == "agent_write" else Origin.IMPORTED
    try:
        subtype = normalize_origin_subtype(
            origin,
            producer,
            allow_reserved=(origin is Origin.AUTHORED),
        )
    except ValueError as exc:
        raise CoordinateRuntimeError(str(exc)) from exc
    return origin.value, subtype


def correction_rights(*, origin: str, is_corpus: bool) -> tuple[bool, bool, bool]:
    """Return (supersede, merge, annotate) without conflating deny sets."""

    resolved = Origin(origin)
    if is_corpus:
        return False, False, False
    if resolved is Origin.IMPORTED:
        return False, False, True
    if resolved in {Origin.AUTHORED, Origin.DERIVED}:
        return True, True, True
    return False, False, False


__all__ = [
    "PRODUCER_KINDS",
    "CoordinateRuntimeError",
    "correction_rights",
    "stamp_origin",
]
