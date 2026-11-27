"""Repeatable, tuple-compatible reader units indexed by physical line."""
from __future__ import annotations

from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from io import StringIO

from daecore.documents.model import DocumentUnit


@dataclass(frozen=True, slots=True)
class _UnitHash:
    """Give tuple its original element hash. Hashing the integer again can change it."""

    value: int

    def __hash__(self):
        return self.value


class LineUnits(Sequence[DocumentUnit]):
    """Keep only the physical line number per record. A repeatable lookup supplies its location."""

    def __init__(self, lines: array, unit_at: Callable[[int, int], DocumentUnit]):
        self._unit_at = unit_at
        self._lines = lines

    def __len__(self):
        return len(self._lines)

    def __eq__(self, other):
        if not isinstance(other, (LineUnits, tuple)):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=True))

    def __hash__(self):
        # Let tuple mix the hashes without keeping all the located units alive.
        return hash(tuple(_UnitHash(hash(unit)) for unit in self))

    def __repr__(self):
        out = StringIO()
        out.write('(')
        for ordinal, unit in enumerate(self):
            if ordinal:
                out.write(', ')
            out.write(repr(unit))
        out.write(',)' if len(self) == 1 else ')')
        return out.getvalue()

    def __getitem__(self, ordinal):
        if isinstance(ordinal, slice):
            return tuple(self[i] for i in range(*ordinal.indices(len(self))))
        line = self._lines[ordinal]
        if ordinal < 0:
            ordinal += len(self)
        return self._unit_at(ordinal, line)
