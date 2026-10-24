"""Disk observations and comparisons shared by operation-specific admission.

Callers own paths, peak-byte formulas, safety margins, and what to do when
capacity is unknown. These helpers neither create paths nor reclaim space.
"""
from __future__ import annotations

import shutil
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


def free_bytes(path: str | Path) -> int:
    """Observe the given path's volume; preserve OS errors for the caller."""
    return shutil.disk_usage(path).free


def capacity_sufficient(required_bytes: int, available_bytes: int | None, *, complete: bool = True) -> bool | None:
    """A lower bound can prove a shortfall, but only a complete bound can fit."""
    if available_bytes is None:
        return None
    if available_bytes < required_bytes:
        return False
    return True if complete else None


@dataclass(frozen=True, slots=True)
class VolumeCapacity:
    path: Path
    required_bytes: int
    free_bytes: int


class CapacityProbeError(Exception):
    """The exact target and OS failure, for operation-specific diagnostics."""

    def __init__(self, path: Path, cause: OSError) -> None:
        super().__init__(str(cause))
        self.path = path
        self.cause = cause


def volume_capacities(requirements: Iterable[tuple[Path, int]]) -> Iterator[VolumeCapacity]:
    """Group requirements by volume, then observe free bytes one volume at a time.

    Every target must exist and identify its volume before any free-space
    probe. Keep first-volume order and the last target as its representative.
    Lazy free-space probes let a caller refuse a shortfall before observing
    later volumes. No observation reserves disk space against other writers.
    """
    by_device: dict[int, tuple[Path, int]] = {}
    for path, required_bytes in requirements:
        try:
            device = path.stat().st_dev
        except OSError as exc:
            raise CapacityProbeError(path, exc) from exc
        prior = by_device.get(device)
        by_device[device] = (path, required_bytes + (prior[1] if prior else 0))
    for path, required_bytes in by_device.values():
        try:
            available_bytes = free_bytes(path)
        except OSError as exc:
            raise CapacityProbeError(path, exc) from exc
        yield VolumeCapacity(path, required_bytes, available_bytes)
