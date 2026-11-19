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


def logical_file_bytes(paths: Iterable[Path]) -> int:
    """Count copy demand, including hardlinked names; only absent files are zero."""
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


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


@dataclass(frozen=True, slots=True)
class CapacityAssessment:
    """Observed additional demand; incomplete evidence never establishes a fit."""

    volumes: tuple[VolumeCapacity, ...]
    complete: bool = True
    error: CapacityProbeError | None = None

    @property
    def shortfall(self) -> VolumeCapacity | None:
        return next((item for item in self.volumes
                     if capacity_sufficient(item.required_bytes, item.free_bytes) is False), None)

    @property
    def sufficient(self) -> bool | None:
        if self.shortfall is not None:
            return False
        return True if self.complete and self.error is None else None

    def to_dict(self) -> dict:
        return {
            'requirements_complete': self.complete,
            'sufficient': self.sufficient,
            'volumes': [{'path': str(item.path), 'additional_required_bytes': item.required_bytes,
                         'free_bytes': item.free_bytes} for item in self.volumes],
            'error': ({'path': str(self.error.path), 'reason': str(self.error.cause)}
                      if self.error is not None else None),
        }


def assess_capacity(requirements: Iterable[tuple[Path, int]], *, complete: bool = True,
                    other_phases: Iterable[Iterable[tuple[Path, int]]] = (),
                    margin_bytes: int = 0) -> CapacityAssessment:
    """Observe all affected volumes, retaining any partial evidence on failure."""
    volumes = []
    try:
        volumes.extend(volume_capacities(requirements, other_phases=other_phases, margin_bytes=margin_bytes))
    except CapacityProbeError as exc:
        return CapacityAssessment(tuple(volumes), complete=complete, error=exc)
    return CapacityAssessment(tuple(volumes), complete=complete)


def volume_capacities(requirements: Iterable[tuple[Path, int]], *,
                      other_phases: Iterable[Iterable[tuple[Path, int]]] = (),
                      margin_bytes: int = 0) -> Iterator[VolumeCapacity]:
    """Group requirements by volume, then observe free bytes one volume at a time.

    Every target must exist and identify its volume before any free-space
    probe. Keep first-volume order and the last target as its representative.
    Lazy free-space probes let a caller refuse a shortfall before observing
    later volumes. No observation reserves disk space against other writers.
    """
    by_device: dict[int, tuple[Path, int]] = {}
    devices = {}
    for phase in (requirements, *other_phases):
        totals = {}
        for path, required_bytes in phase:
            if path not in devices:
                try:
                    devices[path] = path.stat().st_dev
                except OSError as exc:
                    raise CapacityProbeError(path, exc) from exc
            device = devices[path]
            totals[device] = totals.get(device, 0) + required_bytes
            by_device[device] = (path, by_device.get(device, (path, 0))[1])
        for device, total in totals.items():
            path, peak = by_device[device]
            by_device[device] = (path, max(peak, total))
    for path, required_bytes in by_device.values():
        try:
            available_bytes = free_bytes(path)
        except OSError as exc:
            raise CapacityProbeError(path, exc) from exc
        yield VolumeCapacity(path, required_bytes + margin_bytes, available_bytes)
