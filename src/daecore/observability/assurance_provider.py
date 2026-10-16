"""Feature-owned assurance provider for event-schema integrity."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from daecore.assurance.campaign import CampaignWorkPlan, digest_identity
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.observability.rotate import rotated_log_paths
from daecore.observability.semconv import LOG_SCHEMAS, verify_event_logs
from daecore.observability.telemetry_seal import archive_segment_paths
from daecore.path_lock import serialized_path
from daecore.private_files import control_descriptor
from daecore.time_utils import parse_time, utc_now

_INTEGRITY_FAILURE_CODES = frozenset({
    "read_error",
    "telemetry_key_unavailable",
    "unreadable_archive_segment",
    "unreadable_sealed_line",
})


@dataclass(frozen=True, slots=True)
class _EventSegmentPrefix:
    log_name: str
    file_id: tuple[int, int]
    size: int
    sha256: str

    def identity_material(self) -> dict[str, object]:
        return {
            "log_name": self.log_name,
            "file_id": list(self.file_id),
            "size": self.size,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class _EventLogSnapshot:
    segments: tuple[_EventSegmentPrefix, ...]
    identity_digest: str

    @property
    def work_units(self) -> int:
        return max(1, sum(segment.size for segment in self.segments))


def _prefix_digest(fd: int, size: int) -> str:
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        block = os.read(fd, min(128 * 1024, remaining))
        if not block:
            raise OSError("event log was truncated during identity capture")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _retained_event_paths(base: Path, log_name: str) -> tuple[Path, ...]:
    ring = rotated_log_paths(base)
    if log_name != "queries":
        return ring
    return (*archive_segment_paths(base), *ring)


def _capture_event_log_snapshot(home: Path) -> _EventLogSnapshot:
    segments: list[_EventSegmentPrefix] = []
    for log_name, schema in sorted(LOG_SCHEMAS.items()):
        base = home / schema.filename
        candidates = _retained_event_paths(base, log_name)
        if not candidates:
            continue
        with serialized_path(base):
            candidates = _retained_event_paths(base, log_name)
            for path in candidates:
                with control_descriptor(path) as fd:
                    stat = os.fstat(fd)
                    segments.append(
                        _EventSegmentPrefix(
                            log_name=log_name,
                            file_id=(int(stat.st_dev), int(stat.st_ino)),
                            size=int(stat.st_size),
                            sha256=_prefix_digest(fd, int(stat.st_size)),
                        )
                    )
    ordered = tuple(
        sorted(
            segments,
            key=lambda item: (item.log_name, item.file_id, item.size, item.sha256),
        )
    )
    identity = digest_identity({
        "schema": "daecore.append-only-event-subject.v2",
        "segments": [item.identity_material() for item in ordered],
    })
    return _EventLogSnapshot(ordered, identity)


def _revalidate_event_log_snapshot(home: Path, snapshot: _EventLogSnapshot) -> str:
    by_log: dict[str, list[_EventSegmentPrefix]] = {}
    for segment in snapshot.segments:
        by_log.setdefault(segment.log_name, []).append(segment)
    for log_name, planned in sorted(by_log.items()):
        schema = LOG_SCHEMAS[log_name]
        base = home / schema.filename
        with serialized_path(base):
            expected = {segment.file_id: segment for segment in planned}
            current: dict[tuple[int, int], tuple[int, str | None]] = {}
            candidates = _retained_event_paths(base, log_name)
            for path in candidates:
                with control_descriptor(path) as fd:
                    stat = os.fstat(fd)
                    file_id = (int(stat.st_dev), int(stat.st_ino))
                    if file_id in current:
                        return digest_identity({
                            "schema": "daecore.append-only-event-subject-invalid.v2",
                            "planned": snapshot.identity_digest,
                            "reason": "duplicate_file_identity",
                        })
                    segment = expected.get(file_id)
                    digest = (_prefix_digest(fd, segment.size)
                              if segment is not None and stat.st_size >= segment.size else None)
                    current[file_id] = (int(stat.st_size), digest)
            for segment in planned:
                candidate = current.get(segment.file_id)
                if candidate is None:
                    reason = "planned_segment_missing"
                elif candidate[0] < segment.size:
                    reason = "planned_segment_truncated"
                elif candidate[1] != segment.sha256:
                    reason = "planned_prefix_changed"
                else:
                    continue
                return digest_identity({
                    "schema": "daecore.append-only-event-subject-invalid.v2",
                    "planned": snapshot.identity_digest,
                    "reason": reason,
                })
    return snapshot.identity_digest


class EventSchemaProvider:
    """Verify retained event rows without persisting names or payloads."""

    provider_id = "observability.event-schema.provider"
    # 3: files and records scanned are measures, not observation facts.
    provider_version = "3"
    persistent_threshold = 3
    persistent_window = timedelta(hours=24)

    def __init__(
        self,
        home: Path,
        *,
        report_supplier: Callable[[], Any] | None = None,
        full_report_supplier: Callable[[], Any] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._report_supplier = report_supplier or (lambda: verify_event_logs(self._home))
        self._full_report_supplier = full_report_supplier or (
            lambda: verify_event_logs(self._home, include_query_archive=True)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        return self._observe(health, self._report_supplier)

    def observe_campaign(self, health: HealthContract) -> ProviderResult:
        """Verify the live event rings plus all retained query archives."""
        return self._observe(health, self._full_report_supplier)

    def _observe(
        self,
        health: HealthContract,
        report_supplier: Callable[[], Any],
    ) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("event-schema provider received the wrong health contract")
        try:
            report = report_supplier()
            counts = self._classify(report)
            measures = {
                "files_checked": _nonnegative_int(_value(report, "files_checked")),
                "records_checked": _nonnegative_int(_value(report, "records_checked")),
            }
        except Exception:  # noqa: BLE001 - provider result must remain content-free
            return self._result(
                ObservationVerdict.FAIL,
                "event_schema_probe_crashed",
                {"probe_crashes": 1},
            )
        if counts['integrity_failures']:
            verdict, reason = ObservationVerdict.FAIL, 'event_schema_integrity_failed'
        elif counts['persistent_unknown_names']:
            verdict, reason = ObservationVerdict.FAIL, 'event_schema_patch_required'
        elif counts['issues']:
            verdict, reason = ObservationVerdict.WARN, 'event_schema_drift'
        else:
            verdict, reason = ObservationVerdict.PASS, 'event_schema_verified'
        # Schema-owned names and positions are useful; raw event values and
        # exception messages may contain query text and never enter Doctor.
        details = tuple(
            f"{_value(issue, 'log_name')}: line {_value(issue, 'line')}, {_value(issue, 'code')}"[:512]
            for issue in _value(report, 'issues')[:20]
        )
        return replace(self._result(verdict, reason, counts, measures), details=details)

    def _classify(self, report: Any) -> dict[str, int]:
        issues = _value(report, "issues")
        if not isinstance(issues, list | tuple):
            raise ValueError("event verification report has no issue sequence")
        window_end = parse_time(_value(report, "verified_at")) or self._clock()
        window_start = window_end - self.persistent_window
        unknown_counts: dict[str, int] = {}
        integrity_failures = 0
        for issue in issues:
            issue_code = _value(issue, "code")
            if issue_code in _INTEGRITY_FAILURE_CODES:
                integrity_failures += 1
            if issue_code != "unknown_event_name":
                continue
            name = _value(issue, "event_name")
            occurred_at = parse_time(_value(issue, "event_timestamp"))
            if not isinstance(name, str) or occurred_at is None:
                continue
            if window_start <= occurred_at <= window_end:
                unknown_counts[name] = unknown_counts.get(name, 0) + 1
        return {
            "integrity_failures": integrity_failures,
            "issues": len(issues),
            "persistent_unknown_names": sum(
                count >= self.persistent_threshold for count in unknown_counts.values()
            ),
            "unknown_name_issues": sum(unknown_counts.values()),
        }

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
        measures: Mapping[str, int] | None = None,
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            measures=measures or {},
        )


class EventSchemaCampaignProvider:
    """Pin retained event prefixes while allowing legitimate tail appends.

    Event logs remain live while Doctor runs: health probes and external host
    telemetry may append even when Daecore mutation work is quiesced. Doctor
    therefore hashes every retained byte present at planning time and follows
    those file identities across rotation. Tail growth is permitted; a
    rewrite, truncation, or dropped planned segment invalidates the campaign.
    """

    def __init__(self, provider: EventSchemaProvider, home: Path | str) -> None:
        self._provider = provider
        self._home = Path(home)
        self._snapshot: _EventLogSnapshot | None = None
        self.provider_id = provider.provider_id
        self.provider_version = provider.provider_version

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("event-schema campaign provider received the wrong contract")

    def plan(self, health: HealthContract) -> CampaignWorkPlan:
        self._require_health(health)
        snapshot = _capture_event_log_snapshot(self._home)
        self._snapshot = snapshot
        return CampaignWorkPlan(
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            work_units=snapshot.work_units,
            work_unit="bytes",
            scratch_bytes=0,
            identity_digest=snapshot.identity_digest,
            action="Checking event records . . .",
        )

    def observe_campaign(
        self,
        health: HealthContract,
        plan: CampaignWorkPlan,
        advance,
    ) -> ProviderResult:
        self._require_health(health)
        snapshot = self._snapshot
        if snapshot is None or plan.identity_digest != snapshot.identity_digest:
            raise ValueError("event-schema campaign plan is not active")
        if _revalidate_event_log_snapshot(self._home, snapshot) != plan.identity_digest:
            raise ValueError("event logs changed before bounded verification")
        result = self._provider.observe_campaign(health)
        advance(plan.work_units)
        return result

    def identity_digest(self, health: HealthContract) -> str:
        self._require_health(health)
        if self._snapshot is None:
            return _capture_event_log_snapshot(self._home).identity_digest
        return _revalidate_event_log_snapshot(self._home, self._snapshot)


def _nonnegative_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("event verification count must be a non-negative integer")
    return value


def _value(source: Any, field: str) -> Any:
    value = getattr(source, field, None)
    if value is not None:
        return value
    if isinstance(source, Mapping):
        return source.get(field)
    return None


__all__ = ["EventSchemaCampaignProvider", "EventSchemaProvider"]
