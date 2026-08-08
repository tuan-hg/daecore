"""Metrics and stage timing for one candidate-generation build."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from daecore import envconf
from daecore.observability import profile_io

STAGES = (
    "admit",
    "parse",
    "classify",
    "write",
    "embed",
    "graph",
    "memory",
    "verify",
    "commit",
    "prune",
)
LAST_CANDIDATE_BUILD_METRICS_META = "last_candidate_build_metrics"
BUILD_METRICS_SCHEMA_VERSION = "daecore.candidate-build-metrics.v1"


def _process_peak_rss_bytes() -> int | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        value = getattr(info, "peak_wset", None)
        if value is None:
            value = getattr(info, "rss", None)
        return int(value) if value is not None else None
    except Exception:  # noqa: BLE001 - metrics cannot break a build
        return None


@dataclass
class BuildMetrics:
    _started_at: float = field(default_factory=time.perf_counter, repr=False)
    stage_seconds: dict[str, float] = field(default_factory=dict)
    vectors_reused_candidate: int = 0
    vectors_reused_serving: int = 0
    vectors_reused_serving_by_id: int = 0
    vectors_reused_serving_by_content: int = 0
    vectors_embedded: int = 0
    facets_reused: int = 0
    classifications: int = 0
    memory_vectors_reused: int = 0
    memory_vectors_embedded: int = 0
    bytes_copied: int = 0
    candidate_adopted: bool = False
    quarantined_files: int = 0
    repeated_work_upper_bound_items: int = 0
    peak_rss_bytes: int | None = None
    embed_started_after_ms: float | None = None

    def mark_embed_started(self) -> None:
        """Record the real pre-embed offset once for interruption calibration."""
        if self.embed_started_after_ms is None:
            self.embed_started_after_ms = round(
                max(0.0, time.perf_counter() - self._started_at) * 1000,
                2,
            )

    def sample_peak_rss(self) -> None:
        observed = _process_peak_rss_bytes()
        if observed is not None:
            self.peak_rss_bytes = max(self.peak_rss_bytes or 0, observed)

    def add_stage(self, stage: str, seconds: float) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown build stage: {stage}")
        duration = max(0.0, float(seconds))
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.0) + duration
        self.sample_peak_rss()
        if bool(envconf.get("DAECORE_PROFILE_BUILD")):
            profile_io.profile_write(
                f"daecore profile: build_stage.{stage} "
                f"{duration * 1000:.1f}ms"
            )

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add_stage(stage, time.perf_counter() - started)

    def as_dict(self) -> dict[str, object]:
        peak_rss_mb = (
            round(self.peak_rss_bytes / (1024 * 1024), 2)
            if self.peak_rss_bytes is not None
            else None
        )
        return {
            "stage_ms": {
                stage: round(self.stage_seconds[stage] * 1000, 2)
                for stage in STAGES
                if stage in self.stage_seconds
            },
            "vectors_reused_candidate": self.vectors_reused_candidate,
            "vectors_reused_serving": self.vectors_reused_serving,
            "vectors_reused_serving_by_id": self.vectors_reused_serving_by_id,
            "vectors_reused_serving_by_content": (
                self.vectors_reused_serving_by_content
            ),
            "vectors_reused": (
                self.vectors_reused_candidate + self.vectors_reused_serving
            ),
            "vectors_embedded": self.vectors_embedded,
            "facets_reused": self.facets_reused,
            "classifications": self.classifications,
            "memory_vectors_reused": self.memory_vectors_reused,
            "memory_vectors_embedded": self.memory_vectors_embedded,
            "bytes_copied": self.bytes_copied,
            "candidate_adopted": self.candidate_adopted,
            "quarantined_files": self.quarantined_files,
            "repeated_work_upper_bound_items": (
                self.repeated_work_upper_bound_items
            ),
            "peak_rss_mb": peak_rss_mb,
            "embed_started_after_ms": self.embed_started_after_ms,
        }

    def persistent_dict(self) -> dict[str, object]:
        return {
            "schema_version": BUILD_METRICS_SCHEMA_VERSION,
            **self.as_dict(),
        }


__all__ = [
    "BUILD_METRICS_SCHEMA_VERSION",
    "BuildMetrics",
    "LAST_CANDIDATE_BUILD_METRICS_META",
    "STAGES",
]
