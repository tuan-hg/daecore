from __future__ import annotations

from daecore.observability import profile_io
from daecore.retrieval.build import metrics as build_metrics
from daecore.retrieval.build.metrics import BuildMetrics


def test_metrics_accumulate_stages_and_reuse_sources(monkeypatch) -> None:
    samples = iter((100, 150))
    monkeypatch.setattr(build_metrics, "_process_peak_rss_bytes", lambda: next(samples))
    metrics = BuildMetrics(
        vectors_reused_candidate=3,
        vectors_reused_serving=4,
        vectors_reused_serving_by_id=1,
        vectors_reused_serving_by_content=3,
        repeated_work_upper_bound_items=2,
    )

    metrics.add_stage("parse", 0.010)
    metrics.add_stage("parse", 0.015)

    result = metrics.as_dict()
    assert result["stage_ms"] == {"parse": 25.0}
    assert result["vectors_reused"] == 7
    assert result["vectors_reused_serving_by_id"] == 1
    assert result["vectors_reused_serving_by_content"] == 3
    assert result["repeated_work_upper_bound_items"] == 2
    assert metrics.persistent_dict()["schema_version"] == (
        "daecore.candidate-build-metrics.v1"
    )
    assert metrics.peak_rss_bytes == 150


def test_profile_emission_is_explicitly_gated(monkeypatch) -> None:
    lines: list[str] = []
    monkeypatch.setenv("DAECORE_PROFILE_BUILD", "1")
    monkeypatch.setattr(profile_io, "profile_write", lines.append)
    monkeypatch.setattr(build_metrics, "_process_peak_rss_bytes", lambda: None)

    BuildMetrics().add_stage("embed", 0.002)

    assert lines == ["daecore profile: build_stage.embed 2.0ms"]


def test_unknown_stage_is_rejected() -> None:
    metrics = BuildMetrics()

    try:
        metrics.add_stage("unknown", 1.0)
    except ValueError as exc:
        assert "unknown build stage" in str(exc)
    else:  # pragma: no cover - assertion branch
        raise AssertionError("unknown stage must be rejected")


def test_embed_start_offset_is_recorded_once(monkeypatch) -> None:
    metrics = BuildMetrics(_started_at=10.0)
    observed = iter((12.5, 99.0))
    monkeypatch.setattr(build_metrics.time, "perf_counter", lambda: next(observed))

    metrics.mark_embed_started()
    metrics.mark_embed_started()

    assert metrics.as_dict()["embed_started_after_ms"] == 2500.0
