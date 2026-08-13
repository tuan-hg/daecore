"""Daemon automatic-build deferral: a daemon never self-fences.

When the automatic index build resolves `offline-required`, the daemon records a
durable skip and waits for an operator refresh instead of entering the exclusive
maintenance fence itself. These tests fake the residency decision at the seam.
"""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from daecore.inference.residency import (
    BuildClass,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
)
from daecore.operations import resource_posture as rp
from daecore.server import lifecycle


def _decision(mode: ResidencyMode) -> ResidencyDecision:
    return ResidencyDecision(
        mode=mode,
        rule="test-rule",
        reason="test reason for the operator",
        build_class=BuildClass.FULL,
        vram_total_mb=4096.0,
        vram_free_mb=128.0,
        ram_total_mb=8192.0,
        ram_available_mb=2048.0,
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        quantized_free_mb=0.0,
        profile_used=False,
        override=None,
    )


@pytest.fixture
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    config = SimpleNamespace(index_path=tmp_path / "index.db", embedder_model="test-embedder")
    monkeypatch.setattr(lifecycle, "_get_config", lambda: config)
    return config


def test_daemon_defers_offline_required_build_without_running_the_kernel(_home, monkeypatch):
    # Behavior: an offline-required automatic build is deferred — the daemon
    # records the skip and NEVER takes the lease/runs the kernel (a daemon never
    # self-fences). Killing mutation: falling through to the build kernel, which
    # would try to fence from inside the live daemon.
    monkeypatch.setattr(rp, "decide_daemon_build_residency", lambda _c: _decision(ResidencyMode.OFFLINE_REQUIRED))
    monkeypatch.setattr(
        lifecycle, "_background_rebuild_and_swap_leased",
        lambda: pytest.fail("kernel must not run for an offline-required build"),
    )

    result = lifecycle._background_rebuild_and_swap()

    assert result is False
    record = rp.read_daemon_residency_skip(_home)
    assert record is not None
    assert record["mode"] == "offline-required"


def test_daemon_defer_appends_no_error_reindex_event(_home, monkeypatch):
    # Behavior: the deferral is NOT a build failure — no error reindex event is
    # appended for it. Killing mutation: routing the skip through the kernel's
    # error-event path (which would spam the daemon event log with false errors).
    monkeypatch.setattr(rp, "decide_daemon_build_residency", lambda _c: _decision(ResidencyMode.OFFLINE_REQUIRED))
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap_leased", lambda: True)
    events = []
    monkeypatch.setattr(
        "daecore.server.watcher._append_reindex_event",
        lambda ev: events.append(ev),
        raising=False,
    )

    lifecycle._background_rebuild_and_swap()

    assert events == []


def test_daemon_reports_when_the_durable_skip_marker_cannot_be_written(
    _home, monkeypatch, capsys,
):
    monkeypatch.setattr(
        rp,
        "decide_daemon_build_residency",
        lambda _c: _decision(ResidencyMode.OFFLINE_REQUIRED),
    )
    monkeypatch.setattr(rp, "record_daemon_residency_skip", lambda *_a: False)

    assert lifecycle._background_rebuild_and_swap() is False

    assert "residency skip marker could not be recorded" in capsys.readouterr().err


def test_daemon_records_skip_when_kernel_raises_escalation_mid_build(_home, monkeypatch):
    # Backstop: a residency change AFTER the pre-lease check surfaces as a kernel
    # ResidencyEscalationRequired. It is recorded as a skip, not a crash and not
    # a build error. Killing mutation: letting the escalation crash the daemon
    # scheduler, or classifying it as a build failure.
    monkeypatch.setattr(rp, "decide_daemon_build_residency", lambda _c: _decision(ResidencyMode.SEQUENTIAL))
    monkeypatch.setattr(
        "daecore.storage.index_generations.generation_lease",
        lambda _p: nullcontext(),
        raising=False,
    )

    def _kernel_escalates():
        raise ResidencyEscalationRequired(_decision(ResidencyMode.OFFLINE_REQUIRED))

    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap_leased", _kernel_escalates)

    result = lifecycle._background_rebuild_and_swap()

    assert result is False
    assert rp.read_daemon_residency_skip(_home) is not None


def test_daemon_clears_skip_after_a_successful_build(_home, monkeypatch):
    # Behavior: a later SUCCESSFUL automatic build clears a stale skip record.
    # Killing mutation: never clearing, so a recovered host shows a stale
    # deferral forever.
    rp.record_daemon_residency_skip(_home, _decision(ResidencyMode.OFFLINE_REQUIRED))
    assert rp.read_daemon_residency_skip(_home) is not None

    monkeypatch.setattr(rp, "decide_daemon_build_residency", lambda _c: _decision(ResidencyMode.SEQUENTIAL))
    monkeypatch.setattr(
        "daecore.storage.index_generations.generation_lease",
        lambda _p: nullcontext(),
        raising=False,
    )
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap_leased", lambda: True)

    result = lifecycle._background_rebuild_and_swap()

    assert result is True
    assert rp.read_daemon_residency_skip(_home) is None


def test_daemon_does_not_clear_skip_when_build_makes_no_swap(_home, monkeypatch):
    # Boundary: a build that returns False (nothing swapped / failed) must NOT
    # clear the skip — only a real successful build does. Killing mutation:
    # clearing unconditionally after the lease block.
    rp.record_daemon_residency_skip(_home, _decision(ResidencyMode.OFFLINE_REQUIRED))
    monkeypatch.setattr(rp, "decide_daemon_build_residency", lambda _c: _decision(ResidencyMode.SEQUENTIAL))
    monkeypatch.setattr(
        "daecore.storage.index_generations.generation_lease",
        lambda _p: nullcontext(),
        raising=False,
    )
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap_leased", lambda: False)

    result = lifecycle._background_rebuild_and_swap()

    assert result is False
    assert rp.read_daemon_residency_skip(_home) is not None


def test_leased_kernel_reraises_residency_escalation_instead_of_logging_error(_home, monkeypatch):
    # Behavior: the leased kernel re-raises ResidencyEscalationRequired so the
    # caller can record a skip — it is NOT swallowed into an error reindex event
    # like a genuine build failure. Killing mutation: dropping the isinstance
    # re-raise so the escalation is logged as "build failed" and never deferred.
    def _build_escalates(_config, _registry, **_kwargs):
        raise ResidencyEscalationRequired(_decision(ResidencyMode.OFFLINE_REQUIRED))

    monkeypatch.setattr(
        "daecore.retrieval.indexer._build_global_index_leased", _build_escalates, raising=False
    )
    monkeypatch.setattr("daecore.workspace.registry.load_registry", lambda: object(), raising=False)
    events = []
    monkeypatch.setattr(
        "daecore.server.watcher._append_reindex_event",
        lambda ev: events.append(ev),
        raising=False,
    )

    with pytest.raises(ResidencyEscalationRequired):
        lifecycle._background_rebuild_and_swap_leased()

    assert events == []
