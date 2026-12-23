from __future__ import annotations

from datetime import UTC, datetime


def _health():
    from daecore.daemon.assurance import assurance_declarations

    return next(
        health
        for health in assurance_declarations().health_contracts
        if health.health_id == "background.mcp-continuity.health"
    )


def _event(kind: str, **fields: object) -> dict[str, object]:
    return {
        "timestamp": "2026-08-14T12:00:00Z",
        "kind": f"mcp_continuity.{kind}",
        "level": "info",
        **fields,
    }


def _observe(tmp_path, rows):
    from daecore.daemon.assurance_provider.connections import McpContinuityProvider

    provider = McpContinuityProvider(
        tmp_path,
        event_source=lambda: tuple(rows),
        clock=lambda: datetime(2026, 8, 14, 12, 1, tzinfo=UTC),
    )
    return provider.observe(_health())


def test_planned_maintenance_and_recovery_are_correlated(tmp_path) -> None:
    result = _observe(
        tmp_path,
        (
            _event(
                "planned",
                correlation_id="episode-planned",
                maintenance_correlation_id="maintenance-1",
                reason="daemon_closed",
            ),
            _event("recovered", correlation_id="episode-planned"),
        ),
    )

    assert result.verdict.value == "pass"
    assert result.reason_code == "continuity_correlated"
    assert result.counts["planned_episodes"] == 1
    assert result.counts["recovered_episodes"] == 1
    assert result.counts["pending_episodes"] == 0


def test_host_detach_closes_an_in_progress_outage_without_a_fault(tmp_path) -> None:
    result = _observe(
        tmp_path,
        (
            _event(
                "outage",
                correlation_id="episode-detached",
                reason="daemon_unreachable",
            ),
            _event("detached", correlation_id="episode-detached"),
        ),
    )

    assert result.verdict.value == "pass"
    assert result.counts["detached_sessions"] == 1
    assert result.counts["abandoned_episodes"] == 1
    assert result.counts["pending_episodes"] == 0


def test_outage_and_recovery_share_one_episode(tmp_path) -> None:
    result = _observe(
        tmp_path,
        (
            _event(
                "outage",
                correlation_id="episode-recovered",
                reason="proxy_failed",
            ),
            _event("recovered", correlation_id="episode-recovered"),
        ),
    )

    assert result.verdict.value == "pass"
    assert result.counts["outage_episodes"] == 1
    assert result.counts["recovered_episodes"] == 1
    assert result.counts["pending_episodes"] == 0


def test_unresolved_outage_is_shadow_evidence_not_a_fault(tmp_path) -> None:
    result = _observe(
        tmp_path,
        (
            _event(
                "outage",
                correlation_id="episode-pending",
                reason="proxy_failed",
            ),
        ),
    )

    assert result.verdict.value == "pass"
    assert result.reason_code == "continuity_shadow_pending"
    assert result.counts["pending_episodes"] == 1


def test_raw_close_volume_cannot_cross_an_enforcement_threshold(tmp_path) -> None:
    rows = tuple(
        _event(
            "outage",
            correlation_id="one-outage-episode",
            reason="proxy_failed",
        )
        for _ in range(500)
    )

    result = _observe(tmp_path, rows)

    assert result.verdict.value == "pass"
    assert result.counts["raw_close_events"] == 500
    assert result.counts["outage_episodes"] == 1
    assert result.counts["pending_episodes"] == 1


def test_provider_result_excludes_raw_connection_evidence(tmp_path) -> None:
    private_id = "private-connection-id"
    private_path = r"C:\private\operator\workspace"
    result = _observe(
        tmp_path,
        (
            _event(
                "outage",
                correlation_id=private_id,
                reason=private_path,
            ),
        ),
    )

    persisted_shape = repr(result)
    assert private_id not in persisted_shape
    assert private_path not in persisted_shape


def test_malformed_continuity_evidence_fails_content_free(tmp_path) -> None:
    result = _observe(
        tmp_path,
        (_event("outage", correlation_id="missing-reason"),),
    )

    assert result.verdict.value == "fail"
    assert result.reason_code == "continuity_evidence_invalid"
    assert "missing-reason" not in repr(result)
