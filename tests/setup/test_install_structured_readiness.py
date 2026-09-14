"""Installer readiness consumes the pinned SDK's typed health result."""

from __future__ import annotations

import logging

import pytest
from mcp import types

from daecore.health_readiness import HEALTH_READINESS_META_KEY, HealthReadiness


def health(memory="ready", index="ready", chunks=7, *, text="unrelated wording"):
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        _meta={HEALTH_READINESS_META_KEY: HealthReadiness(memory, index, chunks).as_metadata()},
    )


@pytest.mark.parametrize(
    "memory,index,chunks,status,code",
    [
        ("ready", "ready", 7, "ready", 0),
        ("ready", "ready", 0, "memory-ready", 0),
        ("ready", "building", 0, "memory-ready", 0),
        ("ready", "missing", 0, "memory-ready", 0),
        ("locked", "unavailable", 0, "failed", 1),
        ("unavailable", "missing", 0, "failed", 1),
    ],
)
def test_typed_posture_controls_the_install_result(
    apply_install_plan,
    install_commands,
    memory,
    index,
    chunks,
    status,
    code,
):
    install_commands["health"] = health(memory, index, chunks)
    _, result = apply_install_plan()
    assert (result.readiness.status, result.exit_code) == (status, code)
    calls = [call[0] for call in install_commands["calls"]]
    assert ("doctor" in calls) == (code == 0)
    if memory == "locked":
        assert "OS keychain" in result.readiness.detail
    elif memory == "unavailable":
        assert "daecore doctor" in result.readiness.detail


@pytest.mark.parametrize(
    "meta",
    [
        None,
        {},
        {"daecore/other": {}},
        {HEALTH_READINESS_META_KEY: "not an object"},
        {
            HEALTH_READINESS_META_KEY: {
                "schema": 999,
                "memory": "ready",
                "index": "ready",
                "chunk_count": 7,
            }
        },
        {
            HEALTH_READINESS_META_KEY: {
                "schema": 1,
                "memory": "locked",
                "index": "ready",
                "chunk_count": 7,
            }
        },
    ],
)
def test_missing_or_invalid_metadata_cannot_fall_back_to_success_prose(
    apply_install_plan, install_commands, meta
):
    install_commands["health"] = types.CallToolResult(
        content=[
            types.TextContent(
                type="text", text="memory_path: ready; index_status: ready; chunk_count: 7"
            )
        ],
        _meta=meta,
    )
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert result.readiness.status == "failed"
    assert not result.readiness.verified
    assert "doctor" not in [call[0] for call in install_commands["calls"]]


@pytest.mark.parametrize(
    "failure",
    [
        "missing-health",
        "missing-tool",
        "extra-tool",
        "tool-error",
        "transport",
        "incomplete-result",
    ],
)
def test_incomplete_mcp_proof_blocks_doctor(apply_install_plan, install_commands, failure):
    tools = install_commands["tools"]
    if failure == "missing-health":
        install_commands["tools"] = tuple(name for name in tools if name != "health")
    elif failure == "missing-tool":
        install_commands["tools"] = tuple(name for name in tools if name != "recall")
    elif failure == "extra-tool":
        install_commands["tools"] = (*tools, "unexpected-tool")
    elif failure == "tool-error":
        install_commands["health"] = health().model_copy(update={"is_error": True})
    elif failure == "transport":
        install_commands["health"] = OSError("connection closed during health")
    else:
        install_commands["health"] = types.Result()
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert result.readiness.status == "failed"
    assert "doctor" not in [call[0] for call in install_commands["calls"]]
    if failure == "missing-health":
        assert "health" not in [call[0] for call in install_commands["calls"]]


def test_health_prose_changes_neither_typed_verdict_nor_logger_configuration(
    apply_install_plan, install_commands, monkeypatch, caplog
):
    loggers = [logging.getLogger("httpx"), logging.getLogger("mcp.client.streamable_http")]
    for logger in loggers:
        monkeypatch.setattr(logger, "level", logging.INFO)
    install_commands["health"] = health(
        text="Unavailable: misleading text is not readiness evidence."
    )
    _, result = apply_install_plan()
    assert result.readiness.status == "ready"
    assert all(logger.level == logging.INFO for logger in loggers)
    assert "test SDK handshake noise" not in caplog.text


def test_pending_fingerprints_refuse_immediately_without_running_migration(
    apply_install_plan, install_commands, monkeypatch
):
    from daecore.reconcile import ReconcileRule

    install_commands["reconciliations"] = (
        ReconcileRule(
            name="fixture change",
            meta_key="test-fingerprint",
            package_fp=lambda: "new",
            command=["refresh"],
            order=1,
            subject="index",
        ),
    )
    _, result = apply_install_plan()
    assert result.exit_code == 1
    assert "daecore refresh" in result.readiness.detail
    assert "doctor" not in [call[0] for call in install_commands["calls"]]


def test_retry_for_a_plan_file_remains_valid_without_a_conflicting_host_flag(
    apply_install_plan,
    install_project,
    install_commands,
):
    import shlex

    from daecore.setup import install

    plan_file = install_project / "setup.yaml"
    plan_file.write_text("version: 1\nhosts:\n  codex:\n    enabled: true\n")
    _, result = apply_install_plan(host=(), plan_file=plan_file, skip=frozenset({"doctor"}))
    retry = result.readiness.retry_command
    assert "--plan" in retry and "--host" not in retry
    parsed = install.build_parser().parse_args(shlex.split(retry.replace("\\", "/"))[2:])
    assert parsed.plan.as_posix() == plan_file.as_posix()
