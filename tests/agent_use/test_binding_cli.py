"""Tests for the hidden AgentUse V3 conversation-binding bridge."""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import threading

from daecore.agent_use.binding import (
    BIND_REQUEST_SCHEMA_VERSION,
    POLICY_ID,
    ConversationBindResult,
    read_receipts,
)
from daecore.agent_use.orientation import (
    CapturedOrientation,
    OrientationItem,
    OrientationScope,
)
from daecore.cli import context_binding_commands
from daecore.cli.parser import build_parser


class _FakeStdin:
    def __init__(self, data: bytes) -> None:
        self.buffer = io.BytesIO(data)


def _payload(*, session_id: str | None = "private-session-id") -> bytes:
    return json.dumps(
        {
            "schema_version": BIND_REQUEST_SCHEMA_VERSION,
            "policy_id": POLICY_ID,
            "host_adapter_id": "claude-code",
            "host_version": "2.1.216",
            "adapter_contract_version": "1",
            "raw_host_session_id": session_id,
            "event_kind": "session_start",
            "request_cwd": "C:\\projects\\daecore",
            "declared_delivery_capabilities": ["session_seed_context"],
            "created_at": "2026-07-21T12:00:00Z",
        }
    ).encode()


def _captured() -> CapturedOrientation:
    return CapturedOrientation(
        workspace_ref="ws-daecore",
        served_generation=7,
        generation_token="g7-token",
        items=(
            OrientationItem(
                evidence_ref="memory:m1",
                revision="2026-07-21T11:00:00Z",
                lane="generated_memory",
                standing="provisional",
                title="memory:m1",
                body="bounded evidence",
                last_modified="2026-07-21T11:00:00Z",
            ),
        ),
        degradation_codes=(),
    )


def _scope() -> OrientationScope:
    return OrientationScope(
        workspace_ref="ws-daecore",
        served_generation=7,
        generation_token="g7-token",
        degradation_codes=(),
    )


def test_context_bind_is_hidden_but_exactly_invocable(monkeypatch, capsys) -> None:
    parser = build_parser()
    parser.print_help()
    assert "_context-bind" not in capsys.readouterr().out

    monkeypatch.setenv("DAECORE_SHOW_DEV", "1")
    parser = build_parser()
    parser.print_help()
    assert "_context-bind" not in capsys.readouterr().out

    args = parser.parse_args(["_context-bind"])
    assert args.cmd == "_context-bind"
    assert args._skip_autonomous_housekeeping is True


def test_bind_payload_emits_bounded_capsule_without_raw_identity_or_path(
    tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    monkeypatch.setattr(
        "daecore.daemon.update.agent_release_notice",
        lambda: "Daecore 1.2.0 is available; inform the operator.",
    )
    out = io.StringIO()

    rc = context_binding_commands.bind_payload(_payload(), stdout=out)

    result = json.loads(out.getvalue())
    assert rc == 0
    assert result["ok"] is True
    assert result["status"] == "fresh"
    assert result["receipt_id"].startswith("ccr_")
    assert "bounded evidence" in result["capsule"]
    assert result["release_notice"] == (
        "Daecore 1.2.0 is available; inform the operator."
    )
    assert "private-session-id" not in out.getvalue()
    assert "C:\\\\projects\\\\daecore" not in out.getvalue()
    assert len(out.getvalue().encode("utf-8")) <= context_binding_commands.MAX_RESULT_BYTES


class _BrokenStream:
    """A stdout whose handle is dead — a ``pythonw`` parent or a closed pipe."""

    def write(self, _data) -> int:
        raise OSError(22, "Invalid argument")

    def flush(self) -> None:
        raise OSError(22, "Invalid argument")


def test_bind_payload_with_dead_stdout_fails_quietly(tmp_path, monkeypatch) -> None:
    """An unwritable stdout must become a nonzero exit, never a traceback.

    The bridge is spawned by host adapters; a dead stream means the payload
    cannot be delivered, and exiting 0 would let the adapter read a lost
    result as a delivered one. This crash-looped into cli-crash.log before
    the guard existed.
    """
    from daecore.cli import exit_codes

    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )

    # The error path (invalid request) and the success path both emit through
    # the same guard; neither may raise into dispatch.
    assert context_binding_commands.bind_payload(
        b"not json", stdout=_BrokenStream(),
    ) == exit_codes.FAILED
    assert context_binding_commands.bind_payload(
        _payload(), stdout=_BrokenStream(),
    ) == exit_codes.FAILED


def test_missing_session_identity_degrades_without_durable_receipt(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    out = io.StringIO()

    rc = context_binding_commands.bind_payload(_payload(session_id=None), stdout=out)

    result = json.loads(out.getvalue())
    assert rc == 0
    assert result["ok"] is True
    assert result["status"] == "degraded"
    assert result["receipt_id"] is None
    assert "session-identity-unavailable" in result["degradation_codes"]
    assert not (tmp_path / "conversation-receipts.jsonl").exists()


def test_resume_rehydrates_bound_refs_without_broad_history(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    broad_calls = 0

    def capture(_cwd):
        nonlocal broad_calls
        broad_calls += 1
        if broad_calls > 1:
            raise AssertionError("resume must not rerun broad history")
        return _captured()

    monkeypatch.setattr(context_binding_commands, "capture_structured_orientation", capture)
    monkeypatch.setattr(
        context_binding_commands,
        "resolve_orientation_scope",
        lambda _cwd: _scope(),
    )
    rehydrated = []

    def rehydrate(_cwd, refs, *, scope, degradation_codes):
        rehydrated.append((refs, scope))
        assert degradation_codes == ()
        return _captured()

    monkeypatch.setattr(
        context_binding_commands,
        "rehydrate_structured_orientation",
        rehydrate,
    )
    notice_calls = 0

    def release_notice():
        nonlocal notice_calls
        notice_calls += 1
        return "Daecore 1.2.0 is available."

    monkeypatch.setattr(
        "daecore.daemon.update.agent_release_notice",
        release_notice,
    )
    first = io.StringIO()
    resumed = io.StringIO()

    assert context_binding_commands.bind_payload(_payload(), stdout=first) == 0
    assert context_binding_commands.bind_payload(_payload(), stdout=resumed) == 0

    result = json.loads(resumed.getvalue())
    assert broad_calls == 1
    assert len(rehydrated) == 1
    assert result["status"] == "reused"
    assert result["receipt_id"] == json.loads(first.getvalue())["receipt_id"]
    assert notice_calls == 1
    assert "release_notice" in json.loads(first.getvalue())
    assert "release_notice" not in result


def test_overlapping_capture_uses_start_time_to_reject_late_stale_result(
    tmp_path, monkeypatch,
) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    old_started = threading.Event()
    release_old = threading.Event()

    def capture(_cwd):
        if threading.current_thread().name == "old-capture":
            old_started.set()
            assert release_old.wait(timeout=5)
            return dataclasses.replace(
                _captured(), served_generation=7, generation_token="g7-token"
            )
        return dataclasses.replace(
            _captured(),
            served_generation=8,
            generation_token="g8-token",
            items=(
                dataclasses.replace(
                    _captured().items[0],
                    revision="2026-07-21T11:00:01Z",
                    body="newer bounded evidence",
                    last_modified="2026-07-21T11:00:01Z",
                ),
            ),
        )

    times = {
        "old-capture": iter(
            ("2026-07-21T12:00:00Z", "2026-07-21T12:00:03Z")
        ),
        "new-capture": iter(
            ("2026-07-21T12:00:01Z", "2026-07-21T12:00:02Z")
        ),
    }
    monkeypatch.setattr(context_binding_commands, "capture_structured_orientation", capture)
    monkeypatch.setattr(
        context_binding_commands,
        "_now_utc",
        lambda: next(times[threading.current_thread().name]),
    )
    outputs: dict[str, io.StringIO] = {}

    def run(name: str) -> None:
        output = io.StringIO()
        outputs[name] = output
        assert context_binding_commands.bind_payload(_payload(), stdout=output) == 0

    old = threading.Thread(target=run, args=("old",), name="old-capture")
    new = threading.Thread(target=run, args=("new",), name="new-capture")
    old.start()
    assert old_started.wait(timeout=5)
    new.start()
    new.join(timeout=5)
    assert not new.is_alive()
    release_old.set()
    old.join(timeout=5)
    assert not old.is_alive()

    stale = json.loads(outputs["old"].getvalue())
    current = json.loads(outputs["new"].getvalue())
    assert current["served_generation"] == 8
    assert stale["status"] == "degraded"
    assert stale["capsule"] is None
    assert "stale-snapshot-ignored" in stale["degradation_codes"]
    assert read_receipts(tmp_path / "conversation-receipts.jsonl")[0].served_generation == 8


def test_key_failure_degrades_without_plaintext_fallback(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(
        context_binding_commands,
        "_resolve_receipt_key",
        lambda: (_ for _ in ()).throw(RuntimeError("key unavailable for private-session-id")),
    )
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    out = io.StringIO()

    rc = context_binding_commands.bind_payload(_payload(), stdout=out)

    result = json.loads(out.getvalue())
    assert rc == 0
    assert result["status"] == "degraded"
    assert result["receipt_id"] is None
    assert "receipt-key-unavailable" in result["degradation_codes"]
    assert "private-session-id" not in out.getvalue()
    assert not (tmp_path / "conversation-receipts.jsonl").exists()


def test_stale_snapshot_is_not_handed_to_host(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    first_out = io.StringIO()
    assert context_binding_commands.bind_payload(_payload(), stdout=first_out) == 0
    receipt = read_receipts(tmp_path / "conversation-receipts.jsonl")[0]
    monkeypatch.setattr(
        context_binding_commands,
        "bind_conversation",
        lambda *_args, **_kwargs: ConversationBindResult(
            status="degraded",
            receipt=receipt,
            retained_receipts=1,
            snapshot_accepted=False,
        ),
    )
    out = io.StringIO()

    rc = context_binding_commands.bind_payload(_payload(), stdout=out)

    result = json.loads(out.getvalue())
    assert rc == 0
    assert result["status"] == "degraded"
    assert result["capsule"] is None
    assert "stale-snapshot-ignored" in result["degradation_codes"]
    assert "bounded evidence" not in out.getvalue()


def test_adapter_handoff_ack_updates_receipt_separately(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    bind_out = io.StringIO()
    assert context_binding_commands.bind_payload(_payload(), stdout=bind_out) == 0
    bind_result = json.loads(bind_out.getvalue())
    assert read_receipts(tmp_path / "conversation-receipts.jsonl")[0].handed_off_count == 0
    ack = {
        "schema_version": context_binding_commands.HANDOFF_ACK_SCHEMA_VERSION,
        "receipt_id": bind_result["receipt_id"],
        "orientation_digest": bind_result["orientation_digest"],
        "host_adapter_id": "claude-code",
        "handoff_status": "handed_off",
        "handoff_token": bind_result["handoff_token"],
        "observed_at": "2026-07-21T12:00:03Z",
    }
    ack_out = io.StringIO()

    rc = context_binding_commands.bind_payload(
        json.dumps(ack).encode(), stdout=ack_out
    )

    assert rc == 0
    assert json.loads(ack_out.getvalue()) == {
        "schema_version": context_binding_commands.HANDOFF_RESULT_SCHEMA_VERSION,
        "ok": True,
        "handoff_status": "handed_off",
    }
    receipt = read_receipts(tmp_path / "conversation-receipts.jsonl")[0]
    assert receipt.handoff_attempt_count == 1
    assert receipt.handed_off_count == 1


def test_malformed_or_oversize_input_returns_content_free_failure() -> None:
    for payload in (
        b'{"raw_host_session_id":"private-session-id"}',
        b"x" * (context_binding_commands.MAX_STDIN_BYTES + 1),
    ):
        out = io.StringIO()
        rc = context_binding_commands.bind_payload(payload, stdout=out)
        result = json.loads(out.getvalue())
        assert rc != 0
        assert result == {
            "schema_version": context_binding_commands.RESULT_SCHEMA_VERSION,
            "ok": False,
            "code": "invalid-request",
        }
        assert "private-session-id" not in out.getvalue()


def test_wired_command_reads_only_stdin(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(context_binding_commands, "home", lambda: tmp_path)
    monkeypatch.setattr(context_binding_commands, "_resolve_receipt_key", lambda: b"k" * 32)
    monkeypatch.setattr(
        context_binding_commands,
        "capture_structured_orientation",
        lambda _cwd: _captured(),
    )
    monkeypatch.setattr(context_binding_commands.sys, "stdin", _FakeStdin(_payload()))
    out = io.StringIO()
    monkeypatch.setattr(context_binding_commands.sys, "stdout", out)

    rc = context_binding_commands.cmd_context_bind(argparse.Namespace())

    assert rc == 0
    assert json.loads(out.getvalue())["ok"] is True
    assert "private-session-id" not in out.getvalue()
