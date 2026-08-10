"""Behavioral tests for rendered agent-use hooks.

The hooks are operational machinery that runs every session (context receipt
binding and the subagent reminder). The rest of the suite only
asserts on their *rendered source text* — which proves a gate is present, not
that it works, and would pass unchanged if a condition were inverted or output
misrouted. These run the rendered hooks under node with crafted inputs and
assert real behavior.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import which

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.agent_use.policy import POLICY_VERSION  # noqa: E402
from daecore.setup.render import build_render_params, render  # noqa: E402

HOOKS = SRC / "daecore" / "setup" / "templates" / "claude-code" / "hooks"
SHARED_CONTEXT_HOOK = SRC / "daecore" / "setup" / "templates" / "shared" / "host-context-bind.js"
PRE_SUBAGENT = HOOKS / "pre" / "pre-daecore-subagent-reminder.js"
WRITE_OUTBOX = HOOKS / "lib" / "daecore-write-outbox.js"

_NODE = which("node")
pytestmark = pytest.mark.skipif(_NODE is None, reason="node not on PATH")


def _render_text(template: Path) -> str:
    return render(template.read_text(encoding="utf-8"),
                  build_render_params(daecore_version="0.0.0-test"))


def _render_to(template: Path, dest: Path) -> Path:
    dest.write_text(_render_text(template), encoding="utf-8")
    return dest


def _clean_env(tmp_path: Path) -> dict:
    env = os.environ.copy()
    home = tmp_path / "clean-home"
    proj = tmp_path / "clean-proj"
    home.mkdir(exist_ok=True)
    proj.mkdir(exist_ok=True)
    env["DAECORE_HOME"] = str(home)
    env["CLAUDE_PROJECT_DIR"] = str(proj)
    for k in ("DAECORE_DISABLE", "DAECORE_SUBAGENT_REMINDER", "DAECORE_BANNER",
              "DAECORE_FIRST_BANNER", "DAECORE_CONTEXT_NUDGE", "DAECORE_WRITE_NUDGE"):
        env.pop(k, None)
    return env


def _run_node(hook: Path, stdin: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_NODE, str(hook)],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_write_outbox_keeps_only_current_remember_input() -> None:
    script = (
        f"const outbox = require({json.dumps(str(WRITE_OUTBOX))});"
        "process.stdout.write(JSON.stringify(outbox.stableInput({"
        "content: 'kept', types: ['constraint'], tier: 'long', "
        "scope: 'workspace', tags: ['retired'], confidence: 0.99"
        "})));"
    )

    result = subprocess.run(
        [_NODE, '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {'content': 'kept'}


def test_write_outbox_sanitizes_historical_rows_when_flushing(tmp_path) -> None:
    outbox_path = tmp_path / 'historical-outbox.jsonl'
    outbox_path.write_text(
        json.dumps({
            'hash': 'legacy',
            'status': 'pending',
            'input': {
                'content': 'kept',
                'types': ['constraint'],
                'tier': 'long',
                'scope': 'workspace',
                'tags': ['retired'],
                'confidence': 0.99,
            },
        }) + '\n',
        encoding='utf-8',
    )
    script = (
        f"const outbox = require({json.dumps(str(WRITE_OUTBOX))});"
        "(async () => {"
        "let sent = null;"
        "const result = await outbox.flushPending({"
        f"outboxPath: {json.dumps(str(outbox_path))},"
        "callTool: async (request) => { sent = request.args; return {content: []}; }"
        "});"
        "process.stdout.write(JSON.stringify({sent, result}));"
        "})().catch((error) => { console.error(error); process.exit(1); });"
    )

    result = subprocess.run(
        [_NODE, '-e', script],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        'sent': {'content': 'kept'},
        'result': {'flushed': 1, 'remaining': 0},
    }


# --- pre-daecore-subagent-reminder.js: the stdin subagent-type gate ---------

def test_subagent_reminder_gates_explore_and_plan_but_fires_for_general(tmp_path):
    hook = _render_to(PRE_SUBAGENT, tmp_path / "pre.js")
    env = _clean_env(tmp_path)
    for skipped in ("Explore", "Plan"):
        r = _run_node(hook, json.dumps({"tool_input": {"subagent_type": skipped}}), env)
        assert r.returncode == 0
        assert r.stdout == "" and r.stderr == "", f"{skipped} must be silent, got {r.stderr!r}"
    r = _run_node(hook, json.dumps({"tool_input": {"subagent_type": "general-purpose"}}), env)
    assert r.returncode == 0
    assert r.stdout == "", "reminder must not pollute stdout"
    assert r.stderr.strip() != "", "a general subagent must receive the AUP-7 reminder on stderr"


# --- host-context-bind.js: content-free identity bridge ---------------------

def _render_context_hook(dest: Path, host_adapter_id: str) -> Path:
    params = dataclasses.replace(
        build_render_params(daecore_version="0.0.0-test"),
        host_adapter_id=host_adapter_id,
        host_hook_sentinel=f"{host_adapter_id}.context-bind@1",
    )
    dest.write_text(
        render(SHARED_CONTEXT_HOOK.read_text(encoding="utf-8"), params),
        encoding="utf-8",
    )
    return dest


def _run_context_hook_with_spawn_result(
    hook: Path,
    tmp_path: Path,
    env: dict,
    result: dict,
    event: dict,
) -> subprocess.CompletedProcess:
    wrapper = tmp_path / "run-context-hook.js"
    wrapper.write_text(
        "const childProcess = require('child_process');\n"
        "let calls = 0;\n"
        "childProcess.spawnSync = (command, args, options) => {\n"
        "  process.stderr.write(JSON.stringify({command, args, timeout: options.timeout, request: JSON.parse(options.input)}) + '\\n');\n"
        "  calls += 1;\n"
        f"  if (calls === 1) return {json.dumps(result)};\n"
        "  return {status: 0, stdout: JSON.stringify({schema_version: 'conversation-bind.handoff-result.v1', ok: true}), error: null};\n"
        "};\n"
        f"require({json.dumps(str(hook))});\n",
        encoding="utf-8",
    )
    return _run_node(wrapper, json.dumps(event), env)


@pytest.mark.parametrize(
    ("host_adapter_id", "source", "expected_kind"),
    [
        ("claude-code", "startup", "session_start"),
        ("claude-code", "resume", "resume"),
        ("claude-code", "compact", "compaction_reentry"),
        ("claude-code", "clear", "session_start"),
        ("codex-cli", "startup", "session_start"),
        ("codex-cli", "resume", "resume"),
        ("codex-cli", "compact", "compaction_reentry"),
        ("codex-cli", "clear", "session_start"),
    ],
)
def test_context_hook_binds_host_session_and_delivers_capsule(
    tmp_path, host_adapter_id, source, expected_kind
):
    hook = _render_context_hook(tmp_path / f"{host_adapter_id}-{source}.js", host_adapter_id)
    env = _clean_env(tmp_path)
    bind_result = {
        "schema_version": "conversation-bind.result.v1",
        "ok": True,
        "receipt_id": "ccr_public",
        "orientation_digest": "a" * 64,
        "handoff_token": "b" * 64,
        "capsule": "[DAECORE ORIENTATION]\nreceipt_id=rct_public\n",
    }
    raw_session_id = f"private-{host_adapter_id}-{source}"
    r = _run_context_hook_with_spawn_result(
        hook,
        tmp_path,
        env,
        {"status": 0, "stdout": json.dumps(bind_result), "error": None},
        {
            "session_id": raw_session_id,
            "cwd": str(tmp_path),
            "source": source,
        },
    )

    assert r.returncode == 0
    output = json.loads(r.stdout)
    assert output["hookSpecificOutput"] == {
        "hookEventName": "SessionStart",
        "additionalContext": bind_result["capsule"],
    }
    traces = [json.loads(line) for line in r.stderr.splitlines()]
    assert len(traces) == 2
    trace, ack = traces
    assert trace["args"] == ["_context-bind"]
    assert trace["timeout"] == 3500
    assert raw_session_id not in trace["command"]
    assert raw_session_id not in json.dumps(trace["args"])
    assert raw_session_id not in r.stdout
    assert trace["request"]["raw_host_session_id"] == raw_session_id
    assert trace["request"]["host_adapter_id"] == host_adapter_id
    assert trace["request"]["event_kind"] == expected_kind
    assert trace["request"]["policy_id"] == POLICY_VERSION
    assert trace["request"]["host_version"] == "unreported"
    assert trace["request"]["declared_delivery_capabilities"] == [
        "session_identity",
        "session_seed_context",
        "handoff_ack",
    ]
    assert ack["args"] == ["_context-bind"]
    assert ack["timeout"] == 750
    assert ack["request"] == {
        "schema_version": "conversation-bind.handoff.v1",
        "receipt_id": bind_result["receipt_id"],
        "orientation_digest": bind_result["orientation_digest"],
        "host_adapter_id": host_adapter_id,
        "handoff_status": "handed_off",
        "handoff_token": bind_result["handoff_token"],
        "observed_at": ack["request"]["observed_at"],
    }


@pytest.mark.parametrize(
    ("release_notice", "notice_delivered"),
    [
        ("Daecore 1.2.0 is available; run `daecore update`.", True),
        ("x" * 1025, False),
    ],
)
def test_context_hook_notice_is_optional_and_cannot_suppress_orientation(
    tmp_path, release_notice, notice_delivered,
):
    hook = _render_context_hook(tmp_path / "context-notice.js", "claude-code")
    env = _clean_env(tmp_path)
    capsule = "[DAECORE ORIENTATION]\nreceipt_id=ccr_public\n"
    bind_result = {
        "schema_version": "conversation-bind.result.v1",
        "ok": True,
        "receipt_id": "ccr_public",
        "orientation_digest": "a" * 64,
        "handoff_token": "b" * 64,
        "capsule": capsule,
        "release_notice": release_notice,
    }

    result = _run_context_hook_with_spawn_result(
        hook,
        tmp_path,
        env,
        {"status": 0, "stdout": json.dumps(bind_result), "error": None},
        {"session_id": "private-session", "cwd": str(tmp_path), "source": "startup"},
    )

    assert result.returncode == 0
    context = json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"]
    assert context.startswith(capsule)
    assert (release_notice in context) is notice_delivered


def test_cursor_context_hook_uses_cursor_identity_and_output_contract(tmp_path):
    hook = _render_context_hook(tmp_path / "cursor-context.js", "cursor-agent")
    env = _clean_env(tmp_path)
    bind_result = {
        "schema_version": "conversation-bind.result.v1",
        "ok": True,
        "receipt_id": "ccr_cursor",
        "orientation_digest": "a" * 64,
        "handoff_token": "b" * 64,
        "capsule": "[DAECORE ORIENTATION]\nreceipt_id=ccr_cursor\n",
    }

    r = _run_context_hook_with_spawn_result(
        hook,
        tmp_path,
        env,
        {"status": 0, "stdout": json.dumps(bind_result), "error": None},
        {
            "conversation_id": "private-cursor-conversation",
            "cursor_version": "2026.07.17-3e2a980",
            "workspace_roots": [str(tmp_path)],
            "hook_event_name": "sessionStart",
        },
    )

    assert r.returncode == 0
    assert json.loads(r.stdout) == {"additional_context": bind_result["capsule"]}
    bind, ack = [json.loads(line) for line in r.stderr.splitlines()]
    assert bind["request"]["raw_host_session_id"] == "private-cursor-conversation"
    assert bind["request"]["host_version"] == "2026.07.17-3e2a980"
    assert bind["request"]["request_cwd"] == str(tmp_path)
    assert bind["request"]["declared_delivery_capabilities"] == [
        "session_identity",
        "session_seed_context",
        "handoff_ack",
        "fallback_available",
    ]
    assert ack["request"]["handoff_status"] == "handed_off"


@pytest.mark.parametrize(
    "spawn_result",
    [
        {"status": 0, "stdout": "not-json", "error": None},
        {"status": 1, "stdout": "", "error": None},
        {"status": None, "stdout": "", "error": {"code": "ETIMEDOUT"}},
    ],
)
def test_context_hook_bind_failure_is_fail_open(tmp_path, spawn_result):
    hook = _render_context_hook(tmp_path / "context-hook.js", "claude-code")
    env = _clean_env(tmp_path)
    r = _run_context_hook_with_spawn_result(
        hook,
        tmp_path,
        env,
        spawn_result,
        {"session_id": "private-session", "cwd": str(tmp_path), "source": "startup"},
    )

    assert r.returncode == 0
    assert r.stdout == ""
    assert "private-session" in r.stderr  # test wrapper sees the bounded stdin request


def test_context_hook_disable_sentinel_is_silent_before_binding(tmp_path):
    hook = _render_context_hook(tmp_path / "context-hook.js", "codex-cli")
    env = _clean_env(tmp_path)
    env["DAECORE_DISABLE"] = "1"
    r = _run_context_hook_with_spawn_result(
        hook,
        tmp_path,
        env,
        {"status": 0, "stdout": "{}", "error": None},
        {"session_id": "private-session", "cwd": str(tmp_path), "source": "startup"},
    )

    assert r.returncode == 0
    assert r.stdout == "" and r.stderr == ""


if __name__ == "__main__":
    import unittest
    unittest.main()
