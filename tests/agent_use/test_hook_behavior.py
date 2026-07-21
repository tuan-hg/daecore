"""Behavioral tests for the rendered Claude-Code agent-use hooks.

The hooks are operational machinery that runs every session (adoption recording,
the SessionStart banner, the subagent reminder). The rest of the suite only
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
PRE_SUBAGENT = HOOKS / "pre" / "pre-daecore-subagent-reminder.js"
SESSION_BANNER = HOOKS / "session" / "session-daecore-first-banner.js"
STOP_HOOK = HOOKS / "stop" / "stop-daecore-write-nudge.js"
LIB_DIR = HOOKS / "lib"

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


# --- session-daecore-first-banner.js: the JS adoption-summary reader --------

def test_session_banner_emits_adoption_stats_line_from_ledger(tmp_path):
    home = tmp_path / "ledger-home"
    home.mkdir()

    def _row(digest: str, first_ctx: bool, with_ctx: int, without_ctx: int) -> dict:
        return {
            "schema_version": 2,
            "policy_version": POLICY_VERSION,
            "session_id_hash": digest,
            "host_adapter": "claude-code",
            "first_daecore_context_call_before_first_material_action": first_ctx,
            "lifecycle_action_with_prior_daecore_context_call_count": with_ctx,
            "lifecycle_action_without_prior_daecore_context_call_count": without_ctx,
        }

    rows = [_row("a" * 64, True, 1, 0), _row("b" * 64, False, 0, 2)]
    (home / "adoption-ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    hook = _render_to(SESSION_BANNER, tmp_path / "banner.js")
    env = _clean_env(tmp_path)
    env["DAECORE_HOME"] = str(home)
    r = _run_node(hook, "{}", env)

    assert r.returncode == 0
    assert "[DAECORE ADOPTION] retained 2 sessions" in r.stderr
    assert "1 established Daecore context before material action" in r.stderr
    assert "1/3 observed lifecycle actions had prior context" in r.stderr


def test_session_banner_skips_schema_mismatched_rows(tmp_path):
    home = tmp_path / "ledger-home"
    home.mkdir()
    good = {
        "schema_version": 2, "policy_version": POLICY_VERSION,
        "session_id_hash": "a" * 64, "host_adapter": "claude-code",
        "first_daecore_context_call_before_first_material_action": True,
        "lifecycle_action_with_prior_daecore_context_call_count": 0,
        "lifecycle_action_without_prior_daecore_context_call_count": 0,
    }
    stale = dict(good, schema_version=1, session_id_hash="b" * 64)
    (home / "adoption-ledger.jsonl").write_text(
        json.dumps(good) + "\n" + json.dumps(stale) + "\n", encoding="utf-8"
    )
    hook = _render_to(SESSION_BANNER, tmp_path / "banner.js")
    env = _clean_env(tmp_path)
    env["DAECORE_HOME"] = str(home)
    r = _run_node(hook, "{}", env)
    assert r.returncode == 0
    assert "retained 1 sessions" in r.stderr  # the schema_version=1 row is dropped


# --- stop-daecore-write-nudge.js: runs the ordering/evidence path -----------

def _setup_stop_tree(tmp_path: Path) -> Path:
    """Render the stop hook + its ../lib require tree into a runnable layout.

    The baked-in ``daecore_command`` is overridden to a bogus name so every
    recorder candidate ENOENTs deterministically (with PATH also emptied) —
    otherwise the rendered absolute path resolves to the real daecore and the
    test would spawn it and write a live ledger.
    """
    hooks = tmp_path / "hooks"
    (hooks / "stop").mkdir(parents=True)
    (hooks / "lib").mkdir(parents=True)
    params = dataclasses.replace(
        build_render_params(daecore_version="0.0.0-test"),
        daecore_command="definitely-not-a-daecore-cli",
    )
    stop = hooks / "stop" / "stop-daecore-write-nudge.js"
    stop.write_text(render(STOP_HOOK.read_text(encoding="utf-8"), params), encoding="utf-8")
    for lib in LIB_DIR.glob("*.js"):
        _render_to(lib, hooks / "lib" / lib.name)
    return stop


def test_stop_hook_runs_evidence_path_and_reports_recorder_unavailable(tmp_path):
    # Drives scanTranscript/orderedEvidence/buildEvent via a crafted session
    # file, then forces every recorder candidate to ENOENT (bogus DAECORE_CLI +
    # emptied PATH). The hook must assemble the event and exit 0 with the
    # content-free unavailable notice — never crash on a JS syntax/runtime error.
    stop = _setup_stop_tree(tmp_path)
    project = tmp_path / "project"
    data = project / ".claude" / "hooks" / "data"
    data.mkdir(parents=True)
    session = {
        "tool_calls": {"Edit": 4, "mcp__daecore__brief": 1, "Bash": 9},
        "total_tool_calls": 14,
        "ordered_tool_calls": ["Edit"] * 4 + ["mcp__daecore__brief"] + ["Bash"] * 9,
        "started_at": "2026-07-20T18:00:00Z",
        "transcript_path": None,
    }
    (data / "session-sess1.json").write_text(json.dumps(session), encoding="utf-8")

    env = _clean_env(tmp_path)
    env["CLAUDE_PROJECT_DIR"] = str(project)
    env["DAECORE_CLI"] = "definitely-not-a-daecore-cli"
    empty_path = tmp_path / "empty-path"
    empty_path.mkdir()
    env["PATH"] = str(empty_path)  # kill the bare-'daecore' fallback candidate

    r = _run_node(stop, json.dumps({"session_id": "sess1"}), env)

    assert r.returncode == 0, f"stop hook crashed instead of exiting clean: {r.stderr!r}"
    assert "recorder-unavailable" in r.stderr


def test_stop_hook_disable_sentinel_is_silent(tmp_path):
    stop = _setup_stop_tree(tmp_path)
    env = _clean_env(tmp_path)
    env["DAECORE_DISABLE"] = "1"
    r = _run_node(stop, json.dumps({"session_id": "sess1"}), env)
    assert r.returncode == 0
    assert r.stdout == "" and r.stderr == ""


if __name__ == "__main__":
    import unittest
    unittest.main()
