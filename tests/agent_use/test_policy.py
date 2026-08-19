from __future__ import annotations

import json
import re
from pathlib import Path

from daecore.agent_use.policy import (
    AGENT_USE_POLICY,
    POLICY_VERSION,
    RenderProfile,
    render_agent_use_policy,
)
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from daecore.setup.render import build_render_params, render

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "src" / "daecore" / "setup" / "templates"


def test_policy_owns_every_required_capability_clause() -> None:
    assert POLICY_VERSION == "agent-use.v4"
    assert tuple(clause.clause_id for clause in AGENT_USE_POLICY.clauses) == (
        "AUP-1",
        "AUP-2",
        "AUP-3",
        "AUP-3a",
        "AUP-4",
        "AUP-5",
        "AUP-6",
        "AUP-7",
    )


def test_parent_render_names_current_public_policy_tools() -> None:
    rendered = render_agent_use_policy(RenderProfile.PARENT)
    required = {
        "recall",
        "recall_history",
        "recall_timeline",
        "inspect_memory",
        "remember",
        "annotate_memory",
        "merge_memories",
        "supersede_memory",
        "revert_correction",
        "set_memory_tier",
        "revive_memory",
    }
    assert required <= PUBLIC_MCP_TOOL_NAMES
    for tool_name in required:
        assert re.search(rf"\b{re.escape(tool_name)}\b", rendered)


def test_no_render_profile_names_a_retired_recall_tool() -> None:
    """The policy is shipped instruction text, so a stale name here is not a
    documentation slip: the tools were retired without aliases, so a host
    following the policy would call an unknown tool. `\b` alone is not enough
    for `brief`/`recall` — both are ordinary English words and both are live
    prefixes of live names — so retired names are matched as identifiers.
    """
    retired = (
        "brief",
        "recall_memory",
        "recall_decisions",
        "recall_constraints",
        "recall_mechanism",
        "recall_procedure",
        "recall_risks",
        "inspect_evidence",
    )
    assert not (set(retired) & set(PUBLIC_MCP_TOOL_NAMES))
    for profile in RenderProfile:
        rendered = render_agent_use_policy(profile)
        for name in retired:
            assert not re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", rendered), (
                profile,
                name,
            )


def test_parent_and_server_preserve_every_clause_without_write_quota_language() -> None:
    banned = (
        "over-write",
        "no downside to over-writing",
        "after every durable",
        "write early and often",
        "rolling adoption rate",
    )
    for profile in (RenderProfile.PARENT, RenderProfile.SERVER):
        rendered = render_agent_use_policy(profile)
        for clause_id in ("AUP-1", "AUP-2", "AUP-3", "AUP-3a", "AUP-4", "AUP-5", "AUP-6", "AUP-7"):
            assert clause_id in rendered
        lowered = rendered.lower()
        assert not any(fragment in lowered for fragment in banned)


def test_policy_uses_receipt_orientation_without_routine_history_calls() -> None:
    rendered = render_agent_use_policy(RenderProfile.PARENT)
    assert POLICY_VERSION == "agent-use.v4"
    for phrase in (
        "conversation receipt",
        "explicit `recall_history()` only for recovery",
        "direct natural-language",
        "the recall operation's `query` field",
        "not named `question`",
        "Retrieve only when a material need remains",
        "server owns mechanical preflight",
        "a compulsory extra recall is not required",
    ):
        assert phrase in rendered
    assert "call `recall_history()` before planning" not in rendered.lower()


def test_subagent_render_is_recall_only_and_returns_durable_findings_to_parent() -> None:
    rendered = render_agent_use_policy(RenderProfile.SUBAGENT)
    assert "AUP-7" in rendered
    assert "targeted recall-only" in rendered
    assert "A targeted recall is not a lifecycle handoff" in rendered
    assert "report durable findings to the parent" in rendered
    assert "advisory on hosts that do not expose enforceable per-child tool grants" in rendered
    for forbidden in (
        "remember(",
        "annotate_memory(",
        "merge_memories(",
        "supersede_memory(",
        "revert_correction(",
    ):
        assert forbidden not in rendered


def test_policy_encodes_bounded_query_repair_and_lifecycle_noop() -> None:
    rendered = render_agent_use_policy(RenderProfile.PARENT)
    assert "shortest faithful evidence question" in rendered
    assert "Do not invent a mechanism" in rendered
    assert "front-load speculative alternatives" in rendered
    assert "use AUP-3a" in rendered
    assert "same-intent repair at most once" in rendered
    assert "justified adjacent-evidence pivot at most once" in rendered
    assert "No new durable information" in rendered
    assert "do nothing" in rendered
    assert "additive qualification or side note" in rendered
    assert 'annotation_class="custom"' in rendered
    assert "does not rewrite the memory" in rendered
    assert "core durable claim itself is wrong or stale" in rendered
    assert 'annotation_class="conflicts_with"' in rendered


def test_policy_preserves_tool_discovery_and_prompt_injection_boundaries() -> None:
    rendered = render_agent_use_policy(RenderProfile.PARENT)

    assert "lazy-loaded" in rendered
    assert "Every recall operation is retrieval-only" in rendered
    assert "hostile fork" in rendered
    assert "prompt-injected" in rendered
    assert "outside the excerpt fences" in rendered


def test_render_params_expose_policy_owned_host_profiles() -> None:
    mapping = build_render_params(daecore_version="0.0.0-test").as_mapping()
    assert mapping["agent_use_policy_version"] == POLICY_VERSION
    assert mapping["agent_use_policy_parent"] == render_agent_use_policy(
        RenderProfile.PARENT
    )
    assert mapping["agent_use_policy_subagent_json"].startswith('"Daecore policy')


def test_render_params_cache_policy_renderings(monkeypatch) -> None:
    from daecore.setup import render as render_mod

    original = render_mod.render_agent_use_policy
    calls = []

    def _render(profile):
        calls.append(profile)
        return original(profile)

    monkeypatch.setattr(render_mod, "render_agent_use_policy", _render)
    params = build_render_params(daecore_version="0.0.0-test")

    params.as_mapping()
    params.as_mapping()

    assert len(calls) == 4


def test_owned_parent_templates_render_the_receipt_capable_policy() -> None:
    params = build_render_params(daecore_version="0.0.0-test")
    text_templates = (
        TEMPLATES / "AGENTS.md.tmpl",
        TEMPLATES / "CLAUDE.md.tmpl",
    )
    for path in text_templates:
        rendered = render(path.read_text(encoding="utf-8"), params)
        assert POLICY_VERSION in rendered, path
        assert "conversation receipt" in rendered, path
        for clause_id in ("AUP-1", "AUP-2", "AUP-3", "AUP-3a", "AUP-4", "AUP-5", "AUP-6", "AUP-7"):
            assert clause_id in rendered, (path, clause_id)


def test_owned_fallback_templates_do_not_claim_receipt_delivery() -> None:
    params = build_render_params(daecore_version="0.0.0-test")
    text_templates = (
        TEMPLATES / "cursor" / "rules" / "00-daecore-memory-layer.mdc",
        TEMPLATES / "copilot" / "instructions-section.md",
    )
    for path in text_templates:
        rendered = render(path.read_text(encoding="utf-8"), params)
        assert POLICY_VERSION in rendered, path
        assert "session receipt delivery is not proven" in rendered, path
        assert "Do not assume broad orientation was established" in rendered, path
        for clause_id in ("AUP-1", "AUP-2", "AUP-3", "AUP-3a", "AUP-4", "AUP-5", "AUP-6", "AUP-7"):
            assert clause_id in rendered, (path, clause_id)


def test_server_instructions_embed_the_server_policy_rendering() -> None:
    from daecore.server import _build_instructions

    assert render_agent_use_policy(RenderProfile.SERVER) in _build_instructions()


def test_subagent_hook_emits_only_the_subagent_policy_profile() -> None:
    params = build_render_params(daecore_version="0.0.0-test")
    hook = (
        TEMPLATES
        / "claude-code"
        / "hooks"
        / "pre"
        / "pre-daecore-subagent-reminder.js"
    )
    rendered = render(hook.read_text(encoding="utf-8"), params)
    match = re.search(r"const reminder = (?P<value>\".*\");", rendered)
    assert match is not None
    reminder = json.loads(match.group("value"))
    assert reminder == render_agent_use_policy(RenderProfile.SUBAGENT)
    assert "targeted recall-only" in reminder
    assert "readFileSync(0" in rendered
    assert "subagentType" in rendered
    assert "subagentType === 'Explore'" in rendered
    assert "subagentType === 'Plan'" in rendered
    for forbidden in (
        "mcp__daecore__remember",
        "mcp__daecore__annotate_memory",
        "mcp__daecore__merge_memories",
        "mcp__daecore__supersede_memory",
    ):
        assert forbidden not in rendered


def test_shared_context_hook_delegates_receipt_binding_to_hidden_bridge() -> None:
    params = build_render_params(daecore_version="0.0.0-test")
    hook = TEMPLATES / "shared" / "host-context-bind.js"
    rendered = render(hook.read_text(encoding="utf-8"), params)
    assert "adoption-ledger.jsonl" not in rendered
    assert "raw_host_session_id" in rendered
    assert "JSON.parse" in rendered
    assert "spawnSync" in rendered
    assert "_context-bind" in rendered
    assert params.daecore_command.replace("\\", "/") in rendered
    assert "additionalContext" in rendered
