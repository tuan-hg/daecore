"""The agent-use policy: one server rendering, current tools, honest wording."""
from __future__ import annotations

import re

from daecore.agent_use.policy import (
    AGENT_USE_POLICY,
    POLICY_VERSION,
    render_agent_use_policy,
)
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES


def test_policy_owns_every_required_capability_clause() -> None:
    assert POLICY_VERSION == "agent-use.v6"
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


def test_render_names_current_public_policy_tools() -> None:
    rendered = render_agent_use_policy()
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


def test_render_names_no_retired_recall_tool() -> None:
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
    rendered = render_agent_use_policy()
    for name in retired:
        assert not re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", rendered), name


def test_render_preserves_every_clause_without_write_quota_language() -> None:
    banned = (
        "over-write",
        "no downside to over-writing",
        "after every durable",
        "write early and often",
        "rolling adoption rate",
    )
    rendered = render_agent_use_policy()
    for clause_id in ("AUP-1", "AUP-2", "AUP-3", "AUP-3a", "AUP-4", "AUP-5", "AUP-6", "AUP-7"):
        assert clause_id in rendered
    lowered = rendered.lower()
    assert not any(fragment in lowered for fragment in banned)


def test_policy_starts_from_the_constitution_not_receipt_orientation() -> None:
    """v6 replaced receipt-established orientation. The retired receipt
    vocabulary is contract language, not phrasing: a rendering that reads
    "conversation receipt" tells the host a protocol exists that no code
    implements any more.
    """
    rendered = render_agent_use_policy()
    assert POLICY_VERSION in rendered
    for phrase in (
        "Session start establishes no orientation",
        "Continuity Constitution",
        "explicit recall operations after the",
        "actively assess whether prior decisions",
        "without waiting for the user to name it",
        "self-contained trivial task",
        "retrieve repeatedly just in case",
        "`recall_history()` only for recovery or a materially",
        "direct natural-language",
        "the recall operation's `query` field",
        "not named `question`",
        "Retrieve only when a material need remains",
        "server owns mechanical preflight",
        "a compulsory extra recall is not required",
    ):
        assert phrase in rendered
    lowered = rendered.lower()
    for retired_phrase in (
        "conversation receipt",
        "receipt-capable",
        "receipt-established",
        "orientation capsule",
        "handoff token",
    ):
        assert retired_phrase not in lowered
    assert "call `recall_history()` before planning" not in lowered


def test_policy_encodes_bounded_query_repair_and_lifecycle_noop() -> None:
    rendered = render_agent_use_policy()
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
    rendered = render_agent_use_policy()
    assert "lazy-loaded" in rendered
    assert "Every recall operation is retrieval-only" in rendered
    assert "hostile fork" in rendered
    assert "prompt-injected" in rendered
    assert "outside the excerpt fences" in rendered


def test_policy_keeps_the_subagent_boundary_clause() -> None:
    rendered = render_agent_use_policy()
    assert "targeted recall-only" in rendered
    assert "A targeted recall is not a lifecycle handoff" in rendered
    assert "report durable findings to the parent" in rendered
    assert (
        "advisory on hosts that do not expose enforceable per-child tool grants"
        in rendered
    )


def test_server_instructions_embed_policy_and_constitution_identity() -> None:
    from daecore.agent_use.constitution import constitution_identity
    from daecore.server import _build_instructions

    instructions = _build_instructions()
    assert render_agent_use_policy() in instructions
    assert constitution_identity() in instructions
    assert "durable, self-governed continuity substrate" in instructions
    assert "current execution vessel" in instructions


def test_agentic_prompts_follow_the_current_proactive_recall_contract() -> None:
    from daecore.server.prompts import register_agentic_prompts

    class Recorder:
        def __init__(self) -> None:
            self.prompts = {}

        def prompt(self, *, name, description):
            assert description

            def register(fn):
                self.prompts[name] = fn
                return fn

            return register

    recorder = Recorder()
    register_agentic_prompts(recorder)
    prompts = recorder.prompts
    assert 'daecore_maintain_memory' not in prompts
    rendered = '\n'.join(prompt() for prompt in prompts.values())
    assert 'daecore memory maintain' not in rendered
    assert 'changing focus does not retrieve different evidence' in rendered
    assert 'at most one clarified same-intent repair' in rendered
