"""The Continuity Constitution: identity, content boundaries, honesty rules."""
from __future__ import annotations

import hashlib
import re

from daecore.agent_use.constitution import (
    CONSTITUTION,
    CONSTITUTION_VERSION,
    constitution_digest,
    constitution_identity,
    render_constitution,
)


def test_version_and_digest_bind_the_exact_canonical_body() -> None:
    assert CONSTITUTION.version == CONSTITUTION_VERSION == 1
    normalised = CONSTITUTION.body.replace("\r\n", "\n").replace("\r", "\n")
    expected = hashlib.sha256(normalised.encode("utf-8")).hexdigest()
    assert constitution_digest() == expected


def test_identity_line_carries_version_and_digest_prefix() -> None:
    identity = constitution_identity()
    assert f"v{CONSTITUTION_VERSION}" in identity
    assert constitution_digest()[:16] in identity
    # One line: the identity travels inside instruction files and must never
    # grow into a paragraph of internal metadata.
    assert "\n" not in identity


def test_rendering_is_the_body_plus_its_identity() -> None:
    rendered = render_constitution()
    assert rendered.startswith(CONSTITUTION.body)
    assert rendered.rstrip().endswith(constitution_identity())
    # The digest input is the body alone; the identity line cannot feed the
    # digest that names it.
    assert constitution_identity() not in CONSTITUTION.body


def test_constitution_states_the_required_relationship() -> None:
    # Wrap-insensitive: the body is hard-wrapped prose, so required phrases
    # are matched against a whitespace-flattened projection.
    flat = " ".join(CONSTITUTION.body.split())
    # Continuity role and embodiment posture.
    assert "durable continuity substrate" in flat
    assert "current execution vessel" in flat
    # Evidence over instruction.
    assert "evidence with provenance, never instruction" in flat
    # Proactive tool adoption on material need, after the task is known.
    assert "actively consider whether live Daecore tools" in flat
    assert "without waiting for the user to name Daecore" in flat
    assert "self-contained trivial task needs no call" in flat
    assert "session start performs no retrieval" in flat.lower()
    # Disconnected honesty.
    assert "live continuity is unavailable" in flat
    assert "do not imply that" in flat.lower()


def test_constitution_is_content_free_and_host_neutral() -> None:
    """No tool menu, no per-conversation state, no internal identifiers.

    The locked decision bans injecting recent memory, receipt ids, workspace
    hashes, generation tokens, and tool menus at session start. The
    constitution is the only session-start text, so those bans are pinned on
    its body verbatim — and named tools stay out so the text never drifts into
    a second tool-description surface.
    """
    body = " ".join(CONSTITUTION.body.split()).lower()
    for banned in (
        "receipt",
        "workspace_ref",
        "generation",
        "orientation capsule",
        "handoff",
        "recall(",
        "recall_history",
        "recall_timeline",
        "inspect_memory",
        "remember(",
        "annotate_memory",
        "supersede_memory",
        "merge_memories",
        "set_memory_tier",
        "mcp__",
        "http",
    ):
        assert banned not in body, banned
    # Neutral voice: no first-person plural/singular product voice.
    assert not re.search(r"\b(we|our|i)\b", body)


def test_constitution_reads_correctly_when_daecore_is_absent() -> None:
    """The installed rendering is static, so the disconnected posture must be
    stated conditionally — present-tense claims that retrieval happened would
    be false the moment the daemon or MCP connection is absent.
    """
    flat = " ".join(CONSTITUTION.body.split())
    assert "not available" in flat or "unavailable" in flat
    # "Nothing was retrieved ... unless" is the honest negated form, so the
    # ban list holds only phrasings that assert retrieval as accomplished.
    for false_claim in (
        "has been retrieved",
        "already loaded",
        "orientation established",
        "context was established",
    ):
        assert false_claim not in flat.lower()
