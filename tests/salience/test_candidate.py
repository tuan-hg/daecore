"""Normalization into the current Salience candidate coordinates."""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.memory.coordinates import Origin
from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import MemoryRecord, memory_id
from daecore.salience.candidate import SalienceCandidate
from tests._helpers.evidence_ids import corp_ref


def test_generated_record_projects_current_coordinates() -> None:
    now = datetime.now(UTC)
    content = "a durable constraint"
    linked_id = memory_id("a linked durable constraint")
    record = MemoryRecord(
        id=memory_id(content),
        content=content,
        tier_mode=TierMode.PINNED_LONG,
        origin=Origin.AUTHORED,
        origin_subtype="codex",
        content_types=["constraint"],
        zone="payments",
        code_anchors=[{"file_path_pattern": "pay.py", "symbol_name": "charge"}],
        valid_at=now,
        linked_memory_ids=[linked_id],
        evidence={"derived_from": linked_id},
        workspace_id="ws-proj-a",
    )

    candidate = SalienceCandidate.from_record(record, score=0.7)

    assert candidate.source == "generated_memory"
    assert candidate.origin == "authored"
    assert candidate.origin_subtype == "codex"
    assert candidate.standing == "provisional"
    assert candidate.governance == "owned"
    assert candidate.attention == "active"
    assert candidate.corpus_state is None
    assert candidate.content_type == "constraint"
    assert candidate.code_anchors == (
        {"file_path_pattern": "pay.py", "symbol_name": "charge"},
    )
    assert candidate.valid_at == now
    assert candidate.linked_memory_ids == (linked_id,)
    assert candidate.workspace_id == "ws-proj-a"


def test_corpus_hit_projects_entry_channel_and_live_state() -> None:
    candidate = SalienceCandidate.from_corpus_hit(
        {
            "chunk_id": corp_ref("canonical-doc"),
            "text": "canonical doc",
            "score": 0.55,
            "origin": "discovered",
            "origin_subtype": "convention",
            "corpus_state": "live",
            "content_type": "mechanism",
            "evidence": {"retrieval_pipeline": "hybrid"},
        }
    )

    assert candidate.source == "corpus"
    assert candidate.origin == "discovered"
    assert candidate.standing == "canonical"
    assert candidate.governance == "mirrored"
    assert candidate.attention is None
    assert candidate.corpus_state == "live"
    assert candidate.score_kind == "corpus_fused"
    assert candidate.evidence == {"retrieval_pipeline": "hybrid"}


def test_corpus_hit_has_stable_fallbacks() -> None:
    candidate = SalienceCandidate.from_corpus_hit({"source_path": "docs/x.md"})
    assert candidate.id == "docs/x.md"
    assert candidate.content == ""
    assert candidate.score == 0.0
    assert candidate.origin == "declared"
