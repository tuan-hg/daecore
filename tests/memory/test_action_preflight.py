"""Agent-facing memory mutation preparation contract."""
from __future__ import annotations

import ast
import inspect
from dataclasses import FrozenInstanceError
from datetime import timedelta
from pathlib import Path

import pytest

from daecore.evidence_identity import (
    AmbiguousEvidenceReference,
    EvidenceKind,
)
from daecore.memory.action_preflight import (
    MemoryActionIntent,
    MemoryActionRefusal,
    PreparedMemoryAction,
    prepare_memory_action,
)
from daecore.memory.coordinates import Attention
from daecore.memory.correction import (
    CorrectionError,
    annotate_record,
    annotations_for,
    merge_records,
    supersede_record,
)
from daecore.memory.remember import RememberDisposition, RememberWriteResult
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now as _utc_now
from tests._helpers.evidence_ids import colliding_refs, corp_ref, mem_ref
from tests._helpers.memory_state import set_exact_record_state


def _prepared(result: PreparedMemoryAction | MemoryActionRefusal) -> PreparedMemoryAction:
    assert isinstance(result, PreparedMemoryAction)
    return result


def _refusal(result: PreparedMemoryAction | MemoryActionRefusal) -> MemoryActionRefusal:
    assert isinstance(result, MemoryActionRefusal)
    return result


def _execute_remember(store: MemoryStore, prepared: PreparedMemoryAction) -> RememberWriteResult:
    assert prepared.content is not None
    result = store.remember(
        prepared.content,
        workspace_id=prepared.workspace_id,
        producer_id=prepared.producer_id,
    )
    assert isinstance(result, RememberWriteResult)
    return result


def test_action_registry_is_exactly_the_five_public_agent_mutations() -> None:
    assert {action.value for action in MemoryActionIntent} == {
        "remember",
        "annotate_memory",
        "supersede_memory",
        "merge_memories",
        "revert_correction",
    }


def test_unknown_action_fails_closed_with_typed_refusal(tmp_path: Path) -> None:
    result = _refusal(prepare_memory_action("forget", store=MemoryStore(tmp_path)))

    assert result.code == "action_preflight.unknown_action"
    assert result.as_text().startswith("REFUSED [action_preflight.unknown_action]")


def test_remember_reports_created_exact_and_near_reinforcement(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    first_text = "retry budgets must be bounded so an outage cannot amplify load"
    near_text = "cap retry budgets because unlimited retries magnify an outage"

    first = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=first_text,
            producer_id='host-agent',
        )
    )
    created = _execute_remember(store, first)
    assert created.disposition is RememberDisposition.CREATED

    duplicate = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=first_text,
            producer_id='host-agent',
        )
    )
    reinforced = _execute_remember(store, duplicate)
    assert reinforced.disposition is RememberDisposition.REAFFIRMED
    assert reinforced.record.id == created.record.id

    store._engine._near_dup_enabled = True
    store._engine._near_dup_threshold = 0.94
    store._engine._near_dup_probe = lambda _content: (created.record.id, 0.97)
    near = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=near_text,
            producer_id='host-agent',
        )
    )
    near_result = _execute_remember(store, near)
    assert near_result.disposition is RememberDisposition.NEAR_DUPLICATE
    assert near_result.record.id == created.record.id


def test_near_duplicate_probe_failure_is_fail_soft_and_visible(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store._engine._near_dup_enabled = True
    store._engine._near_dup_probe = lambda _content: (_ for _ in ()).throw(
        RuntimeError("probe unavailable")
    )
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a genuinely new durable observation",
            producer_id='host-agent',
        )
    )

    result = _execute_remember(store, prepared)

    assert result.disposition is RememberDisposition.CREATED
    assert result.warnings == ("near_duplicate_probe_unavailable",)


def test_annotate_allows_active_and_dormant_targets_and_requires_evidence(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember("the worker polls every ten seconds").record
    evidence = store.remember("the deployed worker config confirms ten seconds").record

    ready = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        annotation_class="confirmed",
        content="checked against the deployed config",
        evidence_refs=[evidence.id],
    )
    assert isinstance(ready, PreparedMemoryAction)

    invalid = _refusal(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[target.id],
            annotation_class="confirmed",
            content="checked",
            evidence_refs=["missing-evidence"],
        )
    )
    assert invalid.code == "action_preflight.invalid_evidence_refs"

    missing = _refusal(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[target.id],
            annotation_class="confirmed",
            content="checked",
            evidence_refs=[mem_ref("absent evidence")],
        )
    )
    assert missing.code == "action_preflight.evidence_unavailable"

    # Dormancy is the stored deadline moving into the past, not a flag.
    target.dormant_at = _utc_now() - timedelta(days=1)
    set_exact_record_state(store, [target])
    assert store.get(target.id).attention_state() is Attention.DORMANT
    dormant = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        annotation_class="grounded",
        content="used during recovery",
    )
    assert isinstance(dormant, PreparedMemoryAction)


def test_evidence_ambiguity_and_store_failure_remain_distinct_refusals(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember("the deployed interval is ten seconds").record
    shared = "a" * 32
    first, second = colliding_refs(EvidenceKind.CORPUS, shared, "1", "2")

    def ambiguous(_reference: str) -> str:
        raise AmbiguousEvidenceReference(
            "the abbreviation names two corpus rows",
            (first, second),
        )

    refusal = _refusal(prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        annotation_class="confirmed",
        content="checked",
        evidence_refs=[f"corp_{shared}"],
        evidence_ref_resolver=ambiguous,
    ))
    assert refusal.code == "action_preflight.ambiguous_evidence_ref"
    assert "two corpus rows" in refusal.message

    def unavailable(_reference: str) -> str:
        raise OSError("index is locked")

    refusal = _refusal(prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        annotation_class="confirmed",
        content="checked",
        evidence_refs=[first],
        evidence_ref_resolver=unavailable,
    ))
    assert refusal.code == "action_preflight.evidence_lookup_failed"
    assert "retry" in refusal.message


def test_annotate_allows_superseded_historical_target(tmp_path: Path) -> None:
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    store = MemoryStore(tmp_path)
    target = store.remember("the old worker interval was sixty seconds").record
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        supersede_record(store, target.id, reason="the interval changed")
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[target.id],
            annotation_class="corrected",
            content="historical correction verified",
        )
    )

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        annotate_record(
            store,
            prepared.target_memory_ids[0],
            annotation_class=prepared.annotation_class or "",
            content=prepared.content or "",
            evidence_refs=list(prepared.evidence_refs),
        )

    after = store.get(target.id)
    assert after is not None
    assert not after.is_current
    assert after.attention_state() is Attention.ACTIVE
    assert annotations_for(after)[0]["class"] == "corrected"


def test_prepared_values_are_normalized_immutable_and_commit_exactly(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember("the worker polls every ten seconds").record
    evidence = store.remember("the deployed config confirms ten seconds").record
    raw_ref = f"  {evidence.id}  "
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[f"  {target.id}  "],
            annotation_class="confirmed",
            content="  checked against current evidence  ",
            evidence_refs=[raw_ref, raw_ref],
        )
    )

    assert prepared.target_memory_ids == (target.id,)
    assert prepared.content == "checked against current evidence"
    # The typed reference is the whole reference; the wrapper is retired.
    assert prepared.evidence_refs == (evidence.id,)
    with pytest.raises(FrozenInstanceError):
        prepared.content = "changed"  # type: ignore[misc]

    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        annotate_record(
            store,
            prepared.target_memory_ids[0],
            annotation_class=prepared.annotation_class or "",
            content=prepared.content,
            evidence_refs=list(prepared.evidence_refs),
        )
    stored = store.get(target.id)
    assert stored is not None
    assert stored.metadata["annotations"][0]["content"] == prepared.content
    assert stored.metadata["annotations"][0]["evidence_refs"] == list(
        prepared.evidence_refs
    )


def test_remember_preparation_carries_resolved_workspace_and_origin(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    content = "  a durable observation with an attested origin  "
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=content,
            workspace_id="ws-a",
            producer_id="codex",
        )
    )

    assert prepared.content == content
    assert prepared.workspace_id == "ws-a"
    assert prepared.producer_id == "codex"


def test_remember_preparation_rejects_malformed_trusted_provenance(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)

    missing_producer = _refusal(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a durable observation",
            producer_id=" ",
        )
    )
    malformed_workspace = _refusal(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a durable observation",
            producer_id='host-agent',
            workspace_id=" ",
        )
    )

    omitted_producer = _refusal(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content='a durable observation',
        )
    )

    assert missing_producer.code == "action_preflight.invalid_provenance"
    assert malformed_workspace.code == "action_preflight.invalid_provenance"
    assert omitted_producer.code == "action_preflight.invalid_provenance"


def test_merge_refuses_cross_workspace_targets_before_winner_mint(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    first = store.remember("fragment one", workspace_id="ws-aaaa").record
    second = store.remember("fragment two", workspace_id="ws-bbbb").record

    result = _refusal(
        prepare_memory_action(
            MemoryActionIntent.MERGE,
            store=store,
            target_memory_ids=[first.id, second.id],
            content="one consolidated fact",
            correction_reason="these are fragments",
        )
    )

    assert result.code == "action_preflight.workspace_mismatch"
    # A refused merge leaves both records exactly as they were.
    assert store.get(first.id).attention_state() is Attention.ACTIVE
    assert store.get(second.id).attention_state() is Attention.ACTIVE
    assert store.get(first.id).is_current
    assert store.get(second.id).is_current


def test_merge_rechecks_workspace_attribution_inside_commit_lock(tmp_path: Path) -> None:
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    store = MemoryStore(tmp_path)
    first = store.remember("fragment one", workspace_id="ws-aaaa").record
    second = store.remember("fragment two", workspace_id="ws-aaaa").record
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.MERGE,
            store=store,
            target_memory_ids=[first.id, second.id],
            content="one consolidated fact",
            correction_reason="these are fragments",
        )
    )
    second.workspace_id = "ws-bbbb"
    set_exact_record_state(store, [second])
    winner = store.remember(prepared.content or "").record

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ), pytest.raises(CorrectionError, match="different workspace"):
        merge_records(
            store,
            list(prepared.target_memory_ids),
            reason=prepared.correction_reason or "",
            winner=winner,
            evidence_refs=list(prepared.evidence_refs),
        )


def test_supersede_refuses_non_string_replacement_content(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember("outdated fact").record

    result = _refusal(
        prepare_memory_action(
            MemoryActionIntent.SUPERSEDE,
            store=store,
            target_memory_ids=[target.id],
            content=object(),  # type: ignore[arg-type]
            correction_reason="the durable fact changed",
        )
    )

    assert result.code == "action_preflight.invalid_content"


def test_commit_rechecks_stale_corpus_evidence(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    target = store.remember("active target").record
    evidence = corp_ref('current')
    available = {evidence}
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[target.id],
            annotation_class="confirmed",
            content="checked",
            evidence_refs=[evidence],
            evidence_ref_resolver=lambda ref: ref if ref in available else None,
        )
    )
    available.clear()

    with pytest.raises(CorrectionError, match="evidence became unavailable"):
        annotate_record(
            store,
            prepared.target_memory_ids[0],
            annotation_class=prepared.annotation_class or "",
            content=prepared.content or "",
            evidence_refs=list(prepared.evidence_refs),
            evidence_ref_resolver=lambda ref: ref if ref in available else None,
        )


def test_every_public_agent_mutation_adapter_prepares_its_request() -> None:
    from daecore.server.tools import correction, memory

    handlers = (
        memory.remember,
        correction.annotate_memory,
        correction.supersede_memory,
        correction.merge_memories,
        correction.revert_correction,
    )
    for handler in handlers:
        tree = ast.parse(inspect.getsource(inspect.unwrap(handler)))
        calls = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "prepare_memory_action" in calls, handler.__name__


@pytest.mark.usefixtures("canonical_store_authority")
def test_imported_memory_admits_annotation_and_refuses_owned_rewrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The namespace gate mirrors the rights matrix, per action.

    An imported mirror may be annotated -- annotation layers Daecore-side
    metadata without touching source content, and ``correction_rights``
    grants exactly that -- while supersede and merge rewrite owned history
    and must refuse the imported reference before any lookup. The record is
    a REAL native import, because a fixture faked through ``remember()``
    carries an owned identity and cannot exercise this gate.
    """
    from types import SimpleNamespace

    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
    )

    fake_home = tmp_path / "home"
    (fake_home / ".claude" / "projects" / "-tmp-p" / "memory").mkdir(parents=True)
    (
        fake_home / ".claude" / "projects" / "-tmp-p" / "memory" / "feedback_rule.md"
    ).write_text("Prefer exact decimals in ledgers.", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(fake_home / ".daecore" / "memory"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    config = SimpleNamespace(
        repo_root=tmp_path / "project",
        memory_root=fake_home / ".daecore" / "memory",
    )
    source = discover_native_memory_sources(fake_home)[0]
    report = import_native_memory_sources(config, [source])
    assert report.records_imported == 1

    store = MemoryStore(config)
    imported = next(
        record
        for record in store.list_records(include_inactive=True)
        if record.id.startswith("imp_")
    )
    evidence = store.remember("the ledger format doc confirms exact decimals").record

    ready = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[imported.id],
            annotation_class="confirmed",
            content="checked against the ledger format doc",
            evidence_refs=[evidence.id],
        )
    )
    committed = annotate_record(
        store,
        ready.target_memory_ids[0],
        annotation_class=ready.annotation_class,
        content=ready.content,
        evidence_refs=list(ready.evidence_refs),
    )
    assert committed["annotation_class"] == "confirmed"

    for intent, targets in (
        (MemoryActionIntent.SUPERSEDE, [imported.id]),
        (MemoryActionIntent.MERGE, [imported.id, evidence.id]),
    ):
        refusal = _refusal(
            prepare_memory_action(
                intent,
                store=store,
                target_memory_ids=targets,
                content="replacement body",
                correction_reason="testing the namespace gate",
            )
        )
        assert refusal.code == "action_preflight.invalid_target"
        assert "imp_" in refusal.message
