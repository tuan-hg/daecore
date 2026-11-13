"""Agent-facing memory mutation preparation contract."""
from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.memory.action_preflight import (
    MemoryActionIntent,
    MemoryActionRefusal,
    PreparedMemoryAction,
    prepare_memory_action,
)
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import merge_records, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.records.annotations import active_annotations
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.coordinates import Attention
from daecore.memory.records.remember import RememberDisposition, RememberWriteResult
from daecore.memory.store import MemoryStore
from daecore.time_utils import utc_now as _utc_now
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config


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
        author=prepared.author,
    )
    assert isinstance(result, RememberWriteResult)
    return result


def test_action_registry_is_exactly_the_five_public_agent_mutations() -> None:
    assert {action.value for action in MemoryActionIntent} == {
        "remember",
        "annotate_memory",
        "correct_memory",
        "correct_memory merge",
        "revert_correction",
    }


def test_unknown_action_fails_closed_with_typed_refusal(tmp_path: Path) -> None:
    result = _refusal(prepare_memory_action("forget", store=MemoryStore(store_config(tmp_path))))

    assert result.code == "action_preflight.unknown_action"
    assert result.as_text().startswith("REFUSED [action_preflight.unknown_action]")


@pytest.mark.parametrize('intent', [MemoryActionIntent.ANNOTATE, MemoryActionIntent.SUPERSEDE,
                                   MemoryActionIntent.MERGE])
def test_corpus_mutation_refusal_gives_the_source_repair_route_before_store_access(intent):
    class UnreadStore:
        def get(self, _id):
            raise AssertionError('a corpus namespace refusal must precede store access')

    targets = [corp_ref('outdated-source')]
    if intent is MemoryActionIntent.MERGE:
        targets.append(mem_ref('other'))
    result = _refusal(prepare_memory_action(
        intent, store=UnreadStore(), target_memory_ids=targets,
        content='A proposed correction.', correction_reason='The source claim is outdated.',
    ))

    assert result.code == 'action_preflight.invalid_target'
    assert 'full source location' in result.message
    assert 'read the actual source' in result.message
    assert 'existing authorization' in result.message
    assert 'report the conflict and blocker' in result.message


def test_remember_reports_creation_reaffirmation_and_optional_hint(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
    first_text = "retry budgets must be bounded so an outage cannot amplify load"
    near_text = "cap retry budgets because unlimited retries magnify an outage"

    first = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=first_text,
            author=MemoryAuthor(producer_id='host-agent'),
        )
    )
    created = _execute_remember(store, first)
    assert created.disposition is RememberDisposition.CREATED

    duplicate = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=first_text,
            author=MemoryAuthor(producer_id='host-agent'),
        )
    )
    reinforced = _execute_remember(store, duplicate)
    assert reinforced.disposition is RememberDisposition.REAFFIRMED
    assert reinforced.record.id == created.record.id

    store._writer._similar_memory_enabled = True
    store._writer._similar_memory_threshold = 0.94
    store._writer._similar_memory_probe = lambda _content: [(created.record.id, 0.97)]
    near = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=near_text,
            author=MemoryAuthor(producer_id='host-agent'),
        )
    )
    near_result = _execute_remember(store, near)
    assert near_result.disposition is RememberDisposition.CREATED
    assert near_result.record.id != created.record.id
    assert near_result.similar_memory_id == created.record.id


def test_similarity_probe_failure_saves_with_a_warning(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
    store._writer._similar_memory_enabled = True
    store._writer._similar_memory_probe = lambda _content: (_ for _ in ()).throw(
        RuntimeError("probe unavailable")
    )
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a genuinely new durable observation",
            author=MemoryAuthor(producer_id='host-agent'),
        )
    )

    result = _execute_remember(store, prepared)

    assert result.disposition is RememberDisposition.CREATED
    assert result.warnings == ("similar_memory_probe_unavailable",)


def test_annotate_allows_active_and_dormant_targets(
    tmp_path: Path,
) -> None:
    store = MemoryStore(store_config(tmp_path))
    target = store.remember("the worker polls every ten seconds").record

    ready = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        content="checked against the deployed config",
    )
    assert isinstance(ready, PreparedMemoryAction)

    # Dormancy is the stored deadline moving into the past, not a flag.
    target.dormant_at = _utc_now() - timedelta(days=1)
    set_exact_record_state(store, [target])
    assert store.get(target.id).attention_state() is Attention.DORMANT
    dormant = prepare_memory_action(
        MemoryActionIntent.ANNOTATE,
        store=store,
        target_memory_ids=[target.id],
        content="used during recovery",
    )
    assert isinstance(dormant, PreparedMemoryAction)


def test_annotate_allows_superseded_historical_target(tmp_path: Path) -> None:
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    store = MemoryStore(store_config(tmp_path))
    target = store.remember("the old worker interval was sixty seconds").record
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ):
        supersede_record(store, target.id, CorrectionRequest(
            reason="the interval changed", expected_revisions=reviewed_revisions(store, target.id),
        ))
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[target.id],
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
            content=prepared.content or "",
            expected_revisions=reviewed_revisions(store, prepared.target_memory_ids[0]),
        )

    after = store.get(target.id)
    assert after is not None
    assert not after.is_current
    assert after.attention_state() is Attention.ACTIVE
    assert active_annotations(after)[0]["content"] == "historical correction verified"


def test_remember_trims_the_identity_it_prepares(tmp_path: Path) -> None:
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=MemoryStore(store_config(tmp_path)),
            content="a fact with a padded author",
            author=MemoryAuthor(producer_id=" host-agent ", workspace_id=" ws-a "),
        )
    )

    assert (prepared.author.producer_id, prepared.author.workspace_id) == ("host-agent", "ws-a")


def test_prepared_values_are_normalized_immutable_and_commit_exactly(
    tmp_path: Path,
) -> None:
    store = MemoryStore(store_config(tmp_path))
    target = store.remember("the worker polls every ten seconds").record
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[f"  {target.id}  "],
            content="  checked against current evidence  ",
        )
    )

    assert prepared.target_memory_ids == (target.id,)
    assert prepared.content == "checked against current evidence"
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
            content=prepared.content,
            expected_revisions=reviewed_revisions(store, prepared.target_memory_ids[0]),
        )
    stored = store.get(target.id)
    assert stored is not None
    assert stored.metadata["annotations"][0]["content"] == prepared.content
    assert "citations" not in stored.metadata["annotations"][0]


def test_remember_preparation_carries_resolved_workspace_and_origin(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
    content = "  a durable observation with an attested origin  "
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content=content,
            author=MemoryAuthor(producer_id="codex", workspace_id="ws-a"),
        )
    )

    assert prepared.content == content
    assert prepared.author == MemoryAuthor(producer_id="codex", workspace_id="ws-a")


def test_remember_preparation_rejects_malformed_trusted_provenance(
    tmp_path: Path,
) -> None:
    store = MemoryStore(store_config(tmp_path))

    missing_producer = _refusal(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a durable observation",
            author=MemoryAuthor(producer_id=" "),
        )
    )
    malformed_workspace = _refusal(
        prepare_memory_action(
            MemoryActionIntent.REMEMBER,
            store=store,
            content="a durable observation",
            author=MemoryAuthor(producer_id='host-agent', workspace_id=" "),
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


def test_merge_preparation_allows_different_origins_without_changing_targets(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
    first = store.remember("fragment one", author=MemoryAuthor(workspace_id="ws-aaaa")).record
    second = store.remember("fragment two", author=MemoryAuthor(workspace_id="ws-bbbb")).record

    result = _prepared(
        prepare_memory_action(
            MemoryActionIntent.MERGE,
            store=store,
            target_memory_ids=[first.id, second.id],
            content="one consolidated fact",
            correction_reason="these are fragments",
        )
    )

    assert set(result.target_memory_ids) == {first.id, second.id}
    # Preparation does not create the winner or rewrite either original.
    assert len(store.list_records()) == 2
    assert (store.get(first.id).workspace_id, store.get(second.id).workspace_id) == ('ws-aaaa', 'ws-bbbb')
    assert store.get(first.id).attention_state() is Attention.ACTIVE
    assert store.get(second.id).attention_state() is Attention.ACTIVE
    assert store.get(first.id).is_current
    assert store.get(second.id).is_current


def test_merge_still_requires_review_of_changed_workspace_attribution(tmp_path: Path) -> None:
    from daecore.memory.records.revisions import MemoryRevisionError
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    store = MemoryStore(store_config(tmp_path))
    first = store.remember("fragment one", author=MemoryAuthor(workspace_id="ws-aaaa")).record
    second = store.remember("fragment two", author=MemoryAuthor(workspace_id="ws-aaaa")).record
    prepared = _prepared(
        prepare_memory_action(
            MemoryActionIntent.MERGE,
            store=store,
            target_memory_ids=[first.id, second.id],
            content="one consolidated fact",
            correction_reason="these are fragments",
        )
    )
    winner = store.remember(prepared.content or "").record
    reviewed = reviewed_revisions(store, prepared.target_memory_ids, winner=winner)
    second.workspace_id = "ws-bbbb"
    set_exact_record_state(store, [second])

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        authority=Authority.CANONICAL_STORE,
        effect=Effect.MUTATE,
    ), pytest.raises(MemoryRevisionError, match='changed'):
        merge_records(
            store,
            list(prepared.target_memory_ids),
            CorrectionRequest(expected_revisions=reviewed, reason=prepared.correction_reason or ""),
            replacement=Replacement(winner),
        )


def test_supersede_refuses_non_string_replacement_content(tmp_path: Path) -> None:
    store = MemoryStore(store_config(tmp_path))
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


@pytest.mark.parametrize('name,arguments', [
    ('remember', {'content': 'new body'}),
    ('annotate_memory', {'id': mem_ref('target'), 'content': 'a note'}),
    ('correct_memory', {'operation': 'retire', 'correction_reason': 'wrong claim'}),
    ('correct_memory merge', {'operation': 'merge', 'new_content': 'one body',
                              'correction_reason': 'duplicates'}),
    ('revert_correction', {'correction_id': 'corr_' + 'a' * 32}),
])
def test_every_public_agent_mutation_adapter_honors_preflight_refusal(monkeypatch, name, arguments) -> None:
    from daecore.memory import action_preflight
    from daecore.server import mutations
    from daecore.server.tools import annotation, correction, memory

    class UnreadStore:
        def __getattr__(self, attribute):
            pytest.fail(f'{name} reached the store after a preflight refusal: {attribute}')

    store = UnreadStore()
    calls = []

    def refuse(action, **kwargs):
        calls.append((action.value, kwargs['store']))
        return MemoryActionRefusal(action, 'action_preflight.test_refusal', 'the request is refused')

    owner = {'remember': memory, 'annotate_memory': annotation}.get(name, correction)
    monkeypatch.setattr(owner, 'get_context', lambda: SimpleNamespace(memory_store=lambda: store))
    monkeypatch.setattr(mutations, 'mutation_workspace', lambda _ctx: None)
    monkeypatch.setattr(action_preflight, 'prepare_memory_action', refuse)

    if name == 'annotate_memory':
        arguments = {**arguments, 'memory_revision': 'mrv1_' + '0' * 64}
    elif name.startswith('correct_memory'):
        references = [mem_ref('a'), mem_ref('b')] if name.endswith('merge') else [mem_ref('target')]
        arguments = {**arguments, 'targets': [{'id': reference, 'memory_revision': 'mrv1_' + '0' * 64}
                                              for reference in references]}
    result = inspect.unwrap(getattr(owner, name.split()[0]))(model='test-model', **arguments)

    assert calls == [(name, store)]
    assert result.packet['ok'] is False
    assert result.packet['outcome'] == 'refused'
    assert result.packet['code'] == 'action_preflight.test_refusal'
    assert result.packet['error'] == 'the request is refused'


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
    from daecore.sync.consent import grant_install_sources

    fake_home = tmp_path / "home"
    (fake_home / ".claude" / "projects" / "-tmp-p" / "memory").mkdir(parents=True)
    (
        fake_home / ".claude" / "projects" / "-tmp-p" / "memory" / "feedback_rule.md"
    ).write_text("Prefer exact decimals in ledgers.", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("DAECORE_HOME", str(fake_home / ".daecore"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    config = SimpleNamespace(
        repo_root=tmp_path / "project",
        memory_root=fake_home / ".daecore" / "memory",
    )
    source = discover_native_memory_sources(fake_home)[0]
    grant_install_sources([source])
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
            content="checked against the ledger format doc",
        )
    )
    committed = annotate_record(
        store,
        ready.target_memory_ids[0],
        content=ready.content,
        expected_revisions=reviewed_revisions(store, ready.target_memory_ids[0]),
    )
    assert committed["target_id"] == imported.id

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


def test_a_malformed_merge_target_is_named_by_position_without_repeating_it():
    class UnreadStore:
        def get(self, _id):
            raise AssertionError('a malformed reference must be refused before store access')

    result = _refusal(prepare_memory_action(
        MemoryActionIntent.MERGE, store=UnreadStore(), target_memory_ids=[mem_ref('first'), 'SECRET-7f3a sentence'],
        content='One merged statement.', correction_reason='Both notes say the same thing.',
    ))
    assert result.code == 'action_preflight.invalid_target'
    assert result.message.startswith('targets[1].id: the reference ') and 'SECRET' not in result.message
