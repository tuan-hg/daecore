"""Behavioural tests for coordinate enums and CodeAnchor in daecore.memory.coordinates."""
from __future__ import annotations

from daecore.memory.coordinates import (
    DEFAULT_ACTION_VECTOR,
    DEFAULT_MEMORY_KIND,
    ActionVector,
    CodeAnchor,
    ContentType,
    EpistemicClass,
    LifecycleState,
    MemoryKind,
    ValidationStatus,
)


def test_content_type_has_all_schema_values() -> None:
    expected = {
        'trap', 'pattern', 'decision', 'rule', 'design', 'constraint',
        'observation', 'state', 'opportunity', 'heuristic', 'debunked',
        'synthesis',
    }
    assert {m.value for m in ContentType} == expected


def test_epistemic_class_has_no_refuted_value() -> None:
    # Refuted records use lifecycle_state, not epistemic_class.
    assert 'refuted' not in {m.value for m in EpistemicClass}


def test_epistemic_class_includes_agent_authored() -> None:
    assert EpistemicClass.AGENT_AUTHORED in EpistemicClass


def test_lifecycle_state_includes_refuted() -> None:
    assert LifecycleState.REFUTED in LifecycleState


def test_validation_status_has_all_schema_values() -> None:
    assert {m.value for m in ValidationStatus} == {
        'unverified', 'hypothesis', 'empirically_validated', 'canonical',
    }


def test_action_vector_has_all_schema_values() -> None:
    assert {m.value for m in ActionVector} == {
        'inform', 'guard', 'recommend', 'require',
    }


def test_memory_kind_has_all_schema_values() -> None:
    assert {m.value for m in MemoryKind} == {'episodic', 'semantic', 'procedural'}


def test_default_action_vector_per_content_type() -> None:
    # Default retrieval actions per content type.
    assert DEFAULT_ACTION_VECTOR[ContentType.RULE] == ActionVector.REQUIRE
    assert DEFAULT_ACTION_VECTOR[ContentType.TRAP] == ActionVector.GUARD
    assert DEFAULT_ACTION_VECTOR[ContentType.DEBUNKED] == ActionVector.GUARD
    assert DEFAULT_ACTION_VECTOR[ContentType.PATTERN] == ActionVector.RECOMMEND
    assert DEFAULT_ACTION_VECTOR[ContentType.OBSERVATION] == ActionVector.INFORM


def test_default_memory_kind_per_content_type() -> None:
    # Procedural memory is explicit, never inferred from content type.
    assert DEFAULT_MEMORY_KIND[ContentType.DECISION] == MemoryKind.SEMANTIC
    assert DEFAULT_MEMORY_KIND[ContentType.OBSERVATION] == MemoryKind.EPISODIC
    assert DEFAULT_MEMORY_KIND[ContentType.STATE] == MemoryKind.EPISODIC
    # PROCEDURAL is never a default value (must be explicit)
    assert MemoryKind.PROCEDURAL not in DEFAULT_MEMORY_KIND.values()


def test_default_action_vector_covers_all_content_types() -> None:
    assert set(DEFAULT_ACTION_VECTOR) == set(ContentType)


def test_default_memory_kind_covers_all_content_types() -> None:
    assert set(DEFAULT_MEMORY_KIND) == set(ContentType)


def test_code_anchor_round_trip_with_hash() -> None:
    anchor = CodeAnchor(
        file_path_pattern='api/src/transactions/transaction.service.ts',
        symbol_name='TransactionService.validateAmount',
        ast_node_hash='abc123',
    )
    payload = anchor.to_dict()
    assert payload == {
        'file_path_pattern': 'api/src/transactions/transaction.service.ts',
        'symbol_name': 'TransactionService.validateAmount',
        'ast_node_hash': 'abc123',
    }
    assert CodeAnchor.from_dict(payload) == anchor


def test_code_anchor_ast_node_hash_optional() -> None:
    anchor = CodeAnchor(file_path_pattern='docs/foo.md', symbol_name='section-1')
    assert anchor.ast_node_hash is None
    assert CodeAnchor.from_dict(anchor.to_dict()).ast_node_hash is None
