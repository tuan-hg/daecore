"""TDD red→green: EpistemicClass.USER_CONFIRMED renamed to CONFIRMED.

Four invariant areas:
1. Enum shape — CONFIRMED exists with value 'confirmed'; USER_CONFIRMED is gone.
2. Floor membership — 'confirmed' is in _FLOOR_CLASSES; 'user_confirmed' is not.
3. Self-reinforcement guard — manual-source seed → CONFIRMED/floor-eligible;
   plain remember() → non-floor (agent cannot self-promote into the floor).
4. Rename migration — a legacy 'user_confirmed' record on disk reads back as
   'confirmed' (from_dict remap), staying readable and floor-eligible.
"""
from __future__ import annotations

import pytest

from daecore.memory.coordinates import EpistemicClass
from daecore.salience.gate import _FLOOR_CLASSES, GateConfig, apply_gate
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.situation import SituationVector
from daecore.salience.stats import SessionState


# ---------------------------------------------------------------------------
# 1. Enum shape
# ---------------------------------------------------------------------------

class TestEpistemicClassShape:
    def test_confirmed_member_exists_with_correct_value(self):
        assert EpistemicClass.CONFIRMED.value == 'confirmed'

    def test_user_confirmed_member_is_gone(self):
        with pytest.raises(AttributeError):
            _ = EpistemicClass.USER_CONFIRMED  # noqa: B018

    def test_confirmed_is_in_enum(self):
        assert 'confirmed' in {m.value for m in EpistemicClass}

    def test_user_confirmed_value_not_in_enum(self):
        assert 'user_confirmed' not in {m.value for m in EpistemicClass}


# ---------------------------------------------------------------------------
# 2. Floor membership
# ---------------------------------------------------------------------------

class TestFloorMembership:
    def test_confirmed_in_floor_classes(self):
        assert 'confirmed' in _FLOOR_CLASSES

    def test_user_confirmed_not_in_floor_classes(self):
        assert 'user_confirmed' not in _FLOOR_CLASSES

    def test_canonical_still_in_floor_classes(self):
        """Regression guard: the rename must not disturb canonical."""
        assert 'canonical' in _FLOOR_CLASSES

    def test_confirmed_candidate_passes_gate(self):
        """A candidate with 'confirmed' must clear the floor and fire."""
        cand = SalienceCandidate(
            id='c1',
            content='operator-seeded rule content',
            score=0.9,
            source='generated_memory',
            epistemic_class=EpistemicClass.CONFIRMED.value,
            validation_status='empirically_validated',
            action_vector='recommend',
            evidence={},
        )
        sit = SituationVector(
            zone='ledger',
            recent_edit_paths=('ledger/x.py',),
            code_anchors=(),
            context_window_tokens=0,
            estimated_used_tokens=0,
            prompt='harden the ledger path',
        )
        result = apply_gate([cand], sit, SessionState(), GateConfig())
        assert len(result.survivors) == 1, (
            f"'confirmed' floor candidate must fire; drops={result.drops}"
        )


# ---------------------------------------------------------------------------
# 3. Self-reinforcement guard regression
# ---------------------------------------------------------------------------

class TestSelfReinforcementGuard:
    """Verify the two paths are genuinely distinct after the rename.

    manual-source seed (operator CLI) → CONFIRMED → floor-eligible
    plain engine remember()           → derived_synthesis (catch-all) → NOT floor-eligible
    MCP remember() stamp              → agent_authored → floor-eligible (Membrane guards content)
    """

    def test_manual_source_seed_uses_confirmed_and_is_floor_eligible(self, tmp_path, monkeypatch):
        """Operator-authored procedural rules use EpistemicClass.CONFIRMED and clear the floor."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'mem'))
        (tmp_path / 'docs').mkdir(exist_ok=True)
        (tmp_path / 'docs' / 'lessons.md').write_text('# Lessons\n', encoding='utf-8')
        toml = tmp_path / 'daecore.toml'
        toml.write_text(
            'schema_version = 1\n'
            '[security]\nencrypt_at_rest = false\n'
            '[[sources]]\nname = "lessons"\npath = "docs/lessons.md"\n',
            encoding='utf-8',
        )
        from daecore.config import load_config
        from daecore.memory import MemoryStore
        from daecore.memory.coordinates import MemoryKind

        store = MemoryStore(load_config(toml))
        store.remember(
            content="Touches money movement ('ledger'): recall prior lessons before editing.",
            memory_kind=MemoryKind.PROCEDURAL.value,
            epistemic_class=EpistemicClass.CONFIRMED.value,
            action_vector='recommend',
            source='manual-source',
            scope=None,
            confidence=1.0,
        )
        rules = [r for r in store.list_records() if r.memory_kind == MemoryKind.PROCEDURAL.value]
        assert len(rules) == 1

        rule = rules[0]
        # Operator seed must use CONFIRMED (not USER_CONFIRMED)
        assert rule.epistemic_class == EpistemicClass.CONFIRMED.value, (
            f"expected 'confirmed', got {rule.epistemic_class!r}"
        )
        assert rule.source == 'manual-source'
        # Floor eligibility: 'confirmed' is in _FLOOR_CLASSES
        assert rule.epistemic_class in _FLOOR_CLASSES

    def test_plain_engine_write_is_below_floor(self, tmp_path):
        """A plain engine store.remember() lands at the fail-closed catch-all
        'derived_synthesis' (synthetic) — NOT floor-eligible. A bare engine write
        never self-promotes into the pre-attentive floor.

        The MCP `remember` tool stamps 'agent_authored', which IS floor-eligible
        as of the 2026-06-24 widening: written memory fires pre-attentively, with
        the scanner-flagged Membrane (salience/infer.py) — not the pedigree floor
        — as the content-safety gate. So the floor is no longer the agent-write
        guard; the engine catch-all staying synthetic is."""
        from daecore.memory.store import MemoryStore

        store = MemoryStore(tmp_path)
        rec = store.remember('some agent observation', _stamped_source='claude-code')
        loaded = store.get(rec.id)
        assert loaded.epistemic_class not in _FLOOR_CLASSES, (
            f"plain engine write must not be floor-eligible, got {loaded.epistemic_class!r}"
        )
        assert 'derived_synthesis' not in _FLOOR_CLASSES   # engine catch-all stays synth
        assert 'agent_authored' in _FLOOR_CLASSES           # MCP stamp fires by design (Membrane guards content)

    def test_confirmed_is_distinct_from_agent_authored(self):
        """Ensure the two values are different strings — sanity pin."""
        assert EpistemicClass.CONFIRMED.value != EpistemicClass.AGENT_AUTHORED.value


# ---------------------------------------------------------------------------
# 4. Rename migration on read
# ---------------------------------------------------------------------------

class TestRenameMigrationOnRead:
    """A record persisted with the pre-rename 'user_confirmed' literal must read
    back as 'confirmed' (from_dict rename migration), so stores written before
    the rename stay readable and floor-eligible. (Deserialization-level coverage
    also lives in tests/memory/test_schema_v1_v2_backcompat.py.)"""

    def test_legacy_on_disk_value_reads_back_as_confirmed(self, tmp_path):
        from daecore.memory.store import MemoryStore
        from daecore.memory.schema import MemoryEventType
        from daecore.time_utils import utc_now

        store = MemoryStore(tmp_path)
        rec = store.remember('operator seed', epistemic_class='confirmed')
        # Force the on-disk value to the pre-rename literal, bypassing the write
        # path's validation (patch_matching_under_lock does not re-validate) to
        # reproduce a record persisted before the rename.
        store.patch_matching_under_lock(
            match=lambda r: r.id == rec.id,
            patch=lambda r: setattr(r, 'epistemic_class', 'user_confirmed'),
            apply=True,
            event_type=MemoryEventType.EPISTEMIC_RECLASSIFIED,
            reason='test: simulate pre-rename on-disk record',
            now=utc_now(),
        )
        # Reading it back must remap to 'confirmed' and must not raise.
        loaded = store.get(rec.id)
        assert loaded.epistemic_class == EpistemicClass.CONFIRMED.value
        assert loaded.epistemic_class in _FLOOR_CLASSES
