"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.memory import (
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryTier,
    ResolutionAction,
    apply_agent_resolution,
    build_conflict_packets,
    resolve_conflicts,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


def _remember_with_facet(store, content: str, score: float, **kwargs):
    return store.remember(
        content,
        types=['trap'],
        facet_posteriors={'trap': score},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        **kwargs,
    )

class ConflictResolutionTests(unittest.TestCase):
    def test_conflict_packets_expose_agent_decision_contract(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = _remember_with_facet(
                store,
                "Daecore mirror validation can rely on canonical git status.",
                0.45,
                tier=MemoryTier.LONG,
                now=now - timedelta(days=40),
            )
            new = _remember_with_facet(
                store,
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                0.92,
                tier=MemoryTier.LONG,
                now=now,
                evidence={"command": "sync_to_public.py --check"},
            )

            packets = build_conflict_packets(store, now=now)

            self.assertEqual(len(packets), 1)
            packet = packets[0]
            self.assertEqual(packet["suggested_action"], "supersede")
            self.assertEqual(packet["suggested_winner_id"], new.id)
            self.assertEqual(packet["suggested_loser_id"], old.id)
            self.assertEqual(set(packet["record_ids"]), {old.id, new.id})
            self.assertIn("decision_contract", packet)
            self.assertIn("agent_instructions", packet)
            self.assertIn("shared_terms", packet["evidence"])

    def test_apply_agent_resolution_supersedes_with_reasoning_event(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = _remember_with_facet(
                store,
                "Daecore mirror validation can rely on canonical git status.",
                0.45,
                tier=MemoryTier.LONG,
                now=now - timedelta(days=40),
            )
            new = _remember_with_facet(
                store,
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                0.92,
                tier=MemoryTier.LONG,
                now=now,
                evidence={"command": "sync_to_public.py --check"},
            )
            packet = build_conflict_packets(store, now=now)[0]
            decision = {
                "conflict_id": packet["conflict_id"],
                "action": "supersede",
                "winner_id": new.id,
                "loser_id": old.id,
                "confidence": 0.91,
                "reasoning": "Current validated parity workflow contradicts the older canonical-git-status memory.",
            }

            result = apply_agent_resolution(store, decision, now=now)
            old_after = store.get(old.id)
            new_after = store.get(new.id)
            resolved_events = [
                event for event in store.list_events()
                if event.event_type == MemoryEventType.RESOLVED
            ]

            self.assertEqual(result["applied"], True)
            self.assertEqual(old_after.state, MemoryState.SUPERSEDED)
            self.assertEqual(old_after.superseded_by, new.id)
            self.assertIn(old.id, new_after.linked_memory_ids)
            self.assertTrue(any(event.metadata.get("conflict_id") == packet["conflict_id"] for event in resolved_events))

    def test_apply_agent_resolution_rejects_low_confidence_supersession(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = _remember_with_facet(
                store,
                "Daecore mirror validation can rely on canonical git status.",
                0.45,
                tier=MemoryTier.LONG,
                now=now - timedelta(days=40),
            )
            new = _remember_with_facet(
                store,
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                0.92,
                tier=MemoryTier.LONG,
                now=now,
            )
            packet = build_conflict_packets(store, now=now)[0]

            with self.assertRaises(ValueError):
                apply_agent_resolution(store, {
                    "conflict_id": packet["conflict_id"],
                    "action": "supersede",
                    "winner_id": new.id,
                    "loser_id": old.id,
                    "confidence": 0.20,
                    "reasoning": "Weak hunch.",
                }, now=now)

            self.assertEqual(store.get(old.id).state, MemoryState.ACTIVE)

    def test_apply_agent_resolution_requires_active_conflict_packet(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            first = _remember_with_facet(
                store,
                "Use parity checks after Daecore mirror sync.",
                0.80,
                tier=MemoryTier.LONG,
                now=now,
            )
            second = _remember_with_facet(
                store,
                "Use ruff after Daecore mirror sync.",
                0.82,
                tier=MemoryTier.LONG,
                now=now,
            )

            with self.assertRaises(ValueError):
                apply_agent_resolution(store, {
                    "conflict_id": "conf_not_active",
                    "action": "supersede",
                    "winner_id": first.id,
                    "loser_id": second.id,
                    "confidence": 0.95,
                    "reasoning": "This should not apply because no active conflict packet exists.",
                }, now=now)

            self.assertEqual(store.get(second.id).state, MemoryState.ACTIVE)

    def test_auto_resolver_supersedes_weaker_conflicting_memory(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = _remember_with_facet(
                store,
                "Daecore mirror validation can rely on canonical git status.",
                0.45,
                tier=MemoryTier.LONG,
                now=now - timedelta(days=40),
            )
            new = _remember_with_facet(
                store,
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                0.92,
                tier=MemoryTier.LONG,
                now=now,
                evidence={"command": "sync_to_public.py --check"},
            )

            decisions = resolve_conflicts(store, now=now, apply=True)
            old_after = store.get(old.id)
            new_after = store.get(new.id)

            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0].action, ResolutionAction.SUPERSEDE)
            self.assertEqual(decisions[0].winner_id, new.id)
            self.assertEqual(old_after.state, MemoryState.SUPERSEDED)
            self.assertEqual(new_after.state, MemoryState.ACTIVE)

    def test_auto_resolver_never_conflicts_across_workspaces(self):
        # Records attributed to DIFFERENT workspaces (both non-None) are
        # parallel truths about different codebases, never a conflict.
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                "Use canonical venv for mirror tests.",
                tier=MemoryTier.SHORT,
                workspace_id="ws-windows",
                now=now,
            )
            store.remember(
                "Use local venv for mirror tests.",
                tier=MemoryTier.SHORT,
                workspace_id="ws-linux",
                now=now,
            )

            decisions = resolve_conflicts(store, now=now, apply=True)

            self.assertEqual(decisions, [])
            self.assertEqual(len(store.list_records()), 2)
