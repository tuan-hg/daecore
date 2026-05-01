"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from unittest import mock
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.memory import (
    MemoryStoreLockTimeout,
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryTier,
    ResolutionAction,
    apply_agent_resolution,
    apply_decay,
    build_conflict_packets,
    memory_budget_report,
    memory_compaction_plan,
    resolve_conflicts,
    search_memory,
    synthesize_coactivations,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


class MemoryStoreTests(unittest.TestCase):
    def test_remember_persists_generated_memory_records(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            record = store.remember(
                "Mirror Daecore changes to the sibling OSS repo.",
                tier=MemoryTier.SHORT,
                source="agent",
                tags=["mirror", "daecore"],
            )
            loaded = MemoryStore(_config(Path(td))).get(record.id)

            self.assertEqual(record.tier, MemoryTier.SHORT)
            self.assertEqual(record.state, MemoryState.ACTIVE)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.content, record.content)
            self.assertEqual(loaded.tags, ["mirror", "daecore"])

    def test_duplicate_remember_reinforces_instead_of_bloating_store(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            first = store.remember("Use parity check after syncing Daecore.", tier=MemoryTier.SHORT)
            second = store.remember("Use parity check after syncing Daecore.", tier=MemoryTier.SHORT)
            records = store.list_records(include_inactive=True)

            self.assertEqual(first.id, second.id)
            self.assertEqual(len(records), 1)
            self.assertGreater(second.recall_count, first.recall_count)
            self.assertGreater(second.strength, first.strength)

    def test_overload_governor_admits_burst_memory_as_short_lived_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            for idx in range(3):
                store.remember(
                    f"Burst memory {idx}",
                    tier=MemoryTier.SHORT,
                    now=now + timedelta(minutes=idx),
                    overload_threshold=3,
                )

            overloaded = store.remember(
                "Burst memory that should enter overload probation.",
                tier=MemoryTier.SHORT,
                now=now + timedelta(minutes=4),
                overload_threshold=3,
            )

            self.assertEqual(overloaded.state, MemoryState.CANDIDATE)
            self.assertLess(overloaded.strength, 0.55)
            self.assertLess(overloaded.base_half_life_hours, 168.0)
            self.assertGreater(overloaded.metadata["overload"]["pressure"], 0)

    def test_content_budget_compacts_oversized_memory_into_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))

            record = store.remember(
                "Important context. " + ("noisy detail " * 100),
                tier=MemoryTier.SHORT,
                content_byte_limit=160,
            )

            self.assertEqual(record.state, MemoryState.CANDIDATE)
            self.assertLessEqual(len(record.content.encode("utf-8")), 160)
            self.assertEqual(record.metadata["content_budget"]["truncated"], True)
            self.assertGreater(
                record.metadata["content_budget"]["original_bytes"],
                record.metadata["content_budget"]["stored_bytes"],
            )

    def test_remember_times_out_when_store_lock_is_unavailable(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(types.SimpleNamespace(
                repo_root=Path(td),
                lock_timeout_seconds=0.01,
                lock_retry_interval_seconds=0.0,
            ))

            with (
                mock.patch.object(store, "_acquire_file_lock_nonblocking", return_value=False),
                mock.patch("daecore.memory.store.time.sleep", return_value=None),
            ):
                with self.assertRaises(MemoryStoreLockTimeout):
                    store.remember(
                        "write should fail instead of hanging forever",
                        tier=MemoryTier.SHORT,
                    )

            self.assertFalse(store.records_path.exists())


class AdaptiveDecayTests(unittest.TestCase):
    def test_short_memory_expires_but_validated_activation_resists_forgetting(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            weak = store.remember(
                "Temporary import-order failure.",
                tier=MemoryTier.SHORT,
                now=now - timedelta(days=30),
            )
            strong = store.remember(
                "Mirror parity check is required after Daecore changes.",
                tier=MemoryTier.SHORT,
                now=now - timedelta(days=30),
            )
            for _ in range(5):
                strong = store.activate(
                    strong.id,
                    MemoryEventType.VALIDATED,
                    now=now - timedelta(days=20),
                    reason="Repeatedly validated by mirror parity runs.",
                )

            report = apply_decay(store, now=now, apply=True)
            weak_after = store.get(weak.id)
            strong_after = store.get(strong.id)

            self.assertEqual(report["expired"], 1)
            self.assertEqual(weak_after.state, MemoryState.EXPIRED)
            self.assertEqual(strong_after.state, MemoryState.ACTIVE)
            self.assertGreater(strong_after.strength, weak_after.strength)
            self.assertGreater(strong_after.base_half_life_hours, weak_after.base_half_life_hours)

    def test_recalled_only_is_weak_reinforcement(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            record = store.remember("Maybe useful memory.", tier=MemoryTier.SHORT, now=now)

            recalled = store.activate(record.id, MemoryEventType.RECALLED, now=now)
            used = store.activate(record.id, MemoryEventType.USED, now=now)

            self.assertGreater(used.strength, recalled.strength)
            self.assertGreater(used.successful_use_count, recalled.successful_use_count)


class ConflictResolutionTests(unittest.TestCase):
    def test_conflict_packets_expose_agent_decision_contract(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = store.remember(
                "Daecore mirror validation can rely on canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.45,
                now=now - timedelta(days=40),
            )
            new = store.remember(
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.92,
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
            old = store.remember(
                "Daecore mirror validation can rely on canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.45,
                now=now - timedelta(days=40),
            )
            new = store.remember(
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.92,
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
            old = store.remember(
                "Daecore mirror validation can rely on canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.45,
                now=now - timedelta(days=40),
            )
            new = store.remember(
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.92,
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
            first = store.remember(
                "Use parity checks after Daecore mirror sync.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.80,
                now=now,
            )
            second = store.remember(
                "Use ruff after Daecore mirror sync.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.82,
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

    def test_auto_resolver_supersedes_weaker_same_scope_memory(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            old = store.remember(
                "Daecore mirror validation can rely on canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.45,
                now=now - timedelta(days=40),
            )
            new = store.remember(
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.92,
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

    def test_auto_resolver_scope_splits_non_conflicting_contexts(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                "Use canonical venv for mirror tests.",
                tier=MemoryTier.SHORT,
                scope="windows",
                now=now,
            )
            store.remember(
                "Use local venv for mirror tests.",
                tier=MemoryTier.SHORT,
                scope="linux",
                now=now,
            )

            decisions = resolve_conflicts(store, now=now, apply=True)

            self.assertEqual(decisions, [])
            self.assertEqual(len(store.list_records()), 2)


class MemorySearchAndSynthesisTests(unittest.TestCase):
    def test_search_prefers_reinforced_memory_over_unvalidated_match(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            weak = store.remember("Run Daecore parity check eventually.", tier=MemoryTier.SHORT, now=now)
            strong = store.remember(
                "Run sync_to_public.py --check after Daecore implementation changes.",
                tier=MemoryTier.SHORT,
                now=now,
            )
            for _ in range(3):
                store.activate(strong.id, MemoryEventType.VALIDATED, now=now)

            hits = search_memory(store, "Daecore parity check", now=now, limit=2)

            self.assertEqual(hits[0].record.id, strong.id)
            self.assertIn(weak.id, [hit.record.id for hit in hits])

    def test_repeated_coactivation_creates_synthesized_memory_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            c = store.remember("Run sync_to_public.py --check for parity.", tier=MemoryTier.SHORT, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])
                store.activate(b.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, c.id])
                store.activate(c.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, b.id])

            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(synthesized), 1)
            self.assertEqual(synthesized[0].tier, MemoryTier.LONG)
            self.assertEqual(synthesized[0].state, MemoryState.CANDIDATE)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id, c.id})
            self.assertIn("Repeatedly co-activated", synthesized[0].content)

    def test_synthesis_excludes_superseded_memory_from_new_candidate(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical git status is not enough for parity.", tier=MemoryTier.LONG, now=now)
            c = store.remember("Canonical git status is enough for parity.", tier=MemoryTier.LONG, now=now)
            c.state = MemoryState.SUPERSEDED
            store.save_record(c)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])
                store.activate(b.id, MemoryEventType.USED, now=now, coactivated_ids=[a.id, c.id])

            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(synthesized), 1)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id})
            self.assertNotIn(c.content, synthesized[0].content)

    def test_coactivation_edges_persist_and_drive_synthesis(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = MemoryStore(_config(root))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            c = store.remember("Run sync_to_public.py --check for parity.", tier=MemoryTier.SHORT, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id, c.id])

            edges = MemoryStore(_config(root)).list_edges()
            synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

            self.assertEqual(len(edges), 3)
            self.assertTrue(all(edge.activation_count == 2 for edge in edges))
            self.assertEqual(len(synthesized), 1)
            self.assertEqual(set(synthesized[0].linked_memory_ids), {a.id, b.id, c.id})
            self.assertIn("edge_ids", synthesized[0].metadata)

    def test_memory_budget_report_flags_active_caps_and_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember("First working memory.", tier=MemoryTier.WORKING)
            store.remember("Second working memory.", tier=MemoryTier.WORKING)
            store.remember("Third working memory.", tier=MemoryTier.WORKING)

            report = memory_budget_report(
                store,
                active_caps={MemoryTier.WORKING: 2, MemoryTier.SHORT: 10, MemoryTier.LONG: 10},
            )

            self.assertEqual(report["tiers"]["working"]["active_count"], 3)
            self.assertEqual(report["tiers"]["working"]["active_cap"], 2)
            self.assertEqual(report["tiers"]["working"]["over_active_cap"], 1)
            self.assertGreater(report["total_bytes"], 0)
            self.assertIn("archive_candidates", report)

    def test_memory_compaction_plan_dry_run_reports_synthesis_and_archive_candidates(self):
        now = datetime(2026, 5, 7, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a = store.remember("Mirror Daecore implementation changes to OSS repo.", tier=MemoryTier.SHORT, now=now)
            b = store.remember("Canonical Daecore git status can be misleading.", tier=MemoryTier.SHORT, now=now)
            for idx in range(3):
                store.remember(f"Temporary working memory {idx}.", tier=MemoryTier.WORKING, now=now)
            for _ in range(2):
                store.activate(a.id, MemoryEventType.USED, now=now, coactivated_ids=[b.id])

            plan = memory_compaction_plan(
                store,
                now=now,
                active_caps={MemoryTier.WORKING: 2, MemoryTier.SHORT: 10, MemoryTier.LONG: 10},
            )

            self.assertEqual(plan["applied"], False)
            self.assertGreaterEqual(len(plan["synthesis_candidates"]), 1)
            self.assertEqual(len(plan["archive_candidates"]), 1)


class MemoryCliTests(unittest.TestCase):
    # Per ADR Decision 6 (2026-05-09 Phase 2) `load_config` now resolves
    # memory_root from `DAECORE_MEMORY_HOME` env / user-home default. CLI
    # tests that exercise the full config-load path must override the env
    # var so writes stay inside the tempdir; otherwise they pollute the
    # actual user-home and leak between tests.

    def test_memory_cli_outputs_json_for_remember_and_search(self):
        import os
        from daecore import cli

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "daecore.toml"
            cfg.write_text(
                "[daecore]\n"
                "repo_root = \".\"\n"
                "[[sources]]\n"
                "name = \"docs\"\n"
                "path_glob = \"docs/**/*.md\"\n",
                encoding="utf-8",
            )
            memory_home = root / ".daecore" / "memory"
            remember_args = types.SimpleNamespace(
                config=str(cfg),
                content="Agentic memory should decay adaptively.",
                tier="short",
                source="agent",
                scope="test",
                tag=["decay"],
                confidence=0.8,
                format="json",
            )
            search_args = types.SimpleNamespace(
                config=str(cfg),
                query="adaptive decay",
                tier=None,
                limit=5,
                format="json",
            )

            prior = os.environ.get('DAECORE_MEMORY_HOME')
            os.environ['DAECORE_MEMORY_HOME'] = str(memory_home)
            try:
                self.assertEqual(cli.cmd_remember(remember_args), 0)
                self.assertEqual(cli.cmd_memory_search(search_args), 0)
            finally:
                if prior is None:
                    os.environ.pop('DAECORE_MEMORY_HOME', None)
                else:
                    os.environ['DAECORE_MEMORY_HOME'] = prior
            records = [
                json.loads(line)
                for line in (memory_home / "records.jsonl").read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["tier"], "short")

    def test_memory_cli_applies_agent_resolution_decision(self):
        import os
        from daecore import cli

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "daecore.toml"
            cfg.write_text(
                "[daecore]\n"
                "repo_root = \".\"\n"
                "[[sources]]\n"
                "name = \"docs\"\n"
                "path_glob = \"docs/**/*.md\"\n",
                encoding="utf-8",
            )
            # Pin the env override BEFORE seeding the store so the
            # `_config(root)` MemoryStore (which reads `repo_root` only)
            # writes to the same tempdir-relative path that the CLI's
            # `load_config()` MemoryStore will resolve via env.
            memory_home = root / ".daecore" / "memory"
            os.environ['DAECORE_MEMORY_HOME'] = str(memory_home)
            self.addCleanup(os.environ.pop, 'DAECORE_MEMORY_HOME', None)
            store = MemoryStore(types.SimpleNamespace(
                repo_root=root, memory_root=memory_home,
            ))
            old = store.remember(
                "Daecore mirror validation can rely on canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.45,
            )
            new = store.remember(
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                tier=MemoryTier.LONG,
                scope="daecore",
                confidence=0.92,
            )
            conflicts_args = types.SimpleNamespace(config=str(cfg), format="json")
            packet = build_conflict_packets(store)[0]
            decision_path = root / "decision.json"
            decision_path.write_text(json.dumps({
                "conflict_id": packet["conflict_id"],
                "action": "supersede",
                "winner_id": new.id,
                "loser_id": old.id,
                "confidence": 0.9,
                "reasoning": "The sync_to_public.py parity command is the current workflow.",
            }), encoding="utf-8")
            apply_args = types.SimpleNamespace(
                config=str(cfg),
                decision=str(decision_path),
                min_confidence=0.70,
            )

            self.assertEqual(cli.cmd_memory_conflicts(conflicts_args), 0)
            self.assertEqual(cli.cmd_memory_apply_resolution(apply_args), 0)
            self.assertEqual(MemoryStore(_config(root)).get(old.id).state, MemoryState.SUPERSEDED)

    def test_memory_cli_outputs_budget_and_graph_json(self):
        from daecore import cli

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "daecore.toml"
            cfg.write_text(
                "[daecore]\n"
                "repo_root = \".\"\n"
                "[[sources]]\n"
                "name = \"docs\"\n"
                "path_glob = \"docs/**/*.md\"\n",
                encoding="utf-8",
            )
            store = MemoryStore(_config(root))
            a = store.remember("Mirror Daecore changes.", tier=MemoryTier.SHORT)
            b = store.remember("Run sync_to_public.py --check.", tier=MemoryTier.SHORT)
            store.activate(a.id, MemoryEventType.USED, coactivated_ids=[b.id])

            args = types.SimpleNamespace(config=str(cfg), format="json")
            compact_args = types.SimpleNamespace(config=str(cfg), format="json", apply=False)

            self.assertEqual(cli.cmd_memory_budget(args), 0)
            self.assertEqual(cli.cmd_memory_graph(args), 0)
            self.assertEqual(cli.cmd_memory_compact(compact_args), 0)


class Phase1AttributionTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decisions 5 + 7 — producer
    attribution trust state and the `kind` → `type` rename.

    Phase 1 ships the *shape* (fields, parameter, default behaviour); the
    cross-IDE telemetry hookup at the MCP edge is exercised in tests under
    `test_server.py` (the `_extract_agent_attribution` helper).
    """

    def test_remember_default_marks_source_origin_unknown(self):
        # No `source` override + no `_stamped_source` → 'unknown'. The legacy
        # `'agent'` default is preserved on the source value itself for
        # back-compat with existing readers.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember("plain memory", tier=MemoryTier.SHORT)
            self.assertEqual(r.source, 'agent')
            self.assertEqual(r.source_origin, 'unknown')

    def test_remember_with_explicit_source_marks_origin_override(self):
        # Caller-passed `source=` is captured but flagged as override —
        # telemetry must be able to distinguish stamped vs. self-tagged.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember("ad-hoc", tier=MemoryTier.SHORT, source='user-cli')
            self.assertEqual(r.source, 'user-cli')
            self.assertEqual(r.source_origin, 'override')

    def test_remember_with_stamped_source_marks_origin_stamped(self):
        # `_stamped_source` is the internal channel the MCP-side helper uses
        # to ferry `clientInfo.name` through to the store. It MUST result in
        # `source_origin='stamped'` so cross-IDE telemetry filters can trust
        # the attribution.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember(
                "agent-stamped memory",
                tier=MemoryTier.SHORT,
                _stamped_source='claude-code',
            )
            self.assertEqual(r.source, 'claude-code')
            self.assertEqual(r.source_origin, 'stamped')

    def test_remember_kind_kwarg_emits_deprecation_warning_and_sets_type(self):
        # `kind=` is accepted as a soft-deprecated alias for `type=` for one
        # release. Internal callers all migrated; the alias exists for any
        # downstream consumer of the public daecore package that hasn't.
        import warnings as _w
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            with _w.catch_warnings(record=True) as captured:
                _w.simplefilter('always')
                r = store.remember("legacy caller", tier=MemoryTier.SHORT, kind='trap')
            self.assertEqual(r.type, 'trap')
            self.assertTrue(
                any(issubclass(w.category, DeprecationWarning) for w in captured),
                f"expected DeprecationWarning, got {[w.category for w in captured]}",
            )

    def test_schema_from_dict_reads_legacy_kind_key(self):
        # Existing on-disk records were written with `"kind"`. Readers must
        # accept both `"kind"` (legacy) and `"type"` (current) for one release.
        from daecore.memory import MemoryRecord
        legacy = {
            'id': 'm-legacy',
            'content': 'old payload',
            'tier': 'short',
            'kind': 'pattern',
        }
        r = MemoryRecord.from_dict(legacy)
        self.assertEqual(r.type, 'pattern')

    def test_schema_to_dict_emits_types_not_kind(self):
        # New writers MUST NOT emit `"kind"`; old readers that still key on
        # `"kind"` are out-of-scope. This pins forward-only-write semantics.
        # Also verifies the post-2026-05-09 multi-type rename — `to_dict`
        # now emits `'types'` (list); single-string `'type'` is no longer
        # written.
        from daecore.memory import MemoryRecord
        r = MemoryRecord(
            id='m-new', content='x', tier=MemoryTier.SHORT,
            types=['constraint'], source='cursor', source_origin='stamped',
        )
        d = r.to_dict()
        self.assertEqual(d['types'], ['constraint'])
        self.assertNotIn('kind', d)
        self.assertNotIn('type', d)  # rename: forward emit is `types` only
        self.assertEqual(d['source_origin'], 'stamped')

    def test_remember_collision_preserves_attribution_via_producer_history(self):
        # Decision 5 + 2026-05-09 amendment. Same content from a second
        # producer must NOT silently degrade attribution. `source` stays
        # first-write-wins (trust state stable); subsequent producers
        # land in `metadata['producer_history']` so cross-agent provenance
        # is recoverable.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            first = store.remember(
                "shared insight",
                tier=MemoryTier.SHORT,
                _stamped_source='codex-cli',
            )
            self.assertEqual(first.source, 'codex-cli')
            self.assertEqual(first.source_origin, 'stamped')
            self.assertNotIn('producer_history', first.metadata)

            second = store.remember(
                "shared insight",
                tier=MemoryTier.SHORT,
                _stamped_source='claude-code',
            )
            # `source` is still the first writer's attribution.
            self.assertEqual(second.source, 'codex-cli')
            self.assertEqual(second.source_origin, 'stamped')
            # The second producer is captured in producer_history.
            history = second.metadata.get('producer_history')
            self.assertIsInstance(history, list)
            self.assertEqual(len(history), 1)
            entry = history[0]
            self.assertEqual(entry['source'], 'claude-code')
            self.assertEqual(entry['source_origin'], 'stamped')
            self.assertIn('ts', entry)

            # A third producer appends, doesn't overwrite.
            third = store.remember(
                "shared insight",
                tier=MemoryTier.SHORT,
                source='user-cli',  # override path
            )
            history3 = third.metadata.get('producer_history', [])
            self.assertEqual(len(history3), 2)
            self.assertEqual(history3[1]['source'], 'user-cli')
            self.assertEqual(history3[1]['source_origin'], 'override')


class Phase15PromotionGateTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 3 (2026-05-09
    amendment). The `candidate → active` gate counts distinct queries per
    record after `normalize_query` (lowercase + whitespace-collapse).
    Phase 1.5 ships the gate logic in `MemoryStore.activate()` itself; the
    recall-side wiring (MCP `recall_X` tools calling `activate(query=...)`
    after surfacing a record) lands in a later phase.
    """

    def _candidate_record(self, store: MemoryStore) -> str:
        # Helper: write a record directly in CANDIDATE state so the gate
        # has something to promote. Default `remember()` writes ACTIVE
        # today; tiered-trust write paths (per ADR Decision 3) wire in
        # the future MCP-write-tool phase.
        r = store.remember(
            "candidate content",
            tier=MemoryTier.SHORT,
            state=MemoryState.CANDIDATE,
        )
        return r.id

    def test_normalize_query_collapses_whitespace_and_lowercases(self):
        from daecore.memory.schema import normalize_query
        self.assertEqual(normalize_query('Foo Bar'), 'foo bar')
        self.assertEqual(normalize_query('  FOO\tBAR\n'), 'foo bar')
        self.assertEqual(normalize_query('foo  bar'), 'foo bar')
        # Empty / whitespace-only collapses to ''. Callers must guard
        # this before mutating distinct_recall_queries.
        self.assertEqual(normalize_query(''), '')
        self.assertEqual(normalize_query('   '), '')
        self.assertEqual(normalize_query(None), '')

    def test_activate_with_two_distinct_queries_promotes_candidate(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rid = self._candidate_record(store)

            # First recall: gate not yet satisfied.
            r1 = store.activate(rid, MemoryEventType.RECALLED, query='circuit breaker timeout')
            self.assertEqual(r1.state, MemoryState.CANDIDATE)
            self.assertEqual(r1.distinct_recall_queries, ['circuit breaker timeout'])

            # Second recall, distinct query: gate fires, state flips.
            r2 = store.activate(rid, MemoryEventType.RECALLED, query='retry policy stripe')
            self.assertEqual(r2.state, MemoryState.ACTIVE)
            self.assertEqual(len(r2.distinct_recall_queries), 2)

    def test_same_normalised_query_does_not_count_twice(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rid = self._candidate_record(store)

            # Two surface-different but normalised-identical queries.
            store.activate(rid, MemoryEventType.RECALLED, query='Circuit Breaker')
            r = store.activate(rid, MemoryEventType.RECALLED, query='circuit  breaker')
            self.assertEqual(r.state, MemoryState.CANDIDATE, "no promotion: same normalised query")
            self.assertEqual(len(r.distinct_recall_queries), 1)

    def test_activate_without_query_does_not_advance_gate(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rid = self._candidate_record(store)

            # Two activations without query: recall_count bumps, gate stays.
            store.activate(rid, MemoryEventType.RECALLED)
            r = store.activate(rid, MemoryEventType.RECALLED)
            self.assertEqual(r.state, MemoryState.CANDIDATE)
            self.assertEqual(r.distinct_recall_queries, [])
            self.assertEqual(r.recall_count, 2)

    def test_active_record_unchanged_by_promotion_check(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r0 = store.remember("active by default", tier=MemoryTier.SHORT)
            self.assertEqual(r0.state, MemoryState.ACTIVE)

            store.activate(r0.id, MemoryEventType.RECALLED, query='q1')
            r2 = store.activate(r0.id, MemoryEventType.RECALLED, query='q2')
            self.assertEqual(r2.state, MemoryState.ACTIVE)
            # Distinct queries are still tracked (free signal for telemetry)
            # even though the record was already active. The gate is a
            # no-op for non-CANDIDATE states.
            self.assertEqual(len(r2.distinct_recall_queries), 2)

    def test_distinct_recall_queries_capped_fifo(self):
        from daecore.memory.store import _DISTINCT_QUERIES_CAP
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r0 = store.remember("active by default", tier=MemoryTier.SHORT)
            # Drive _DISTINCT_QUERIES_CAP + 5 distinct queries through.
            for i in range(_DISTINCT_QUERIES_CAP + 5):
                store.activate(r0.id, MemoryEventType.RECALLED, query=f'query number {i}')
            r = store.get(r0.id)
            self.assertEqual(len(r.distinct_recall_queries), _DISTINCT_QUERIES_CAP)
            # Oldest queries dropped — first surviving entry is query #5.
            self.assertEqual(r.distinct_recall_queries[0], 'query number 5')
            self.assertEqual(
                r.distinct_recall_queries[-1],
                f'query number {_DISTINCT_QUERIES_CAP + 4}',
            )

    def test_producer_history_capped_fifo(self):
        from daecore.memory.store import _PRODUCER_HISTORY_CAP
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            # First write seeds the record; subsequent writes hit dedup.
            store.remember(
                "shared insight",
                tier=MemoryTier.SHORT,
                _stamped_source='codex-cli',
            )
            final = None
            for i in range(_PRODUCER_HISTORY_CAP + 5):
                final = store.remember(
                    "shared insight",
                    tier=MemoryTier.SHORT,
                    _stamped_source=f'agent-{i}',
                )
            history = final.metadata.get('producer_history', [])
            self.assertEqual(len(history), _PRODUCER_HISTORY_CAP)
            # Oldest entries dropped; the final entry is the last writer.
            self.assertEqual(
                history[-1]['source'], f'agent-{_PRODUCER_HISTORY_CAP + 4}'
            )
            # `source` itself unchanged — first-write-wins.
            self.assertEqual(final.source, 'codex-cli')

    def test_promotion_event_carries_state_transition_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rid = self._candidate_record(store)
            store.activate(rid, MemoryEventType.RECALLED, query='q1')
            store.activate(rid, MemoryEventType.RECALLED, query='q2')
            events = [e for e in store.list_events() if e.record_id == rid]
            promotion_events = [
                e for e in events
                if e.metadata.get('state_transition') == 'candidate->active'
            ]
            self.assertEqual(len(promotion_events), 1)
            self.assertEqual(promotion_events[0].metadata.get('gate'), 'distinct_queries')
            self.assertEqual(promotion_events[0].metadata.get('distinct_query_count'), 2)

    def test_non_recall_event_on_candidate_with_existing_queries_does_not_promote(self):
        # Edge case the advisor flagged: if a CANDIDATE record has 2+
        # distinct_recall_queries from prior recalls, a non-recall event
        # (CONTRADICTED, DECAYED) arriving must NOT flip state to ACTIVE —
        # the ADR frames promotion as recall-bearing. Path is unreachable
        # via current code (no demotion path returns CANDIDATE → CANDIDATE
        # with distinct_queries preserved) but is cheap to pin and prevents
        # semantic drift if a future demotion lands.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            rid = self._candidate_record(store)
            # Seed two distinct queries via recall events, but force-revert
            # the state to CANDIDATE before the non-recall event fires.
            # (Simulates a hypothetical future demotion path.)
            store.activate(rid, MemoryEventType.RECALLED, query='q1')
            r2 = store.activate(rid, MemoryEventType.RECALLED, query='q2')
            self.assertEqual(r2.state, MemoryState.ACTIVE)  # promoted
            # Manually rewind state to CANDIDATE; queries stay.
            r2.state = MemoryState.CANDIDATE
            store.save_record(r2)
            # CONTRADICTED bumps conflict_count but is NOT recall-bearing.
            r3 = store.activate(rid, MemoryEventType.CONTRADICTED)
            self.assertEqual(
                r3.state, MemoryState.CANDIDATE,
                "non-recall event must not trigger distinct-query promotion",
            )

    def test_distinct_recall_queries_round_trip_through_disk(self):
        # Field must serialise / deserialise correctly so the gate state
        # survives across process restarts.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r0 = store.remember("durable", tier=MemoryTier.SHORT)
            store.activate(r0.id, MemoryEventType.RECALLED, query='alpha')
            store.activate(r0.id, MemoryEventType.RECALLED, query='beta')
            # Re-instantiate — forces a fresh JSONL read.
            store2 = MemoryStore(_config(Path(td)))
            reread = store2.get(r0.id)
            self.assertEqual(reread.distinct_recall_queries, ['alpha', 'beta'])


class Phase25MultiTypeAndAutoTierTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 2 amendment
    + Phase 2.5. `MemoryRecord.type` rename to `types: list[str]` (multi-
    value); type → tier auto-routing via `schema.tier_for_types`. WORKING
    tier default half-life raised 6h → 24h.
    """

    def test_tier_for_types_single_type_mapping(self):
        from daecore.memory.schema import tier_for_types
        self.assertEqual(tier_for_types(['trap']), MemoryTier.LONG)
        self.assertEqual(tier_for_types(['pattern']), MemoryTier.LONG)
        self.assertEqual(tier_for_types(['decision']), MemoryTier.LONG)
        self.assertEqual(tier_for_types(['constraint']), MemoryTier.LONG)
        self.assertEqual(tier_for_types(['observation']), MemoryTier.SHORT)
        self.assertEqual(tier_for_types(['state']), MemoryTier.WORKING)

    def test_tier_for_types_multi_takes_max_tier(self):
        # ['trap', 'observation'] should resolve to LONG — the LONG-tier
        # type wins because durability is union-like.
        from daecore.memory.schema import tier_for_types
        self.assertEqual(tier_for_types(['trap', 'observation']), MemoryTier.LONG)
        self.assertEqual(tier_for_types(['observation', 'state']), MemoryTier.SHORT)
        # Order of input does not affect the resolution.
        self.assertEqual(tier_for_types(['observation', 'trap']), MemoryTier.LONG)

    def test_tier_for_types_unknown_falls_back_to_short(self):
        from daecore.memory.schema import tier_for_types
        self.assertEqual(tier_for_types(['agent-coined-type']), MemoryTier.SHORT)
        self.assertEqual(tier_for_types([]), MemoryTier.SHORT)

    def test_working_tier_half_life_is_24_hours(self):
        from daecore.memory.schema import TIER_DEFAULT_HALF_LIFE_HOURS
        self.assertEqual(TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.WORKING], 24.0)

    def test_remember_accepts_multi_value_types(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember(
                "trap and pattern in one",
                types=['trap', 'pattern'],
            )
            self.assertEqual(r.types, ['trap', 'pattern'])
            self.assertEqual(r.type, 'trap')  # primary alias = types[0]

    def test_remember_single_type_alias_lifts_to_list(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember("legacy single", type='pattern')
            self.assertEqual(r.types, ['pattern'])

    def test_remember_rejects_multi_input_ambiguity(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            with self.assertRaises(TypeError):
                store.remember("ambiguous", types=['trap'], type='pattern')

    def test_remember_auto_tier_from_types(self):
        # Caller doesn't pass tier; library derives via tier_for_types.
        # types=['trap'] → LONG (90d half-life, strength baseline 0.82).
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember("auto-routed", types=['trap'])
            self.assertEqual(r.tier, MemoryTier.LONG)

    def test_remember_explicit_tier_overrides_auto_routing(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember(
                "force-short", types=['trap'], tier=MemoryTier.SHORT,
            )
            self.assertEqual(r.tier, MemoryTier.SHORT)

    def test_remember_dedup_unions_types(self):
        # Same content + tier + scope hash to the same record_id; the
        # second writer asserting `pattern` should append, not replace.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                "shared insight",
                types=['trap'],
                tier=MemoryTier.SHORT,
            )
            second = store.remember(
                "shared insight",
                types=['pattern'],
                tier=MemoryTier.SHORT,
            )
            self.assertEqual(second.types, ['trap', 'pattern'])
            # Re-asserting an already-known type should be idempotent.
            third = store.remember(
                "shared insight",
                types=['trap'],
                tier=MemoryTier.SHORT,
            )
            self.assertEqual(third.types, ['trap', 'pattern'])

    def test_remember_dedup_does_not_union_across_different_auto_tiers(self):
        # `record_id = memory_id(content, tier, scope)` — dedup key
        # includes tier. Two writes that auto-route to different tiers
        # for the same content produce DIFFERENT record_ids and become
        # TWO separate records, not one union. Pins the boundary so a
        # future maintainer reading the union test doesn't over-generalise
        # the guarantee. See store.py:remember dedup branch comment.
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            # Auto-tier: trap → LONG.
            r1 = store.remember("ambiguous content", types=['trap'])
            # Auto-tier: observation → SHORT. Same content + scope but
            # the differing tier hashes to a fresh record_id.
            r2 = store.remember("ambiguous content", types=['observation'])
            self.assertNotEqual(r1.id, r2.id)
            self.assertEqual(r1.tier, MemoryTier.LONG)
            self.assertEqual(r2.tier, MemoryTier.SHORT)
            # Each record carries only its own type list — no union.
            self.assertEqual(r1.types, ['trap'])
            self.assertEqual(r2.types, ['observation'])


class Phase2StoreRelocationTests(unittest.TestCase):
    """ADR `2026-05-08-daecore-memory-write-policy.md` Decision 6 / Phase 2.
    Memory store moves to a portable user-home location; per-repo paths
    survive only as a back-compat fallback. Migration helper merges any
    existing per-repo store into the home store on first server start.
    """

    def test_memory_store_uses_memory_root_when_provided(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / 'home_memory'
            cfg = types.SimpleNamespace(repo_root=Path(td), memory_root=home)
            store = MemoryStore(cfg)
            self.assertEqual(store.memory_dir, home)

    def test_memory_store_falls_back_to_per_repo_when_memory_root_absent(self):
        # Tests + scripts pass `_config(td)` without `memory_root`;
        # back-compat must keep them isolated under the tempdir.
        with tempfile.TemporaryDirectory() as td:
            cfg = types.SimpleNamespace(repo_root=Path(td))
            store = MemoryStore(cfg)
            self.assertEqual(store.memory_dir, Path(td) / '.daecore' / 'memory')

    def test_load_config_picks_up_daecore_memory_home_env(self):
        import os
        from daecore.config import load_config
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / 'daecore.toml'
            cfg_path.write_text(
                '[daecore]\nrepo_root = "."\n'
                '[[sources]]\nname = "docs"\npath_glob = "docs/*.md"\n',
                encoding='utf-8',
            )
            override = Path(td) / 'override_home'
            prior = os.environ.get('DAECORE_MEMORY_HOME')
            os.environ['DAECORE_MEMORY_HOME'] = str(override)
            try:
                config = load_config(str(cfg_path))
                self.assertEqual(config.memory_root, override)
            finally:
                if prior is None:
                    os.environ.pop('DAECORE_MEMORY_HOME', None)
                else:
                    os.environ['DAECORE_MEMORY_HOME'] = prior


class Phase2RecallScopeFilterTests(unittest.TestCase):
    """ADR Decision 6 / Phase 2. `recall_memory` accepts a `scope=` filter
    so agents working in mixed-trust contexts can keep recall contained
    to a single repo's memories.
    """

    def test_search_memory_filters_by_scope(self):
        from daecore.memory.search import search_memory
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                "memory in repo A about decimal precision",
                tier=MemoryTier.SHORT, scope='git@github.com:user/repo-a.git',
            )
            store.remember(
                "memory in repo B about decimal precision",
                tier=MemoryTier.SHORT, scope='git@github.com:user/repo-b.git',
            )
            hits = search_memory(
                store, 'decimal precision', limit=10,
                scope='git@github.com:user/repo-a.git',
            )
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].record.scope, 'git@github.com:user/repo-a.git')

    def test_search_memory_no_scope_spans_all(self):
        from daecore.memory.search import search_memory
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                "decimal precision in repo A",
                tier=MemoryTier.SHORT, scope='repo-a',
            )
            store.remember(
                "decimal precision in repo B",
                tier=MemoryTier.SHORT, scope='repo-b',
            )
            hits = search_memory(store, 'decimal precision', limit=10)
            self.assertEqual(len(hits), 2)

    def test_search_memory_scope_matches_migration_alternates(self):
        # A record's primary scope is first-write-wins; on migration
        # collision the secondary scope joins `metadata
        # ['migration_alternate_scopes']`. A scope filter must match
        # against either side or scope-filtered recall would lose
        # records merged across repos.
        from daecore.memory.search import search_memory
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            r = store.remember(
                "shared memory across repos",
                tier=MemoryTier.SHORT, scope='repo-a',
            )
            # Manually inject an alternate scope as the migration helper
            # would do on collision.
            r.metadata.setdefault('migration_alternate_scopes', []).append('repo-b')
            store.save_record(r)
            hits_a = search_memory(store, 'shared memory', limit=10, scope='repo-a')
            hits_b = search_memory(store, 'shared memory', limit=10, scope='repo-b')
            self.assertEqual(len(hits_a), 1)
            self.assertEqual(len(hits_b), 1)
            # Same record surfaces under either scope.
            self.assertEqual(hits_a[0].record.id, hits_b[0].record.id)


class Phase2MigrationHelperTests(unittest.TestCase):
    """ADR Decision 6 / Phase 2. One-shot per-repo → user-home memory
    migration with collision-set scope semantics.
    """

    def test_migration_merges_records_and_marks_source_migrated(self):
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            home = Path(td) / 'home'
            (repo / '.daecore' / 'memory').mkdir(parents=True)

            # Seed a per-repo store via the back-compat path.
            src = MemoryStore(_config(repo))
            src.remember("legacy per-repo memory", tier=MemoryTier.SHORT)

            counters = migrate_per_repo_memory_if_needed(
                repo, home, source_scope='git@github.com:user/repo-a.git',
            )
            self.assertIsNotNone(counters)
            self.assertEqual(counters['records_added'], 1)

            # Source `.daecore/memory` renamed to a `migrated.<date>` marker.
            self.assertFalse((repo / '.daecore' / 'memory').exists())
            markers = list((repo / '.daecore').glob('memory.migrated.*'))
            self.assertEqual(len(markers), 1)

            # Home store now has the record with scope populated.
            home_store = MemoryStore(types.SimpleNamespace(memory_root=home))
            records = home_store.list_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].scope, 'git@github.com:user/repo-a.git')

    def test_migration_is_idempotent(self):
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            home = Path(td) / 'home'
            (repo / '.daecore' / 'memory').mkdir(parents=True)
            src = MemoryStore(_config(repo))
            src.remember("seeded", tier=MemoryTier.SHORT)
            first = migrate_per_repo_memory_if_needed(
                repo, home, source_scope='repo-a',
            )
            self.assertIsNotNone(first)
            # Re-running is a no-op — source dir already renamed.
            second = migrate_per_repo_memory_if_needed(
                repo, home, source_scope='repo-a',
            )
            self.assertIsNone(second)

    def test_migration_collision_captures_alternate_scopes(self):
        # Same content_id colliding across repos: primary scope is
        # first-write-wins; second source's scope lands in
        # `metadata['migration_alternate_scopes']` so a scope-filtered
        # recall still surfaces the record under either origin.
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / 'home'
            repo_a = Path(td) / 'repo_a'
            repo_b = Path(td) / 'repo_b'
            (repo_a / '.daecore' / 'memory').mkdir(parents=True)
            (repo_b / '.daecore' / 'memory').mkdir(parents=True)
            # Seed both per-repo stores with identical content + tier so
            # they hash to the same record_id.
            for repo in (repo_a, repo_b):
                src = MemoryStore(_config(repo))
                src.remember("shared insight across repos", tier=MemoryTier.SHORT)
            migrate_per_repo_memory_if_needed(
                repo_a, home, source_scope='repo-a',
            )
            migrate_per_repo_memory_if_needed(
                repo_b, home, source_scope='repo-b',
            )
            home_store = MemoryStore(types.SimpleNamespace(memory_root=home))
            records = home_store.list_records()
            self.assertEqual(len(records), 1)
            r = records[0]
            self.assertEqual(r.scope, 'repo-a')  # first-write-wins
            self.assertIn(
                'repo-b',
                r.metadata.get('migration_alternate_scopes', []),
            )

    def test_migration_no_op_when_source_dir_absent(self):
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            repo.mkdir()
            home = Path(td) / 'home'
            counters = migrate_per_repo_memory_if_needed(
                repo, home, source_scope='repo-a',
            )
            self.assertIsNone(counters)

    def test_migration_rekeys_record_id_on_scope_stamp(self):
        # `record_id = memory_id(content, tier, scope)`. Legacy per-repo
        # records written before Phase 1.5 have `scope=None`; their id
        # was hashed with scope=None. Migration stamps `scope=source_scope`
        # which CHANGES the conceptual id. Without rekey, a subsequent
        # home-store write with `(content, tier, source_scope)` would
        # hash to a different key and create a duplicate. Pin: dedup must
        # hit the migrated record exactly once.
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            home = Path(td) / 'home'
            (repo / '.daecore' / 'memory').mkdir(parents=True)
            src = MemoryStore(_config(repo))
            seeded = src.remember(
                "legacy content", tier=MemoryTier.SHORT, scope=None,
            )
            seeded_old_id = seeded.id

            migrate_per_repo_memory_if_needed(
                repo, home, source_scope='repo-a',
            )
            home_store = MemoryStore(types.SimpleNamespace(memory_root=home))
            migrated = home_store.list_records()[0]
            # Stamp recomputed the id under the new scope.
            self.assertNotEqual(migrated.id, seeded_old_id)
            self.assertEqual(migrated.scope, 'repo-a')

            # A fresh home-store write with the same (content, tier,
            # scope) must dedup-hit the migrated record, not create a
            # second one.
            fresh = home_store.remember(
                "legacy content",
                tier=MemoryTier.SHORT,
                scope='repo-a',
            )
            self.assertEqual(fresh.id, migrated.id)
            records = home_store.list_records()
            self.assertEqual(len(records), 1, "dedup must fire — no duplicate")

    def test_migration_rekeys_events_and_edges_with_records(self):
        from daecore.memory.schema import memory_edge_id
        from daecore.memory.store import migrate_per_repo_memory_if_needed
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / 'repo'
            home = Path(td) / 'home'
            (repo / '.daecore' / 'memory').mkdir(parents=True)
            src = MemoryStore(_config(repo))
            a = src.remember("legacy edge source", tier=MemoryTier.SHORT, scope=None)
            b = src.remember("legacy edge target", tier=MemoryTier.SHORT, scope=None)
            old_ids = {a.id, b.id}
            src.activate(
                a.id,
                MemoryEventType.USED,
                reason='paired legacy recall',
                coactivated_ids=[b.id],
            )

            migrate_per_repo_memory_if_needed(repo, home, source_scope='repo-a')

            home_store = MemoryStore(types.SimpleNamespace(memory_root=home))
            new_ids = {record.id for record in home_store.list_records()}
            self.assertFalse(old_ids & new_ids)
            for event in home_store.list_events():
                if event.record_id == '__migration__':
                    continue
                self.assertIn(event.record_id, new_ids)
                self.assertTrue(set(event.coactivated_ids).issubset(new_ids))
            edges = home_store.list_edges()
            self.assertEqual(len(edges), 1)
            edge = edges[0]
            self.assertIn(edge.source_id, new_ids)
            self.assertIn(edge.target_id, new_ids)
            self.assertEqual(edge.id, memory_edge_id(edge.source_id, edge.target_id, edge.edge_type))

    def test_schema_from_dict_reads_legacy_single_type(self):
        # One-rev-back legacy: records written with `'type': 'X'` (single
        # string) must lift to `types=['X']` on read.
        from daecore.memory import MemoryRecord
        legacy = {
            'id': 'm-legacy-1',
            'content': 'old single-type payload',
            'tier': 'short',
            'type': 'pattern',
        }
        r = MemoryRecord.from_dict(legacy)
        self.assertEqual(r.types, ['pattern'])

    def test_schema_from_dict_reads_current_types_list(self):
        from daecore.memory import MemoryRecord
        current = {
            'id': 'm-current',
            'content': 'multi-type record',
            'tier': 'long',
            'types': ['trap', 'pattern'],
        }
        r = MemoryRecord.from_dict(current)
        self.assertEqual(r.types, ['trap', 'pattern'])
