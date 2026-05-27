"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

from daecore.memory import (
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryTier,
    build_conflict_packets,
)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)

class MemoryCliTests(unittest.TestCase):
    # Per ADR Decision 6 (2026-05-09), `load_config` now resolves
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
                "[security]\n"
                "encrypt_at_rest = false\n"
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
                "[security]\n"
                "encrypt_at_rest = false\n"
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
