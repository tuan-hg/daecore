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


def _reclassify_args(tmp_path, monkeypatch):
    """Minimal plaintext-store config + isolated memory home; returns CLI args."""
    cfg = tmp_path / "daecore.toml"
    cfg.write_text(
        "[daecore]\nrepo_root = \".\"\n[security]\nencrypt_at_rest = false\n"
        "[[sources]]\nname = \"docs\"\npath_glob = \"docs/**/*.md\"\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(tmp_path / "mem"))
    return types.SimpleNamespace(config=str(cfg), dry_run=False, all_workspaces=False)


def _seed_posterior_less(args, *, record_id, declared, workspace_id=None):
    """Seed a legacy posterior-less record (declared type, no classifier stamp)."""
    from daecore.cli.common import _load_config
    from daecore.memory.schema import MemoryRecord

    store = MemoryStore(_load_config(args))
    store.save_record(MemoryRecord(
        id=record_id,
        content="We chose Postgres over DynamoDB for the ledger.",
        tier=MemoryTier.LONG,
        types=[declared],
        content_type=declared,
        workspace_id=workspace_id,
    ))


def test_cmd_reclassify_restamps_posterior_less_records(tmp_path, monkeypatch):
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.inference.comprehension_classifier import FacetStamps

    args = _reclassify_args(tmp_path, monkeypatch)
    # The seeded record carries no workspace_id; only an --all run reaches it
    # (a scoped run resolves the cwd to a real workspace_id, never None).
    args.all_workspaces = True
    _seed_posterior_less(args, record_id="mem_legacy_decision", declared="decision")

    def _fake_classify(_content):
        posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
        posteriors["constraint"] = 0.91
        return FacetStamps(
            content_types=("constraint",), posteriors=posteriors,
            classifier_version="tclf", tau_version="ttau",
        )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: types.SimpleNamespace(classify=_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0
    # All-records mode re-stamps every in-scope record on every run, not just
    # posterior-less ones -- but re-stamping is idempotent IN EFFECT: the same
    # content through the same classifier reproduces the same stamps, so a
    # second run leaves these fields exactly where the first run left them.
    assert cli.cmd_reclassify(args) == 0

    rec = MemoryStore(_load_config(args)).get("mem_legacy_decision")
    assert rec.types == ["constraint"]              # routing from the classifier
    assert rec.content_type == "constraint"
    assert rec.declared_types == ["decision"]  # prior declared type → provenance
    assert rec.facet_posteriors is not None    # INV-2: posterior-backed
    assert rec.classifier_version == "tclf"


def test_cmd_reclassify_dry_run_does_not_mutate(tmp_path, monkeypatch):
    from daecore import cli
    from daecore.cli.common import _load_config

    args = _reclassify_args(tmp_path, monkeypatch)
    args.dry_run = True
    args.all_workspaces = True
    _seed_posterior_less(args, record_id="mem_legacy_obs", declared="decision")

    assert cli.cmd_reclassify(args) == 0

    rec = MemoryStore(_load_config(args)).get("mem_legacy_obs")
    assert rec.facet_posteriors is None       # unchanged
    assert rec.types == ["decision"]          # unchanged


def test_cmd_reclassify_scoped_filters_by_workspace(tmp_path, monkeypatch):
    """A bare run (no ``--all``) re-stamps only the records attributed to the
    cwd-resolved workspace; a record from another workspace is left alone."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.inference.comprehension_classifier import FacetStamps

    args = _reclassify_args(tmp_path, monkeypatch)
    _seed_posterior_less(
        args, record_id="mem_in_scope", declared="decision", workspace_id="ws-test",
    )
    _seed_posterior_less(
        args, record_id="mem_out_of_scope", declared="decision", workspace_id="ws-other",
    )

    def _fake_classify(_content):
        posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
        posteriors["constraint"] = 0.91
        return FacetStamps(
            content_types=("constraint",), posteriors=posteriors,
            classifier_version="tclf", tau_version="ttau",
        )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: types.SimpleNamespace(classify=_fake_classify),
    )
    # cmd_reclassify imports identify_workspace INSIDE the function body (a
    # fresh `from ... import` on every call), so patching the module
    # attribute here is what the function actually resolves at call time.
    monkeypatch.setattr(
        "daecore.workspace.identity.identify_workspace",
        lambda *a, **k: types.SimpleNamespace(workspace_id="ws-test", display_name="test-ws"),
    )

    assert cli.cmd_reclassify(args) == 0

    store = MemoryStore(_load_config(args))
    in_scope = store.get("mem_in_scope")
    out_of_scope = store.get("mem_out_of_scope")
    assert in_scope.facet_posteriors is not None
    assert in_scope.classifier_version == "tclf"
    assert out_of_scope.facet_posteriors is None     # untouched -- different workspace
    assert out_of_scope.classifier_version is None


def test_cmd_reclassify_all_restamps_every_workspace(tmp_path, monkeypatch):
    """--all reaches every workspace, including the unattributed (None) one."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.inference.comprehension_classifier import FacetStamps

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    _seed_posterior_less(args, record_id="mem_none", declared="decision", workspace_id=None)
    _seed_posterior_less(args, record_id="mem_a", declared="decision", workspace_id="ws-a")
    _seed_posterior_less(args, record_id="mem_b", declared="decision", workspace_id="ws-b")

    def _fake_classify(_content):
        posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
        posteriors["constraint"] = 0.91
        return FacetStamps(
            content_types=("constraint",), posteriors=posteriors,
            classifier_version="tclf", tau_version="ttau",
        )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: types.SimpleNamespace(classify=_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0

    store = MemoryStore(_load_config(args))
    for record_id in ("mem_none", "mem_a", "mem_b"):
        rec = store.get(record_id)
        assert rec.facet_posteriors is not None
        assert rec.classifier_version == "tclf"


def test_cmd_reclassify_preserves_empty_declared_types_for_classify_on_write(
    tmp_path, monkeypatch,
):
    """Pins the restamp_record guard: a record that was ALREADY classified
    (carries a classifier_version and posteriors from a prior stamp) keeps its
    empty declared_types on a re-stamp. A classify-on-write record legitimately
    has no declared type; if the guard were removed, this re-stamp would
    fabricate provenance by copying the inferred ``types`` into
    ``declared_types``."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.inference.comprehension_classifier import FacetStamps
    from daecore.memory.schema import MemoryRecord

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True

    store = MemoryStore(_load_config(args))
    store.save_record(MemoryRecord(
        id="mem_classify_on_write",
        content="The write path classifies before persisting.",
        tier=MemoryTier.LONG,
        types=["constraint"],
        content_type="constraint",
        facet_posteriors={"trap": 0.05, "decision": 0.05, "constraint": 0.85, "mechanism": 0.05},
        classifier_version="old-clf",
        tau_version="old-tau",
        declared_types=None,
    ))

    def _fake_classify(_content):
        posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
        posteriors["constraint"] = 0.91
        return FacetStamps(
            content_types=("constraint",), posteriors=posteriors,
            classifier_version="tclf", tau_version="ttau",
        )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: types.SimpleNamespace(classify=_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0

    rec = MemoryStore(_load_config(args)).get("mem_classify_on_write")
    assert rec.classifier_version == "tclf"   # re-stamped with the new classifier
    assert not rec.declared_types             # NOT fabricated to ["constraint"]


def test_cmd_reclassify_emits_tui_output(tmp_path, monkeypatch, capsys):
    """Operator-visibility regression guard: the prior implementation printed
    nothing until the very end, which read as a hang on a large store. The
    header and summary must appear so a long-running pass is visibly alive."""
    from daecore import cli
    from daecore.inference.comprehension_classifier import FacetStamps

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    _seed_posterior_less(args, record_id="mem_visible", declared="decision", workspace_id=None)

    def _fake_classify(_content):
        posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
        posteriors["constraint"] = 0.91
        return FacetStamps(
            content_types=("constraint",), posteriors=posteriors,
            classifier_version="tclf", tau_version="ttau",
        )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: types.SimpleNamespace(classify=_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0

    out = capsys.readouterr().out
    assert "daecore reclassify" in out
    assert "reclassified" in out


def test_cmd_reclassify_classifier_unavailable_returns_1_and_does_not_mutate(
    tmp_path, monkeypatch,
):
    """Fail path: an unavailable classifier exits 1 BEFORE backup or any
    mutation -- a reclassify can never partially re-stamp without a classifier."""
    from daecore import cli
    from daecore.cli.common import _load_config

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    _seed_posterior_less(args, record_id="mem_no_clf", declared="decision", workspace_id=None)

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: None,
    )

    assert cli.cmd_reclassify(args) == 1
    rec = MemoryStore(_load_config(args)).get("mem_no_clf")
    assert rec.facet_posteriors is None       # untouched -- no classifier, no mutation
    assert rec.classifier_version is None
