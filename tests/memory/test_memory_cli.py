"""Adaptive three-layer memory lifecycle tests."""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path

import pytest

from daecore.memory import (
    MemoryEventType,
    MemoryState,
    MemoryStore,
    MemoryTier,
    build_conflict_packets,
)


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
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

class MemoryCliTests(unittest.TestCase):
    # `load_config` resolves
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
                tag=["decay"],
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
            old = _remember_with_facet(
                store,
                "Daecore mirror validation can rely on canonical git status.",
                0.45,
                tier=MemoryTier.LONG,
            )
            new = _remember_with_facet(
                store,
                "Daecore mirror validation must use sync_to_public.py --check, not canonical git status.",
                0.92,
                tier=MemoryTier.LONG,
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
            os.environ["DAECORE_MEMORY_HOME"] = str(memory_home)
            self.addCleanup(os.environ.pop, "DAECORE_MEMORY_HOME", None)
            store = MemoryStore(_config(root))
            a = store.remember("Mirror Daecore changes.", tier=MemoryTier.SHORT)
            b = store.remember("Run sync_to_public.py --check.", tier=MemoryTier.SHORT)
            store.activate(a.id, MemoryEventType.USED, coactivated_ids=[b.id])

            args = types.SimpleNamespace(config=str(cfg), format="json")
            compact_args = types.SimpleNamespace(config=str(cfg), format="json", apply=False)

            self.assertEqual(cli.cmd_memory_budget(args), 0)
            self.assertEqual(cli.cmd_memory_graph(args), 0)
            self.assertEqual(cli.cmd_memory_compact(compact_args), 0)


def _stub_classifier(classify_fn):
    """A classifier stub exposing BOTH `classify` and `classify_batch` from one
    per-text fn — the memory reclassify path classifies in a BATCH, so a
    single-item `classify` stub is no longer enough."""
    return types.SimpleNamespace(
        classify=classify_fn,
        classify_batch=lambda texts, on_progress=None: [classify_fn(t) for t in texts],
    )


def _reclassify_args(tmp_path, monkeypatch):
    """Minimal plaintext-store config + isolated memory home; returns CLI args."""
    cfg = tmp_path / "daecore.toml"
    cfg.write_text(
        "[daecore]\nrepo_root = \".\"\n[security]\nencrypt_at_rest = false\n"
        "[[sources]]\nname = \"docs\"\npath_glob = \"docs/**/*.md\"\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(tmp_path / "mem"))
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return types.SimpleNamespace(config=str(cfg), dry_run=False, all_workspaces=False)


def _seed_posterior_less(args, *, record_id, declared, workspace_id=None):
    """Seed a legacy restamp-pending record (declared type, no classifier stamp)."""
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
        lambda *a, **k: _stub_classifier(_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0
    # All-records mode re-stamps every in-scope record on every run, not just
    # restamp-pending ones -- but re-stamping is idempotent IN EFFECT: the same
    # content through the same classifier reproduces the same stamps, so a
    # second run leaves these fields exactly where the first run left them.
    assert cli.cmd_reclassify(args) == 0

    rec = MemoryStore(_load_config(args)).get("mem_legacy_decision")
    assert rec.types == ["constraint"]              # routing from the classifier
    assert rec.content_type == "constraint"
    assert rec.declared_types == ["decision"]  # prior declared type → provenance
    assert rec.facet_posteriors is not None    # posterior-backed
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


def test_cmd_reclassify_bare_run_restamps_all_installation_memory(tmp_path, monkeypatch):
    """Corpus posture must not narrow installation-global generated memory."""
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
    _seed_posterior_less(
        args, record_id="mem_unattributed", declared="decision", workspace_id=None,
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
        lambda *a, **k: _stub_classifier(_fake_classify),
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
    unattributed = store.get("mem_unattributed")
    assert in_scope.facet_posteriors is not None
    assert in_scope.classifier_version == "tclf"
    assert out_of_scope.facet_posteriors is not None
    assert out_of_scope.classifier_version == "tclf"
    assert unattributed.facet_posteriors is not None
    assert unattributed.classifier_version == "tclf"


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
        lambda *a, **k: _stub_classifier(_fake_classify),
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
        lambda *a, **k: _stub_classifier(_fake_classify),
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
        lambda *a, **k: _stub_classifier(_fake_classify),
    )

    assert cli.cmd_reclassify(args) == 0

    out = capsys.readouterr().out
    assert "daecore memory reclassify" in out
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


# --- corpus re-stamp (self-reconciling reconciliation: "reclassify
# re-stamps CORPUS *and* memory") -------------

class _FakeCorpusClassifier:
    """Serves both the memory-side `.classify(text)` call (`restamp_record`)
    and the corpus-side `.classify_batch(texts)` call (`_run_classify`) from
    ONE fake, since `cmd_reclassify` loads the classifier once and re-uses it
    for both populations."""

    version = "test-clf@fake"
    tau_version = "test-tau"

    def classify(self, content):
        return self.classify_batch([content])[0]

    def classify_batch(self, texts, on_progress=None):
        from daecore.inference.comprehension_classifier import FacetStamps

        out = []
        for _ in texts:
            posteriors = {f: 0.02 for f in ("trap", "decision", "constraint", "mechanism", "procedure")}
            posteriors["constraint"] = 0.91
            out.append(FacetStamps(
                content_types=("constraint",), posteriors=posteriors,
                classifier_version=self.version, tau_version=self.tau_version,
            ))
        if on_progress is not None:
            on_progress(len(texts), len(texts))
        return out


def _seed_corpus_chunk(
    args, *, source_path, content, section_path=None, source="docs",
    workspace_id=None, classifier_version=None,
):
    """Seed one corpus chunk row directly into the index db, bypassing the
    real parser/embedder -- reclassify only reads/writes facet columns, so a
    placeholder embedding is enough to exercise the no-re-embed contract."""
    import time as _time

    from daecore import storage
    from daecore.cli.common import _load_config

    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn, embed_dim=storage.EMBED_DIM)
        storage.insert_chunk(
            conn,
            chunk={
                "source": source,
                "source_path": source_path,
                "section_path": section_path,
                "content": content,
                "workspace_id": workspace_id,
                "classifier_version": classifier_version,
            },
            embedding=[0.0] * storage.EMBED_DIM,
            now_epoch=int(_time.time()),
        )
        conn.commit()
    finally:
        conn.close()
    return storage.chunk_id(content, source_path, section_path, workspace_id=workspace_id)


def _read_chunk_row(args, chunk_id):
    from daecore import storage
    from daecore.cli.common import _load_config

    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        return conn.execute(
            "SELECT chunks.*, vec_chunks.embedding AS vec_embedding "
            "FROM chunks JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.id = ?",
            (chunk_id,),
        ).fetchone()
    finally:
        conn.close()


def _read_index_meta(args, key):
    from daecore import storage
    from daecore.cli.common import _load_config

    config = _load_config(args)
    conn = storage.open_db(config.index_path)
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


def test_cmd_reclassify_all_restamps_corpus_without_reembedding(tmp_path, monkeypatch):
    """Verification hook: `reclassify --all` updates a corpus chunk's
    content_types/facet_posteriors via `update_chunk_facets`, its embedding
    (vec_chunks row) is byte-UNCHANGED, `classifier_version` meta is written
    on the index, AND memory records still re-stamp (both populations move
    through the same run)."""
    from daecore import cli

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    chunk_id = _seed_corpus_chunk(
        args, source_path="docs/decisions/example.md", content="We picked Postgres.",
    )
    _seed_posterior_less(args, record_id="mem_with_corpus", declared="decision", workspace_id=None)

    before = _read_chunk_row(args, chunk_id)
    assert before["content_types"] is None        # unstamped at seed time
    assert before["classifier_version"] is None
    embedding_before = before["vec_embedding"]

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )

    assert cli.cmd_reclassify(args) == 0

    after = _read_chunk_row(args, chunk_id)
    assert after["content_types"] == '["constraint"]'
    assert after["content_type"] == "constraint"
    assert after["facet_posteriors"] is not None
    assert after["classifier_version"] == "test-clf@fake"
    assert after["vec_embedding"] == embedding_before   # NO re-embed

    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore
    rec = MemoryStore(_load_config(args)).get("mem_with_corpus")
    assert rec.classifier_version == "test-clf@fake"    # memory side still re-stamps

    # The anchor is CLASSIFIER_BUNDLE.classifier_version (a static release
    # tag), NOT the classifier instance's `.version` (a weights-hash identity
    # stamped per-row) -- distinct value spaces by design (see
    # `_anchor_classifier_version`), so this does NOT equal "test-clf@fake".
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE
    assert _read_index_meta(args, "classifier_version") == CLASSIFIER_BUNDLE.classifier_version
    from daecore.memory.migrations.content_migration import read_store_meta
    store_meta = read_store_meta(MemoryStore(_load_config(args)))
    assert store_meta.get("classifier_version") == CLASSIFIER_BUNDLE.classifier_version


def test_restamp_corpus_chunks_uses_each_workspace_config(tmp_path, monkeypatch):
    """An all-workspace restamp must not judge foreign rows with cwd config."""
    from daecore.cli import memory_commands as memory
    from daecore.cli.common import _load_config

    args = _reclassify_args(tmp_path, monkeypatch)
    first_id = _seed_corpus_chunk(
        args, source_path="docs/a.md", content="First.", workspace_id="ws-a",
    )
    second_id = _seed_corpus_chunk(
        args, source_path="docs/b.md", content="Second.", workspace_id="ws-b",
    )
    config = _load_config(args)
    rows, _ = memory._corpus_reclassify_scope(
        config, all_ws=True, workspace_id=None,
    )
    config_a = types.SimpleNamespace(label="config-a")
    config_b = types.SimpleNamespace(label="config-b")
    seen = {}

    def _capture(workspace_config, group, **_kwargs):
        seen[group[0]["workspace_id"]] = workspace_config.label

    monkeypatch.setattr(
        "daecore.retrieval.indexer._classify_and_stamp_facets", _capture,
    )

    memory._restamp_corpus_chunks(
        config,
        rows,
        classifier=_FakeCorpusClassifier(),
        workspace_configs={"ws-a": config_a, "ws-b": config_b},
    )

    assert {row["id"] for row in rows} == {first_id, second_id}
    assert seen == {"ws-a": "config-a", "ws-b": "config-b"}


def test_cmd_reclassify_all_supports_corpus_only_without_phantom_backup(
    tmp_path, monkeypatch, capsys,
):
    """A corpus-only run skips backup and reports that truth in its summary."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    chunk_id = _seed_corpus_chunk(
        args, source_path="docs/corpus-only.md", content="Corpus only.",
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )

    assert cli.cmd_reclassify(args) == 0

    output = capsys.readouterr().out
    row = _read_chunk_row(args, chunk_id)
    store = MemoryStore(_load_config(args))
    assert row["classifier_version"] == "test-clf@fake"
    assert store.list_records(include_inactive=True) == []
    assert "backup store" in output
    assert "no memory records in scope" in output
    assert "backup: skipped" in output
    assert not (tmp_path / "home" / "backups").exists()


def test_cmd_reclassify_all_supports_memory_only_with_real_backup(
    tmp_path, monkeypatch, capsys,
):
    """A memory-only run never needs a corpus row and retains a real backup."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.memory import MemoryStore

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    _seed_posterior_less(
        args, record_id="mem_only", declared="decision", workspace_id=None,
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )

    assert cli.cmd_reclassify(args) == 0

    output = capsys.readouterr().out
    store = MemoryStore(_load_config(args))
    backups = list((tmp_path / "home" / "backups").glob("reclassify-*"))
    assert store.get("mem_only").classifier_version == "test-clf@fake"
    assert not _load_config(args).index_path.exists()
    assert len(backups) == 1
    assert any(path.is_file() for path in backups[0].rglob("*"))
    assert f"backup: {backups[0]}" in output


@pytest.mark.parametrize(
    ("anchor_failure", "expected_code", "expected_failure_word"),
    [
        (KeyboardInterrupt(), 130, "interrupted"),
        (OSError("anchor disk full"), 1, "failed"),
    ],
    ids=["interrupt", "oserror"],
)
def test_cmd_reclassify_anchor_failure_reports_actual_split_state(
    tmp_path, monkeypatch, capsys,
    anchor_failure, expected_code, expected_failure_word,
):
    """Index anchor may commit before store-anchor failure; report it honestly."""
    from daecore import cli
    from daecore.cli.common import _load_config
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import read_store_meta

    args = _reclassify_args(tmp_path, monkeypatch)
    args.all_workspaces = True
    chunk_id = _seed_corpus_chunk(
        args, source_path="docs/split-anchor.md", content="Split anchor.",
    )
    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )
    monkeypatch.setattr(
        "daecore.memory.migrations.content_migration.write_store_meta",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(anchor_failure),
    )

    assert cli.cmd_reclassify(args) == expected_code

    captured = capsys.readouterr()
    store = MemoryStore(_load_config(args))
    assert _read_chunk_row(args, chunk_id)["classifier_version"] == "test-clf@fake"
    assert _read_index_meta(args, "classifier_version") == (
        CLASSIFIER_BUNDLE.classifier_version
    )
    assert read_store_meta(store).get("classifier_version") is None
    assert expected_failure_word in captured.err
    assert "data reclassification completed" in captured.err
    assert "classifier anchors may be split" in captured.err
    if isinstance(anchor_failure, OSError):
        assert "backup skipped because no memory records were in scope" in captured.err
        assert "fix: daecore memory reclassify --all" in captured.err
    else:
        assert "safe to re-run" in captured.err
    assert "reclassified 0 record(s)" not in captured.out


def test_cmd_reclassify_scoped_corpus_filters_by_workspace_and_skips_anchor(tmp_path, monkeypatch):
    """A bare run (no --all) re-stamps only the cwd-resolved workspace's
    corpus chunks, leaves another workspace's chunk untouched, and -- because
    the classifier_version anchor is a single GLOBAL key -- must NOT write it
    (a scoped run does not make the whole shared index current)."""
    from daecore import cli

    args = _reclassify_args(tmp_path, monkeypatch)
    in_scope_id = _seed_corpus_chunk(
        args, source_path="docs/a.md", content="In scope.", workspace_id="ws-test",
    )
    out_of_scope_id = _seed_corpus_chunk(
        args, source_path="docs/b.md", content="Out of scope.", workspace_id="ws-other",
    )

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )
    monkeypatch.setattr(
        "daecore.workspace.identity.identify_workspace",
        lambda *a, **k: types.SimpleNamespace(workspace_id="ws-test", display_name="test-ws"),
    )

    assert cli.cmd_reclassify(args) == 0

    in_scope_row = _read_chunk_row(args, in_scope_id)
    out_of_scope_row = _read_chunk_row(args, out_of_scope_id)
    assert in_scope_row["classifier_version"] == "test-clf@fake"
    assert out_of_scope_row["classifier_version"] is None       # untouched

    assert _read_index_meta(args, "classifier_version") is None  # bare run: no anchor


def test_cmd_reclassify_dry_run_does_not_mutate_corpus(tmp_path, monkeypatch):
    from daecore import cli

    args = _reclassify_args(tmp_path, monkeypatch)
    args.dry_run = True
    args.all_workspaces = True
    chunk_id = _seed_corpus_chunk(args, source_path="docs/c.md", content="Untouched.")

    monkeypatch.setattr(
        "daecore.inference.comprehension_classifier.load_default",
        lambda *a, **k: _FakeCorpusClassifier(),
    )

    assert cli.cmd_reclassify(args) == 0

    row = _read_chunk_row(args, chunk_id)
    assert row["content_types"] is None
    assert row["classifier_version"] is None
    assert _read_index_meta(args, "classifier_version") is None
