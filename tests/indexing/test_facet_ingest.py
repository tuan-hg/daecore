"""Ingest-time facet classification + stamping.

Two layers:
  - Composition: a real `build_index` over a fixture corpus (real sqlite-vec, a
    patched deterministic 768-d embedder) proves facets are stamped on the way
    in and persisted to the chunks table — the write→read seam, not a hand-built
    fixture (this is a composition test, not a unit test).
  - Helper: `_classify_and_stamp_facets` with controlled vectors pins the
    classify / abstain / action_vector branches and the delta (build=False)
    path deterministically, which real embeddings can't.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from daecore import storage
from daecore.config import (
    Config,
    FusionConfig,
    GraphConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.config.schema import OverrideConfig
from daecore.retrieval import indexer
from daecore.storage.index_generations import resolve_index_path
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _seed_via_global_core(cfg, *, workspace_id="ws-a"):
    """Build `cfg` through the SOLE build core.

    The single-repo build core was deleted; `build_index`/`build_global_index`
    now loop over registered workspaces and re-resolve each one's Config from
    disk via `_resolve_workspace_config`. These composition tests build their
    Config in-memory (hand-set sources / overrides), so register ONE workspace
    and patch the resolver to return the test's cfg verbatim — the core then
    collects the test's real on-disk fixtures and stamps facets, tagging chunks
    with `workspace_id`. The build targets `cfg.index_path` (the outer config's
    path), so existing `_rows(cfg.index_path)` readers are unchanged. Returns
    the build result dict.
    """
    from dataclasses import replace as _replace
    if load_registry() is None or load_registry().get(workspace_id) is None:
        register_workspace(
            WorkspaceEntry(
                workspace_id=workspace_id,
                display_name=workspace_id,
                root_path=str(cfg.repo_root),
                sources_origin="toml",
                added_at="2026-06-20T00:00:00Z",
            )
        )
    pcfg = _replace(cfg, workspace_id=workspace_id, is_global=False)
    with mock.patch.object(indexer, "_resolve_workspace_config", return_value=pcfg):
        return indexer.build_global_index(cfg, load_registry())

_DIM = 768
# Toy class axes in the 768-d space map dimensions 0..4 to
# decision, rule, trap, pattern, and other.
_AXIS = {"decision": 0, "rule": 1, "trap": 2, "pattern": 3, "other": 4}


def _vec_for(text: str) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    t = text.lower()
    if "decision" in t or "choice" in t or "choos" in t:
        v[_AXIS["decision"]] = 1.0
    elif "rule" in t or "must" in t:
        v[_AXIS["rule"]] = 1.0
    elif "incident" in t or "error" in t or "root cause" in t:
        v[_AXIS["trap"]] = 1.0
    elif "pattern" in t:
        v[_AXIS["pattern"]] = 1.0
    else:
        v[_AXIS["other"]] = 1.0
    return v


class _FakeEmbedder:
    """Deterministic keyword embedder — same shape as the real one's `.embed`."""

    def embed(self, texts, batch_size=None, parallel=None):
        return [_vec_for(t) for t in texts]


def _build_isolated(cfg) -> None:
    """Build with the fake embedder AND no classifier env: the operator
    machine may point DAECORE_COMPREHENSION_CLASSIFIER_DIR at a real bundle,
    and a unit build must never load a real model from ambient state."""
    with mock.patch.dict(os.environ), \
         mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()), \
         mock.patch.object(indexer, "_load_ingest_classifier", return_value=None):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        _seed_via_global_core(cfg)


def _make_config(repo: Path, overrides=()) -> Config:
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / "index.db",
        embedder_model="BAAI/bge-base-en-v1.5",
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        fusion=FusionConfig(),
        sources=(
            SourceConfig(
                name="docs",
                path_glob="docs/**/*.md",
                parser="auto",
                recursive=True,
                # Explicit for clarity; redundant with the now-default-on
                # classifier eligibility (these tests exercise the classifier).
                embedding_eligible=True,
            ),
        ),
        graph=GraphConfig(),
        live_reindex=LiveReindexConfig(),
        overrides=tuple(overrides),
    )


def _rows(db_path: Path) -> dict[str, sqlite3.Row]:
    # Builds install generationally (index.db.gen-NNNN + pointer flip); raw
    # reads must resolve the logical base path to the served generation, or
    # they connect to a nonexistent/empty sibling file.
    conn = sqlite3.connect(str(resolve_index_path(db_path)))
    conn.row_factory = sqlite3.Row
    try:
        out = {}
        for r in conn.execute(
            "SELECT source_path, content_type, content_types, lifecycle_state, "
            "authority, facet_confidence, action_vector, facet_posteriors, "
            "classifier_version, tau_version, zone FROM chunks"
        ):
            out[(r["source_path"] or "").replace("\\", "/")] = r
        return out
    finally:
        conn.close()


def _meta(db_path: Path, key: str):
    conn = sqlite3.connect(str(resolve_index_path(db_path)))
    conn.row_factory = sqlite3.Row
    try:
        return storage.get_meta(conn, key)
    finally:
        conn.close()


_DECISION_BODY = "We made the decision to choose approach X over Y for latency reasons here."
_RULE_BODY = "This rule must always be followed when posting to the ledger, no exceptions."
_TRAP_BODY = "An incident: the root cause was a missing index and the fix was documented."
_CLASSIFY_BODY = "Some free-form notes about a decision we reached during the meeting today."
_ABSTAIN_BODY = "The weather today was mild and the team shared sandwiches by the river bank."


class FacetIngestCompositionTests(unittest.TestCase):
    """Real build pipeline (patched embedder) → facets persisted in the DB."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        docs = self.repo / "docs"
        # Frontmatter `type:` is the surviving deterministic content_type tier
        # (file-path shape no longer seeds a facet). The two notes declare none,
        # so they stay unstamped when no classifier is configured.
        for rel, front, body in (
            ("decisions/0001-choice.md", "decision", _DECISION_BODY),
            ("rules/coding.md", "rule", _RULE_BODY),
            ("errors-resolved.md", "trap", _TRAP_BODY),
            ("notes/freeform.md", None, _CLASSIFY_BODY),        # unlabeled → classified
            ("notes/orthogonal.md", None, _ABSTAIN_BODY),       # unlabeled → abstain
        ):
            p = docs / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            head = f"---\ntype: {front}\n---\n\n" if front else ""
            p.write_text(f"{head}## Heading\n\n{body}\n", encoding="utf-8")
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self):
        _build_isolated(self.cfg)

    def test_deterministic_frontmatter_facets_persisted(self) -> None:
        import json
        self._build()
        rows = _rows(self.cfg.index_path)
        dec = rows["docs/decisions/0001-choice.md"]
        self.assertEqual(dec["content_type"], "decision")
        self.assertEqual(json.loads(dec["content_types"]), ["decision"])
        self.assertEqual(dec["action_vector"], "inform")
        self.assertIsNone(dec["facet_confidence"])  # deterministic → no classifier confidence
        self.assertIsNone(dec["facet_posteriors"])
        self.assertIsNone(dec["classifier_version"])
        self.assertEqual(dec["zone"], "docs")
        # No declared authority anywhere in this fixture: every corpus chunk
        # is stamped canonical explicitly (the epistemic bridge contract,
        # None -> canonical, made durable at write time).
        self.assertEqual(dec["authority"], "canonical")
        # Legacy frontmatter `type: rule` folds to its successor facet at the
        # deterministic tier, so old-vocabulary docs stay reachable.
        rule = rows["docs/rules/coding.md"]
        self.assertEqual((rule["content_type"], rule["action_vector"]), ("constraint", "require"))
        trap = rows["docs/errors-resolved.md"]
        self.assertEqual((trap["content_type"], trap["action_vector"]), ("trap", "guard"))

    def test_unlabeled_sections_stay_unstamped_without_classifier(self) -> None:
        # The source is embedding_eligible but no classifier is CONFIGURED
        # (env cleared by the isolated build), so a section with no
        # deterministic signal persists NULL facets — the honest unstamped
        # state, never a guessed label.
        self._build()
        rows = _rows(self.cfg.index_path)
        for rel in ("docs/notes/freeform.md", "docs/notes/orthogonal.md"):
            row = rows[rel]
            self.assertIsNone(row["content_type"], rel)
            self.assertIsNone(row["content_types"], rel)
            self.assertIsNone(row["action_vector"], rel)
            self.assertIsNone(row["facet_confidence"], rel)
            # Facets may honestly abstain; authority never does — corpus
            # provenance is a contract, not a classification.
            self.assertEqual(row["authority"], "canonical", rel)

    def test_dated_entries_labels_are_trap_stamped_without_classifier(self) -> None:
        # The source is parser-less (auto): shape detection routes it to the
        # dated_entries extractor, stamping TRAP/PATTERN labels by base_shape.
        lessons = self.repo / "docs" / "lessons.md"
        lessons.write_text(
            "\n".join([
                "- TRAP (2026-01-01): retry storm caused duplicate ledger writes.",
                "- PATTERN (2026-01-02): use idempotency keys for external retries.",
                "- REVIEW_PATTERN (2026-01-03): reviewers should check retry idempotency.",
            ]),
            encoding="utf-8",
        )
        cfg = replace(
            self.cfg,
            sources=(
                SourceConfig(
                    name="lessons",
                    path="docs/lessons.md",
                    parser="auto",
                    embedding_eligible=True,
                ),
            ),
        )

        _build_isolated(cfg)

        conn = sqlite3.connect(str(resolve_index_path(cfg.index_path)))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT type, content_type, content_types FROM chunks "
                "WHERE source = 'lessons'"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual({row["type"] for row in rows}, {"TRAP", "PATTERN", "REVIEW_PATTERN"})
        for row in rows:
            self.assertEqual(row["content_type"], "trap")
            self.assertEqual(row["content_types"], '["trap"]')

    def test_facet_source_name_stamps_content_type_without_frontmatter(self) -> None:
        # wovbabdcs MEDIUM: a facet source (decisions/rules/design) whose file
        # carries NO frontmatter `type:` and NO override is still
        # content_type-stamped from its source NAME -- else a zero-config
        # operator's bare ADRs/rules index unreachable through the facet-routed
        # recall tools. The name tier is deterministic, so it fires with no
        # classifier staged (the isolated build clears the classifier env).
        import json
        for name, ct in (
            ("decisions", "decision"), ("rules", "constraint"), ("design", "mechanism"),
        ):
            rel = f"{name}/doc.md"
            p = self.repo / "docs" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                "## Heading\n\nPlain section content, no frontmatter type marker.\n",
                encoding="utf-8",
            )
            cfg = replace(
                self.cfg,
                sources=(
                    SourceConfig(
                        name=name,
                        path=f"docs/{rel}",
                        parser="auto",
                        embedding_eligible=True,
                    ),
                ),
            )
            _build_isolated(cfg)
            row = _rows(cfg.index_path)[f"docs/{rel}"]
            self.assertEqual(row["content_type"], ct, name)
            self.assertEqual(json.loads(row["content_types"]), [ct], name)
            # Deterministic name tier -> no classifier confidence/version.
            self.assertIsNone(row["facet_confidence"], name)
            self.assertIsNone(row["classifier_version"], name)

    def test_renamed_auto_parser_bullet_log_stamps_trap_without_classifier(self) -> None:
        # A renamed/archived lesson log with parser='auto' (NOT named
        # lessons/errors, NOT a pinned bullet_* parser) must still trap-stamp by
        # its parsed base_shape, so its content stays reachable through
        # recall_risks when no classifier bundle is staged.
        log = self.repo / "notes" / "q1-2026.md"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "\n".join([
                "- TRAP (2026-01-01): rotated log still records retry storms.",
                "- PATTERN (2026-01-02): archived patterns route through learnings.",
                "- REVIEW_PATTERN (2026-01-03): reviewers check archived idempotency.",
            ]),
            encoding="utf-8",
        )
        cfg = replace(
            self.cfg,
            sources=(
                SourceConfig(
                    name="rolled_off_notes",
                    path="notes/q1-2026.md",
                    parser="auto",
                    embedding_eligible=True,
                ),
            ),
        )

        _build_isolated(cfg)

        conn = sqlite3.connect(str(resolve_index_path(cfg.index_path)))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT type, content_type, content_types FROM chunks "
                "WHERE source = 'rolled_off_notes'"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual({row["type"] for row in rows}, {"TRAP", "PATTERN", "REVIEW_PATTERN"})
        for row in rows:
            self.assertEqual(row["content_type"], "trap")
            self.assertEqual(row["content_types"], '["trap"]')

    def test_bullet_shaped_source_stamps_trap_regardless_of_name(self) -> None:
        # An archived / arbitrarily-named log routes to trap by its bullet SHAPE
        # (the pinned parser), not by an enumerated source name — so a rotated
        # `*_archive` or any renamed log reaches recall_risks with no
        # name-specific special-casing.
        archive = self.repo / "archive" / "lessons-2026-q1.md"
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_text(
            "\n".join([
                "- TRAP (2026-01-01): rotated archive still records retry storms.",
                "- PATTERN (2026-01-02): archive patterns must route through learnings.",
            ]),
            encoding="utf-8",
        )
        cfg = replace(
            self.cfg,
            sources=(
                SourceConfig(
                    name="rotated_logs",
                    path="archive/lessons-2026-q1.md",
                    parser="auto",  # auto detects the dated_entries shape
                    embedding_eligible=True,
                ),
            ),
        )

        _build_isolated(cfg)

        conn = sqlite3.connect(str(resolve_index_path(cfg.index_path)))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT type, content_type, content_types FROM chunks "
                "WHERE source = 'rotated_logs'"
            ).fetchall()
        finally:
            conn.close()

        self.assertEqual({row["type"] for row in rows}, {"TRAP", "PATTERN"})
        for row in rows:
            self.assertEqual(row["content_type"], "trap")
            self.assertEqual(row["content_types"], '["trap"]')

    def test_override_pins_facet_over_classifier(self) -> None:
        # Pin the orthogonal note (which otherwise abstains) with the legacy
        # `rule` label. Legacy aliases fold on EVERY deterministic tier —
        # override included — so the pinned chunk stays reachable through the
        # constraint facet filter.
        cfg = _make_config(
            self.repo,
            overrides=[OverrideConfig(path_glob="docs/notes/orthogonal.md", content_type="rule")],
        )
        _build_isolated(cfg)
        row = _rows(cfg.index_path)["docs/notes/orthogonal.md"]
        self.assertEqual(row["content_type"], "constraint")
        self.assertEqual(row["action_vector"], "require")

    def test_warm_rebuild_reuses_facet_cache_skips_classifier(self) -> None:
        # Composition: a full build_index stamps classifier facets; a SECOND
        # unchanged build_index reads them back via _read_existing_facets and
        # does NOT re-invoke the classifier (the warm-rebuild fast path). A
        # classifier-derived row (the unlabeled note) is the probe — it has a
        # NON-NULL classifier_version, so it is cacheable.
        from daecore.inference.comprehension_classifier import FacetStamps

        calls = {"n": 0}

        class _CountingClassifier:
            version = "stub@1"
            tau_version = "stub-tau"

            def classify_batch(self, texts, *, on_progress=None):
                calls["n"] += len(texts)
                return [FacetStamps(content_types=("mechanism",), posteriors={"mechanism": 0.7},
                                    classifier_version="stub@1", tau_version="stub-tau")
                        for _ in texts]

        def _build_with_clf():
            with mock.patch.dict(os.environ), \
                 mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()), \
                 mock.patch.object(indexer, "_load_ingest_classifier",
                                   return_value=_CountingClassifier()):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                _seed_via_global_core(self.cfg)

        _build_with_clf()
        first = calls["n"]
        self.assertGreater(first, 0, "cold build must invoke the classifier")
        # The classifier stamp persisted (the two unlabeled notes → mechanism).
        rows = _rows(self.cfg.index_path)
        self.assertEqual(rows["docs/notes/freeform.md"]["content_type"], "mechanism")
        self.assertEqual(rows["docs/notes/freeform.md"]["classifier_version"], "stub@1")

        calls["n"] = 0
        _build_with_clf()
        self.assertEqual(
            calls["n"], 0,
            "warm rebuild with no content change must reuse cached facets, "
            "not re-invoke the classifier",
        )
        # Facets survive the cache round-trip unchanged.
        rows2 = _rows(self.cfg.index_path)
        self.assertEqual(rows2["docs/notes/freeform.md"]["content_type"], "mechanism")
        self.assertEqual(rows2["docs/notes/freeform.md"]["classifier_version"], "stub@1")


    def test_warm_rebuild_reuses_memory_embed_cache(self) -> None:
        # Composition (symmetric to the facet warm-rebuild test): a memory
        # record is embedded on the COLD build, then a second unchanged
        # build_index reuses its vector via _read_existing_memory_embeddings ->
        # _build_index_core mem_cache -> project_all_records all-cached path, so
        # the embedder never sees the memory content again. Proves the
        # read-before-reset + read-back wiring, not just project_all_records.
        from daecore.memory import MemoryStore

        store = MemoryStore(self.cfg)  # isolated store (conftest sandboxes home)
        mem_text = "Durable note: webhook retries need idempotency keys to avoid dup ledger writes."
        _remember_typed(store, mem_text, ["observation"])
        self.assertTrue(any(r.content == mem_text for r in store.list_records()))

        seen: list[str] = []

        class _RecordingEmbedder:
            def embed(self, texts, batch_size=None, parallel=None):
                seen.extend(texts)
                return [_vec_for(t) for t in texts]

        def _build():
            with mock.patch.dict(os.environ), \
                 mock.patch.object(indexer, "make_embedder", return_value=_RecordingEmbedder()), \
                 mock.patch.object(indexer, "_load_ingest_classifier", return_value=None):
                os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
                _seed_via_global_core(self.cfg)

        _build()
        self.assertIn(mem_text, seen, "cold build must embed the memory content")
        # The memory row landed in the index (mem:<id>).
        import sqlite3 as _sql
        conn = _sql.connect(str(resolve_index_path(self.cfg.index_path)))
        try:
            n_mem = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source = 'memory'"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(n_mem, 1)

        seen.clear()
        _build()
        self.assertNotIn(
            mem_text, seen,
            "warm rebuild must reuse the cached memory vector, not re-embed it",
        )


def _corpus_dates(db_path: Path) -> dict[str, str | None]:
    conn = sqlite3.connect(str(resolve_index_path(db_path)))
    conn.row_factory = sqlite3.Row
    try:
        out: dict[str, str | None] = {}
        for r in conn.execute("SELECT source_path, corpus_date FROM chunks"):
            out[(r["source_path"] or "").replace("\\", "/")] = r["corpus_date"]
        return out
    finally:
        conn.close()


class CorpusDateIngestCompositionTests(unittest.TestCase):
    """Real build_index over a fixture corpus → corpus_date persisted to chunks.

    The tmp dir is NOT a git repo, so the git tier resolves to None — which
    isolates the frontmatter / dateless behaviour cleanly (a dateless doc here
    persists NULL, not a stray commit date).
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        docs = self.repo / "docs"
        # Frontmatter-dated doc: explicit `date:` must reach the chunk.
        (docs / "decisions").mkdir(parents=True, exist_ok=True)
        (docs / "decisions" / "0001-choice.md").write_text(
            "---\ndate: 2026-05-30\n---\n\n## Heading\n\n"
            "We made the decision to choose approach X for latency reasons.\n",
            encoding="utf-8",
        )
        # Dateless doc under a non-git tmp dir → corpus_date stays NULL.
        (docs / "rules").mkdir(parents=True, exist_ok=True)
        (docs / "rules" / "coding.md").write_text(
            "## Heading\n\nThis rule must always be followed when posting.\n",
            encoding="utf-8",
        )
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self) -> None:
        _build_isolated(self.cfg)

    def test_frontmatter_date_persisted_to_chunk(self) -> None:
        self._build()
        dates = _corpus_dates(self.cfg.index_path)
        self.assertEqual(dates["docs/decisions/0001-choice.md"], "2026-05-30")

    def test_dateless_doc_under_non_git_dir_persists_null(self) -> None:
        self._build()
        dates = _corpus_dates(self.cfg.index_path)
        self.assertIsNone(dates["docs/rules/coding.md"])


class ClassifyAndStampHelperTests(unittest.TestCase):
    """Direct `_classify_and_stamp_facets` — deterministic branch coverage."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _chunk(self, source_path, section_path, content):
        return {
            "source": "docs",
            "source_path": source_path,
            "section_path": section_path,
            "content": content,
        }

    def test_classifier_stamping_gated_by_source_eligibility(self) -> None:
        # The comprehension classifier fires only on embedding_eligible
        # sources. An ineligible source's unlabeled chunk stays NULL; an
        # eligible one gets the classifier's stamp set + posteriors +
        # versions. Deterministic stamps (override/frontmatter) are ungated.
        from daecore.inference.comprehension_classifier import FacetStamps

        cfg = replace(self.cfg, sources=(
            SourceConfig(name="general", path_glob="general/**/*.md", embedding_eligible=True),
            SourceConfig(name="noise", path_glob="noise/**/*.md", embedding_eligible=False),
        ), overrides=(OverrideConfig(path_glob="docs/decisions/**", content_type="decision"),))

        class _StubClassifier:
            def classify_batch(self, texts, *, on_progress=None):
                return [
                    FacetStamps(
                        content_types=("decision", "constraint"),
                        posteriors={
                            "trap": 0.1, "decision": 0.9,
                            "constraint": 0.99, "mechanism": 0.2,
                        },
                        classifier_version="stub@test",
                        tau_version="stub-tau",
                    )
                    for _ in texts
                ]

        def mk(source, sp, content):
            return {"source": source, "source_path": sp, "section_path": "## X", "content": content}

        chunks = [
            mk("docs", "docs/decisions/a.md", _DECISION_BODY),  # override → decision (ungated)
            mk("general", "general/x.md", _CLASSIFY_BODY),       # eligible → classifier stamps
            mk("noise", "noise/y.md", _CLASSIFY_BODY),           # ineligible → NULL
        ]
        indexer._classify_and_stamp_facets(cfg, chunks, classifier=_StubClassifier())
        by = {c["source_path"]: c for c in chunks}
        self.assertEqual(by["docs/decisions/a.md"]["content_type"], "decision")  # override, ungated
        self.assertEqual(by["docs/decisions/a.md"]["content_types"], ["decision"])
        self.assertIsNone(by["docs/decisions/a.md"]["facet_posteriors"])
        gen = by["general/x.md"]
        self.assertEqual(gen["content_types"], ["decision", "constraint"])
        self.assertEqual(gen["content_type"], "constraint")  # primary precedence: constraint > decision
        self.assertEqual(gen["classifier_version"], "stub@test")
        self.assertEqual(gen["tau_version"], "stub-tau")
        self.assertAlmostEqual(gen["facet_confidence"], 0.99)  # primary's posterior
        self.assertIsNone(by["noise/y.md"]["content_type"])                       # ineligible → NULL
        self.assertIsNone(by["noise/y.md"]["content_types"])

    def test_undated_multisection_doc_resolves_git_date_once(self) -> None:
        # An undated document with multiple logical sections must resolve its
        # corpus_date (and thus shell out to the git tier) exactly ONCE — the
        # per-source_path date cache prevents one git rev-parse+log per section.
        # All chunks share one source_path with no frontmatter/body date marker,
        # so every section falls through to the git tier.
        from daecore.retrieval import corpus_date as _cd

        chunks = [
            self._chunk("notes/multi.md", "## One", _ABSTAIN_BODY + " alpha"),
            self._chunk("notes/multi.md", "## Two", _ABSTAIN_BODY + " bravo"),
            self._chunk("notes/multi.md", "## Three", _ABSTAIN_BODY + " charlie"),
        ]
        # Pre-condition: the sections are distinct logical groups (otherwise the
        # "once per section" claim would be vacuous).
        self.assertEqual(len(indexer.group_logical_sections(chunks)), 3)

        calls = {"n": 0}
        real = _cd._git_commit_date

        def _counting(source_path, repo_root):
            calls["n"] += 1
            return real(source_path, repo_root)

        with mock.patch.object(_cd, "_git_commit_date", _counting):
            indexer._classify_and_stamp_facets(self.cfg, chunks)
        self.assertEqual(
            calls["n"], 1,
            "git tier must run once per source_path, not once per section",
        )

    def test_classify_reuses_cached_facets_when_version_matches(self) -> None:
        # Warm-rebuild fast path: a chunk whose chunk_id is in the facet cache
        # with a matching (classifier_version, tau_version) reuses the cached
        # stamp and does NOT re-invoke the GPU classifier.
        from daecore import storage
        from daecore.inference.comprehension_classifier import FacetStamps

        cfg = replace(self.cfg, sources=(
            SourceConfig(name="general", path_glob="general/**/*.md", embedding_eligible=True),
        ))
        calls = {"n": 0}

        class _CountingStub:
            version = "v9"
            tau_version = "t9"

            def classify_batch(self, texts, *, on_progress=None):
                calls["n"] += len(texts)
                return [FacetStamps(content_types=("decision",), posteriors={"decision": 0.9},
                                    classifier_version="v9", tau_version="t9") for _ in texts]

        chunk = {"source": "general", "source_path": "general/x.md",
                 "section_path": "## X", "content": _CLASSIFY_BODY}
        cid = storage.chunk_id(chunk["content"], chunk["source_path"], chunk["section_path"])
        cached = FacetStamps(content_types=("constraint",), posteriors={"constraint": 0.8},
                             classifier_version="v9", tau_version="t9")

        indexer._classify_and_stamp_facets(
            cfg, [chunk], classifier=_CountingStub(), facet_cache={cid: cached},
        )
        self.assertEqual(calls["n"], 0, "cached chunk must not re-invoke the classifier")
        # Reused the cached stamp ("constraint"), not the stub's fresh ("decision").
        self.assertEqual(chunk["content_types"], ["constraint"])
        self.assertEqual(chunk["content_type"], "constraint")
        self.assertEqual(chunk["classifier_version"], "v9")

    def test_classify_cache_invalidates_on_version_change(self) -> None:
        # A cached stamp whose classifier_version != the current classifier's is
        # ignored — the chunk is re-classified so a model update re-stamps.
        from daecore import storage
        from daecore.inference.comprehension_classifier import FacetStamps

        cfg = replace(self.cfg, sources=(
            SourceConfig(name="general", path_glob="general/**/*.md", embedding_eligible=True),
        ))
        calls = {"n": 0}

        class _CountingStub:
            version = "v9"
            tau_version = "t9"

            def classify_batch(self, texts, *, on_progress=None):
                calls["n"] += len(texts)
                return [FacetStamps(content_types=("decision",), posteriors={"decision": 0.9},
                                    classifier_version="v9", tau_version="t9") for _ in texts]

        chunk = {"source": "general", "source_path": "general/x.md",
                 "section_path": "## X", "content": _CLASSIFY_BODY}
        cid = storage.chunk_id(chunk["content"], chunk["source_path"], chunk["section_path"])
        stale = FacetStamps(content_types=("constraint",), posteriors={"constraint": 0.8},
                            classifier_version="v8", tau_version="t9")  # old classifier_version

        indexer._classify_and_stamp_facets(
            cfg, [chunk], classifier=_CountingStub(), facet_cache={cid: stale},
        )
        self.assertEqual(calls["n"], 1, "stale-version cache entry must re-classify")
        self.assertEqual(chunk["content_types"], ["decision"])  # fresh stamp wins


class DiscoveryLaneAuthorityTests(unittest.TestCase):
    """`discovered_source_names` (M3): a two-lane-cascade-admitted file must
    not inherit the declared lane's implicit 'canonical' trust.

    `_classify_and_stamp_facets` / `_plan_facets` resolve `discovered_source_names`
    purely by chunk `source` NAME (see `_stamp_chunks_from_plan`) — these tests
    call the helper directly with synthetic chunks, exactly like
    `ClassifyAndStampHelperTests` above, so no filesystem/DB is needed.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _chunk(self, source, source_path, content):
        return {
            "source": source,
            "source_path": source_path,
            "section_path": "## X",
            "content": content,
        }

    def test_discovered_file_with_no_signal_floors_to_unknown_not_canonical(self) -> None:
        # A cascade-admitted file with no override/frontmatter/[[roots]] signal
        # must NOT fall back to 'canonical' (that fallback is the declared
        # lane's epistemic-bridge contract: an operator vouched for the file by
        # declaring it). Nobody vouched for a discovery-admitted remainder file,
        # so it floors at the ranking-neutral 'unknown' instead
        # (oci_ranker._AUTHORITY_LADDER has no 'unknown' entry, so it is a null
        # axis — conservative but not punitive).
        cfg = replace(self.cfg, sources=(
            SourceConfig(name="remainder", path_glob="remainder/**/*.md"),
        ))
        chunk = self._chunk("remainder", "remainder/x.md", _ABSTAIN_BODY)
        indexer._classify_and_stamp_facets(
            cfg, [chunk], discovered_source_names=frozenset({"remainder"}),
        )
        self.assertEqual(chunk["authority"], "unknown")
        self.assertNotEqual(chunk["authority"], "canonical")
        self.assertEqual(chunk["discovered_by"], "cascade")

    def test_discovered_file_under_knowledge_root_keeps_inferred_authority(self) -> None:
        # A discovery-admitted file that DOES earn a real signal ([[roots]]
        # longest-path match, same resolver the declared lane uses) keeps that
        # inferred authority unchanged — only the NO-signal case floors to
        # 'unknown'.
        from daecore.config.schema import RootConfig

        cfg = replace(
            self.cfg,
            sources=(SourceConfig(name="remainder", path_glob="remainder/**/*.md"),),
            roots=(RootConfig(path="remainder", authority="local"),),
        )
        chunk = self._chunk("remainder", "remainder/x.md", _ABSTAIN_BODY)
        indexer._classify_and_stamp_facets(
            cfg, [chunk], discovered_source_names=frozenset({"remainder"}),
        )
        self.assertEqual(chunk["authority"], "local")
        self.assertEqual(chunk["discovered_by"], "cascade")

    def test_declared_source_authority_and_provenance_unchanged(self) -> None:
        # Regression: a DECLARED [[sources]] file's authority fallback is
        # untouched by this fix — still 'canonical' by the epistemic bridge,
        # and `discovered_by` stays unset. `discovered_source_names` is empty
        # here (the default), exactly like every pre-existing caller of
        # `_classify_and_stamp_facets` before this parameter existed.
        chunk = self._chunk("docs", "docs/x.md", _ABSTAIN_BODY)
        indexer._classify_and_stamp_facets(self.cfg, [chunk])
        self.assertEqual(chunk["authority"], "canonical")
        self.assertIsNone(chunk["discovered_by"])

    def test_mixed_plan_scopes_discovery_by_source_name(self) -> None:
        # The real two-lane shape: one plan carries BOTH a declared-source
        # chunk and a discovery-admitted chunk. `discovered_source_names`
        # discriminates by source NAME, so only the cascade-admitted one
        # floors to 'unknown' — the declared sibling is untouched.
        cfg = replace(self.cfg, sources=(
            SourceConfig(name="docs", path_glob="docs/**/*.md"),
            SourceConfig(name="remainder", path_glob="remainder/**/*.md"),
        ))
        declared_chunk = self._chunk("docs", "docs/x.md", _ABSTAIN_BODY)
        discovered_chunk = self._chunk("remainder", "remainder/y.md", _ABSTAIN_BODY)
        indexer._classify_and_stamp_facets(
            cfg, [declared_chunk, discovered_chunk],
            discovered_source_names=frozenset({"remainder"}),
        )
        self.assertEqual(declared_chunk["authority"], "canonical")
        self.assertIsNone(declared_chunk["discovered_by"])
        self.assertEqual(discovered_chunk["authority"], "unknown")
        self.assertEqual(discovered_chunk["discovered_by"], "cascade")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
