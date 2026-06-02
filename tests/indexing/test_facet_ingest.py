"""Ingest-time facet classification + stamping.

Two layers:
  - Composition: a real `build_index` over a fixture corpus (real sqlite-vec, a
    patched deterministic 768-d embedder) proves facets are stamped on the way
    in and persisted to the chunks table — the write→read seam, not a hand-built
    fixture (integrity-gate "composition vs unit").
  - Helper: `_classify_and_stamp_facets` with controlled vectors pins the
    classify / abstain / action_vector branches and the delta (build=False)
    path deterministically, which real embeddings can't.
"""
from __future__ import annotations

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
from daecore.retrieval import facet_classifier as fc
from daecore.retrieval import indexer

_DIM = 768
# Toy class axes in the 768-d space: 0=decision 1=rule 2=trap 3=pattern 4=other.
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
                parser="markdown_section",
                recursive=True,
                # These tests exercise the embedding classifier itself, so the
                # test corpus opts into the (default-off) embedding generalization.
                embedding_eligible=True,
            ),
        ),
        graph=GraphConfig(),
        prepare_context_patterns=(),
        live_reindex=LiveReindexConfig(),
        overrides=tuple(overrides),
    )


def _rows(db_path: Path) -> dict[str, sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        out = {}
        for r in conn.execute(
            "SELECT source_path, content_type, lifecycle_state, authority, "
            "facet_confidence, action_vector FROM chunks"
        ):
            out[(r["source_path"] or "").replace("\\", "/")] = r
        return out
    finally:
        conn.close()


def _meta(db_path: Path, key: str):
    conn = sqlite3.connect(str(db_path))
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
        for rel, body in (
            ("decisions/0001-choice.md", _DECISION_BODY),       # path → decision
            ("rules/coding.md", _RULE_BODY),                    # path → rule
            ("errors-resolved.md", _TRAP_BODY),                 # path → trap
            ("notes/freeform.md", _CLASSIFY_BODY),              # unlabeled → classified
            ("notes/orthogonal.md", _ABSTAIN_BODY),             # unlabeled → abstain
        ):
            p = docs / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"## Heading\n\n{body}\n", encoding="utf-8")
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self):
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)

    def test_deterministic_path_facets_persisted(self) -> None:
        self._build()
        rows = _rows(self.cfg.index_path)
        dec = rows["docs/decisions/0001-choice.md"]
        self.assertEqual(dec["content_type"], "decision")
        self.assertEqual(dec["action_vector"], "inform")
        self.assertIsNone(dec["facet_confidence"])  # deterministic → no classifier confidence
        rule = rows["docs/rules/coding.md"]
        self.assertEqual((rule["content_type"], rule["action_vector"]), ("rule", "require"))
        trap = rows["docs/errors-resolved.md"]
        self.assertEqual((trap["content_type"], trap["action_vector"]), ("trap", "guard"))

    def test_unlabeled_section_is_classified_with_confidence(self) -> None:
        self._build()
        row = _rows(self.cfg.index_path)["docs/notes/freeform.md"]
        # No path/frontmatter signal → embedding routes it to 'decision'.
        self.assertEqual(row["content_type"], "decision")
        self.assertEqual(row["action_vector"], "inform")
        self.assertIsNotNone(row["facet_confidence"])  # classifier-derived

    def test_orthogonal_section_abstains_to_null(self) -> None:
        self._build()
        row = _rows(self.cfg.index_path)["docs/notes/orthogonal.md"]
        self.assertIsNone(row["content_type"])
        self.assertIsNone(row["action_vector"])  # abstain → NULL/NULL

    def test_prototypes_stored_in_index_meta(self) -> None:
        # Prototypes live in the index DB meta (atomic with the corpus), not a
        # separate sidecar file that could drift on a failed build/swap.
        self._build()
        proto_json = _meta(self.cfg.index_path, "facet_prototypes")
        self.assertIsNotNone(proto_json)
        protos = fc.loads_prototypes(proto_json)
        # decision/rule/trap each got ≥1 deterministic exemplar.
        self.assertEqual(set(protos.classes), {"decision", "rule", "trap"})
        self.assertFalse((self.repo / ".daecore" / "facet-prototypes.json").exists())

    def test_override_pins_facet_over_path_and_classifier(self) -> None:
        # Pin the orthogonal note (which otherwise abstains) to a constraint.
        cfg = _make_config(
            self.repo,
            overrides=[OverrideConfig(path_glob="docs/notes/orthogonal.md", content_type="constraint")],
        )
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(cfg)
        row = _rows(cfg.index_path)["docs/notes/orthogonal.md"]
        self.assertEqual(row["content_type"], "constraint")
        self.assertEqual(row["action_vector"], "inform")

    def test_rebuild_below_two_classes_clears_stale_prototypes(self) -> None:
        # reset_corpus wipes chunks but NOT daecore_meta; a rebuild dropping
        # below the 2-class minimum must clear the prototypes meta, else delta
        # would stamp new chunks against prototypes for a corpus that's gone.
        self._build()
        self.assertTrue(_meta(self.cfg.index_path, "facet_prototypes"))
        # Leave only the single decision doc → 1 routable class → no prototypes.
        for rel in ("rules/coding.md", "errors-resolved.md",
                    "notes/freeform.md", "notes/orthogonal.md"):
            (self.repo / "docs" / rel).unlink()
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)
        self.assertFalse(_meta(self.cfg.index_path, "facet_prototypes"))


def _corpus_dates(db_path: Path) -> dict[str, str | None]:
    conn = sqlite3.connect(str(db_path))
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
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)

    def test_frontmatter_date_persisted_to_chunk(self) -> None:
        self._build()
        dates = _corpus_dates(self.cfg.index_path)
        self.assertEqual(dates["docs/decisions/0001-choice.md"], "2026-05-30")

    def test_dateless_doc_under_non_git_dir_persists_null(self) -> None:
        self._build()
        dates = _corpus_dates(self.cfg.index_path)
        self.assertIsNone(dates["docs/rules/coding.md"])


def _record_kinds(db_path: Path) -> dict[str, str | None]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        out: dict[str, str | None] = {}
        for r in conn.execute("SELECT source_path, record_kind FROM chunks"):
            out[(r["source_path"] or "").replace("\\", "/")] = r["record_kind"]
        return out
    finally:
        conn.close()


class RecordKindIngestCompositionTests(unittest.TestCase):
    """Real build_index over a fixture corpus → record_kind persisted to chunks.

    The deterministic source seed routes the two logs (errors-resolved →
    incident, lessons → learning); a decision doc carries NO record_kind (the
    axis is experiential-only — the pollution gate keeps decisions/rules out).
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        docs = self.repo / "docs"
        for rel, body in (
            ("agents/logs/errors-resolved.md", _TRAP_BODY),     # → incident
            ("agents/logs/lessons.md", "PATTERN: batch the writes for throughput."),  # → learning
            ("decisions/0001-choice.md", _DECISION_BODY),       # → NULL record_kind
        ):
            p = docs / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"## Heading\n\n{body}\n", encoding="utf-8")
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_record_kind_persisted_from_source_seed(self) -> None:
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)
        rk = _record_kinds(self.cfg.index_path)
        self.assertEqual(rk["docs/agents/logs/errors-resolved.md"], "incident")
        self.assertEqual(rk["docs/agents/logs/lessons.md"], "learning")
        self.assertIsNone(rk["docs/decisions/0001-choice.md"])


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

    def _emb_by_id(self, chunks):
        return {
            storage.chunk_id(c["content"], c.get("source_path", ""), c.get("section_path")):
            _vec_for(c["content"]).tolist()
            for c in chunks
        }

    def test_build_stamps_all_classes_and_returns_prototypes(self) -> None:
        chunks = [
            self._chunk("docs/decisions/a.md", "## D", _DECISION_BODY),
            self._chunk("docs/rules/b.md", "## R", _RULE_BODY),
            self._chunk("docs/agents/logs/lessons.md", None, "PATTERN: always batch the writes here."),
            self._chunk("notes/c.md", "## N", _CLASSIFY_BODY),     # unlabeled → classified
            self._chunk("notes/d.md", "## M", _ABSTAIN_BODY),      # unlabeled → abstain
        ]
        emb = self._emb_by_id(chunks)
        protos = indexer._classify_and_stamp_facets(self.cfg, chunks, emb, build=True)

        by_path = {c["source_path"]: c for c in chunks}
        self.assertEqual(by_path["docs/decisions/a.md"]["content_type"], "decision")
        self.assertEqual(by_path["docs/decisions/a.md"]["action_vector"], "inform")
        self.assertEqual(by_path["docs/rules/b.md"]["action_vector"], "require")
        # lessons PATTERN bullet → pattern → recommend
        self.assertEqual(by_path["docs/agents/logs/lessons.md"]["content_type"], "pattern")
        self.assertEqual(by_path["docs/agents/logs/lessons.md"]["action_vector"], "recommend")
        # unlabeled-but-near-decision classified; confidence recorded
        self.assertEqual(by_path["notes/c.md"]["content_type"], "decision")
        self.assertIsNotNone(by_path["notes/c.md"]["facet_confidence"])
        # orthogonal abstains
        self.assertIsNone(by_path["notes/d.md"]["content_type"])
        self.assertIsNone(by_path["notes/d.md"]["action_vector"])

        # build=True returns the per-corpus prototypes (the caller stores them
        # in the index DB meta); ≥2 routable classes here (decision/rule/pattern).
        self.assertIsNotNone(protos)
        self.assertEqual(set(protos.classes), {"decision", "rule", "pattern"})

    def test_record_kind_deterministic_seed_and_pollution_gate(self) -> None:
        # incident + learning seeds build the record_kind prototypes (>=2
        # classes). Then two chunks share the SAME incident-leaning embedding but
        # differ in content_type: the eligible one classifies to incident, the
        # 'rule' one (not record-kind-eligible) stays NULL — the pollution gate
        # that keeps decisions/rules out of recall_errors/recall_lessons.
        incident_body = "An incident with a root cause documented here."  # → trap axis
        chunks = [
            self._chunk("docs/agents/logs/errors-resolved.md", "## E", _TRAP_BODY),
            self._chunk("docs/agents/logs/lessons.md", None, "PATTERN: batch the writes."),
            self._chunk("docs/rules/x.md", "## R", incident_body),   # content_type=rule → gated OUT
            self._chunk("notes/plain.md", "## N", incident_body),    # content_type→trap → eligible
        ]
        # Mark the source eligible so this test isolates the CONTENT_TYPE gate
        # (the source gate is covered separately).
        cfg = replace(self.cfg, sources=(
            replace(self.cfg.sources[0], embedding_eligible=True),
        ))
        indexer._classify_and_stamp_facets(
            cfg, chunks, self._emb_by_id(chunks), build=True,
        )
        by_path = {c["source_path"]: c for c in chunks}
        # deterministic source seeds
        self.assertEqual(
            by_path["docs/agents/logs/errors-resolved.md"].get("record_kind"), "incident"
        )
        self.assertEqual(
            by_path["docs/agents/logs/lessons.md"].get("record_kind"), "learning"
        )
        # rule chunk: content_type=rule (deterministic) → NOT eligible → NULL
        # despite an incident-near embedding.
        self.assertEqual(by_path["docs/rules/x.md"]["content_type"], "rule")
        self.assertIsNone(by_path["docs/rules/x.md"].get("record_kind"))
        # the note carries the SAME incident-near embedding but is NOT a
        # non-eligible content_type (the toy embedder collides the rule centroid
        # onto the trap axis, so the note abstains to content_type=None — which
        # is itself record-kind-eligible). It classifies to incident → proving
        # the gate (content_type eligibility), not abstention, is what blocks the
        # rule chunk from the same embedding.
        self.assertIsNone(by_path["notes/plain.md"]["content_type"])
        self.assertEqual(by_path["notes/plain.md"].get("record_kind"), "incident")
        self.assertIsNotNone(by_path["notes/plain.md"].get("record_kind_confidence"))

    def test_record_kind_embedding_gated_by_source_eligibility(self) -> None:
        # The embedding tier fires only on embedding_eligible sources. A chunk
        # from an INELIGIBLE source (default) stays NULL even with an incident-
        # near embedding; an ELIGIBLE source classifies. The deterministic log
        # seed is ungated (errors/lessons always stamp).
        cfg = replace(self.cfg, sources=(
            SourceConfig(name="general", path_glob="general/**/*.md", embedding_eligible=True),
            SourceConfig(name="noise", path_glob="noise/**/*.md", embedding_eligible=False),
        ))
        incident_body = "An incident with a root cause documented here."  # trap axis

        def mk(source, sp, content):
            return {"source": source, "source_path": sp, "section_path": "## X", "content": content}

        chunks = [
            mk("errors", "docs/agents/logs/errors-resolved.md", _TRAP_BODY),         # seed incident
            mk("lessons", "docs/agents/logs/lessons.md", "PATTERN: batch writes."),   # seed learning
            mk("general", "general/a.md", incident_body),   # eligible + incident-near
            mk("noise", "noise/b.md", incident_body),       # ineligible + incident-near
        ]
        indexer._classify_and_stamp_facets(cfg, chunks, self._emb_by_id(chunks), build=True)
        by = {c["source_path"]: c for c in chunks}
        # eligible source classifies; ineligible source is gated out → NULL.
        self.assertEqual(by["general/a.md"].get("record_kind"), "incident")
        self.assertIsNone(by["noise/b.md"].get("record_kind"))
        # deterministic seeds unaffected by source eligibility (ungated).
        self.assertEqual(by["docs/agents/logs/errors-resolved.md"].get("record_kind"), "incident")
        self.assertEqual(by["docs/agents/logs/lessons.md"].get("record_kind"), "learning")

    def test_content_type_embedding_gated_by_source_eligibility(self) -> None:
        # content_type embedding (decision/rule/…) fires only on embedding_eligible
        # sources. A chunk from an ineligible source near the decision centroid
        # stays content_type=NULL; an eligible source classifies. Deterministic
        # path content_type is ungated.
        cfg = replace(self.cfg, sources=(
            SourceConfig(name="general", path_glob="general/**/*.md", embedding_eligible=True),
            SourceConfig(name="noise", path_glob="noise/**/*.md", embedding_eligible=False),
        ))

        def mk(source, sp, content):
            return {"source": source, "source_path": sp, "section_path": "## X", "content": content}

        chunks = [
            mk("docs", "docs/decisions/a.md", _DECISION_BODY),  # deterministic decision (seeds proto)
            mk("docs", "docs/rules/b.md", _RULE_BODY),          # deterministic rule (seeds proto)
            mk("general", "general/x.md", _DECISION_BODY),      # eligible + decision-near → classified
            mk("noise", "noise/y.md", _DECISION_BODY),          # ineligible + decision-near → NULL
        ]
        indexer._classify_and_stamp_facets(cfg, chunks, self._emb_by_id(chunks), build=True)
        by = {c["source_path"]: c for c in chunks}
        self.assertEqual(by["docs/decisions/a.md"]["content_type"], "decision")  # deterministic
        self.assertEqual(by["general/x.md"]["content_type"], "decision")          # eligible → classified
        self.assertIsNotNone(by["general/x.md"]["facet_confidence"])
        self.assertIsNone(by["noise/y.md"]["content_type"])                       # ineligible → NULL

    def test_delta_path_without_record_kind_prototypes_is_deterministic_only(self) -> None:
        # The delta path does NOT pass record_kind prototypes, so a deterministic
        # seed still stamps but an eligible non-log chunk stays NULL (reconciled
        # at the next full rebuild).
        chunks = [
            self._chunk("docs/agents/logs/errors-resolved.md", "## E", _TRAP_BODY),  # seed → incident
            self._chunk("notes/plain.md", "## N", "An incident root cause note."),    # eligible, no protos
        ]
        indexer._classify_and_stamp_facets(
            self.cfg, chunks, self._emb_by_id(chunks), build=False, prototypes=None,
        )
        by_path = {c["source_path"]: c for c in chunks}
        self.assertEqual(by_path["docs/agents/logs/errors-resolved.md"].get("record_kind"), "incident")
        self.assertIsNone(by_path["notes/plain.md"].get("record_kind"))

    def test_delta_path_uses_loaded_prototypes_no_build(self) -> None:
        # Build prototypes from a labeled set, persist, then classify a fresh
        # unlabeled chunk with build=False + loaded prototypes (the delta path).
        labeled = [
            self._chunk("docs/decisions/a.md", "## D", _DECISION_BODY),
            self._chunk("docs/rules/b.md", "## R", _RULE_BODY),
        ]
        protos = indexer._classify_and_stamp_facets(
            self.cfg, labeled, self._emb_by_id(labeled), build=True,
        )

        fresh = [self._chunk("notes/new.md", "## N", _CLASSIFY_BODY)]
        indexer._classify_and_stamp_facets(
            self.cfg, fresh, self._emb_by_id(fresh), build=False, prototypes=protos,
        )
        self.assertEqual(fresh[0]["content_type"], "decision")

    def test_delta_path_without_prototypes_keeps_deterministic_only(self) -> None:
        # No sidecar (prototypes=None, build=False): deterministic facets still
        # stamp; an unlabeled section stays NULL (reconciled at next full build).
        chunks = [
            self._chunk("docs/decisions/a.md", "## D", _DECISION_BODY),  # deterministic
            self._chunk("notes/c.md", "## N", _CLASSIFY_BODY),           # would-classify, but no protos
        ]
        indexer._classify_and_stamp_facets(
            self.cfg, chunks, self._emb_by_id(chunks), build=False, prototypes=None,
        )
        by_path = {c["source_path"]: c for c in chunks}
        self.assertEqual(by_path["docs/decisions/a.md"]["content_type"], "decision")
        self.assertIsNone(by_path["notes/c.md"]["content_type"])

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
            indexer._classify_and_stamp_facets(
                self.cfg, chunks, self._emb_by_id(chunks),
                build=False, prototypes=None,
            )
        self.assertEqual(
            calls["n"], 1,
            "git tier must run once per source_path, not once per section",
        )


class _ContentSensitiveEmbedder:
    """Deterministic embedder whose vector depends on the WHOLE input text.

    Unlike the keyword `_FakeEmbedder`, embedding two concatenated parts is NOT
    the mean of embedding each part — so a multi-part section's reassembled
    vector (the prototype representation) is distinguishable from the mean of
    its raw chunk vectors. This is what lets the multi-part mutation-check bite:
    a recompute that averages raw chunk vectors diverges from one that re-embeds
    the reassembled section text.
    """

    def embed(self, texts, batch_size=None, parallel=None):  # noqa: ARG002
        import hashlib

        out = []
        for t in texts:
            v = np.zeros(_DIM, dtype=np.float32)
            digest = hashlib.sha256((t or "").encode("utf-8")).digest()
            # Spread a few hash bytes across distinct dims so distinct texts get
            # distinct (non-axis-aligned) directions; deterministic per text.
            for i, byte in enumerate(digest[:16]):
                v[(byte * 7 + i * 53) % _DIM] += (byte + 1) / 32.0
            norm = float(np.linalg.norm(v)) or 1.0
            out.append(v / norm)
        return out


def _stored_prototypes(db_path: Path):
    proto_json = _meta(db_path, "facet_prototypes")
    assert proto_json, "facet_prototypes meta is empty"
    return fc.loads_prototypes(proto_json)


def _all_chunk_facet_cols(db_path: Path) -> dict[str, tuple]:
    """{chunk_id: (content_type, lifecycle_state, authority, facet_confidence,
    action_vector, corpus_date, record_kind, record_kind_confidence)} for EVERY
    chunk.

    Keyed by chunk id (not source_path, which `_rows` collapses last-wins): the
    gold-standard equivalence assert compares the full facet column tuple of
    every chunk against a full rebuild, so a multi-section / multi-part doc must
    not lose rows to key collision. record_kind is included so the equivalence
    assert also locks the orthogonal axis — a delta must not leave a record_kind
    that a full rebuild of the same corpus would not stamp.
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        out: dict[str, tuple] = {}
        for r in conn.execute(
            "SELECT id, content_type, lifecycle_state, authority, "
            "facet_confidence, action_vector, corpus_date, "
            "record_kind, record_kind_confidence FROM chunks"
        ):
            out[r["id"]] = (
                r["content_type"], r["lifecycle_state"], r["authority"],
                r["facet_confidence"], r["action_vector"], r["corpus_date"],
                r["record_kind"], r["record_kind_confidence"],
            )
        return out
    finally:
        conn.close()


def _aligned_matrices(a, b):
    """Return (matrix_a, matrix_b) with rows reordered to a shared class order.

    Prototype class order is build-order dependent, so compare by class, not by
    row position.
    """
    common = sorted(set(a.classes) & set(b.classes))
    assert set(a.classes) == set(b.classes), (
        f"class sets differ: {a.classes} vs {b.classes}"
    )
    idx_a = {c: i for i, c in enumerate(a.classes)}
    idx_b = {c: i for i, c in enumerate(b.classes)}
    ma = np.vstack([a.matrix[idx_a[c]] for c in common])
    mb = np.vstack([b.matrix[idx_b[c]] for c in common])
    return ma, mb


class DeltaPrototypeAutoRepairTests(unittest.TestCase):
    """A delta that changes the deterministic-exemplar set recomputes + persists
    the facet prototypes so they match a FULL rebuild of the identical corpus.

    Covers BOTH a single-chunk labeled section and a MULTI-PART labeled section
    (a >6000-char decision body that splits into `(part N/M)` fragments). The
    multi-part case is the one where a naive raw-chunk-vector recompute diverges
    from the section-vector representation a full rebuild uses.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, body: str) -> Path:
        p = self.docs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        return p

    def _build(self) -> None:
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ):
            indexer.build_index(self.cfg)

    def _delta(self, path: Path) -> dict:
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ), mock.patch.object(
            indexer, "_embedder_providers", return_value=["CPUExecutionProvider"]
        ):
            return indexer.delta_update_for_file(self.cfg, path)

    def _full_rebuild_protos_for_current_disk(self) -> object:
        """Full `build_index` of the current on-disk corpus into a SEPARATE db;
        returns its persisted prototypes (the equivalence reference).
        """
        ref_cfg = replace(self.cfg, index_path=self.repo / "ref-index.db")
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ):
            indexer.build_index(ref_cfg)
        return _stored_prototypes(ref_cfg.index_path)

    def _full_rebuild_facet_cols_for_current_disk(self) -> dict[str, tuple]:
        """Full `build_index` of the current on-disk corpus into a SEPARATE db;
        returns EVERY chunk's full facet column tuple (the gold-standard
        equivalence reference for the whole corpus, not just the prototypes).
        """
        ref_cfg = replace(self.cfg, index_path=self.repo / "ref-cols-index.db")
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ):
            indexer.build_index(ref_cfg)
        return _all_chunk_facet_cols(ref_cfg.index_path)

    # ------------------------------------------------------------------
    # single-chunk labeled section added via delta
    # ------------------------------------------------------------------

    def test_single_chunk_exemplar_added_matches_full_rebuild(self) -> None:
        # Seed: a rule + a trap (>=2 routable classes so prototypes build).
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._build()

        # Delta-add a NEW single-chunk decision doc → exemplar set changes.
        new_doc = self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        r = self._delta(new_doc)
        self.assertEqual(r["action"], "created")

        delta_protos = _stored_prototypes(self.cfg.index_path)
        full_protos = self._full_rebuild_protos_for_current_disk()
        self.assertEqual(set(delta_protos.classes), {"decision", "rule", "trap"})
        ma, mb = _aligned_matrices(delta_protos, full_protos)
        self.assertTrue(
            np.allclose(ma, mb, atol=1e-6),
            "delta prototypes diverge from a full rebuild of the same corpus",
        )

    def test_frontmatter_type_flip_on_unchanged_section_recomputes(self) -> None:
        # A frontmatter `type:` add is a CONTENT-stable edit (frontmatter is
        # stripped before chunking, so the chunk id is unchanged), yet it flips
        # the section's DETERMINISTIC content_type NULL -> decision. The
        # exemplar set changed, so prototypes must auto-repair to match a full
        # rebuild — even though zero chunks were inserted or deleted.
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        # A plain note that abstains (no deterministic label) at first build.
        note = self._write("notes/freeform.md", f"## N\n\n{_DECISION_BODY}\n")
        self._build()

        note.write_text(
            f"---\ntype: decision\n---\n\n## N\n\n{_DECISION_BODY}\n",
            encoding="utf-8",
        )
        r = self._delta(note)
        # Content unchanged → the chunk is reused, not re-inserted.
        self.assertEqual(r["inserted"], 0)
        self.assertEqual(r["deleted"], 0)

        delta_protos = _stored_prototypes(self.cfg.index_path)
        full_protos = self._full_rebuild_protos_for_current_disk()
        # The note now counts as a decision exemplar in both paths.
        self.assertIn("decision", delta_protos.classes)
        ma, mb = _aligned_matrices(delta_protos, full_protos)
        self.assertTrue(
            np.allclose(ma, mb, atol=1e-6),
            "frontmatter-flip delta prototypes diverge from a full rebuild",
        )

    # ------------------------------------------------------------------
    # multi-part labeled section added via delta (the representation gate)
    # ------------------------------------------------------------------

    def _long_decision_body(self) -> str:
        # One H2 section whose body exceeds MAX_SECTION_CHARS (6000) so the
        # parser splits it into >=2 `(part N/M)` chunks, all path-labeled
        # 'decision'. Distinct sentences per region so the parts (and the
        # reassembled whole) get distinct content-sensitive embeddings.
        filler = " ".join(
            f"We chose approach alpha-{i} over beta-{i} for a decision recorded here."
            for i in range(220)
        )
        return f"## Long Decision\n\n{filler}\n"

    def test_multipart_exemplar_added_matches_full_rebuild(self) -> None:
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._build()

        long_doc = self._write("decisions/long.md", self._long_decision_body())
        r = self._delta(long_doc)
        self.assertEqual(r["action"], "created")
        # Pre-condition: the decision section really did split into >1 chunk.
        n_decision_chunks = self._count_decision_chunks()
        self.assertGreater(
            n_decision_chunks, 1,
            "fixture must split the decision body into multiple parts",
        )

        delta_protos = _stored_prototypes(self.cfg.index_path)
        full_protos = self._full_rebuild_protos_for_current_disk()
        self.assertEqual(set(delta_protos.classes), {"decision", "rule", "trap"})
        ma, mb = _aligned_matrices(delta_protos, full_protos)
        self.assertTrue(
            np.allclose(ma, mb, atol=1e-6),
            "multi-part delta prototypes diverge from a full rebuild "
            "(section-vector representation not preserved)",
        )

    def _count_decision_chunks(self) -> int:
        conn = sqlite3.connect(str(self.cfg.index_path))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE content_type = 'decision'"
            ).fetchone()[0]
        finally:
            conn.close()

    def test_mutation_raw_chunk_vectors_fail_multipart(self) -> None:
        # MUTATION-CHECK: a recompute that builds the decision centroid from raw
        # CHUNK vectors (mean of each part's stored vector) instead of the
        # reassembled SECTION vector must NOT match the full rebuild — proving
        # the multi-part case actually exercises the section-vector path.
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._build()
        long_doc = self._write("decisions/long.md", self._long_decision_body())
        self._delta(long_doc)
        self.assertGreater(self._count_decision_chunks(), 1)

        full_protos = self._full_rebuild_protos_for_current_disk()

        # Build the BUGGY prototypes: group deterministic exemplars but use each
        # chunk's raw stored vector (no section reassembly / re-embed). open_db
        # (not sqlite3.connect) so the vec0 extension is loaded for the JOIN.
        conn = storage.open_db(str(self.cfg.index_path))
        try:
            stored = indexer._read_existing_embeddings(
                conn,
                embedder_model=self.cfg.embedder_model,
                embed_dim=storage.infer_embed_dim(self.cfg.embedder_model),
            )
            rows = conn.execute(
                "SELECT id, content_type FROM chunks "
                "WHERE content_type IS NOT NULL AND facet_confidence IS NULL"
            ).fetchall()
        finally:
            conn.close()
        labeled_raw: dict[str, list] = {}
        for r in rows:
            if r["content_type"] in fc.ROUTABLE_CLASSES and r["id"] in stored:
                labeled_raw.setdefault(r["content_type"], []).append(
                    np.asarray(stored[r["id"]], dtype=np.float64)
                )
        buggy = fc.build_prototypes_from_vectors(
            labeled_raw, embedder_model=self.cfg.embedder_model
        )
        ma, mb = _aligned_matrices(buggy, full_protos)
        self.assertFalse(
            np.allclose(ma, mb, atol=1e-6),
            "raw-chunk-vector recompute unexpectedly matched the full rebuild; "
            "the multi-part section-vector path is not being exercised",
        )

    # ------------------------------------------------------------------
    # non-exemplar-changing delta must NOT recompute (no embedder load)
    # ------------------------------------------------------------------

    def _record_kind_for(self, source_rel: str) -> str | None:
        conn = sqlite3.connect(str(self.cfg.index_path))
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute(
                "SELECT record_kind FROM chunks "
                "WHERE replace(source_path, '\\', '/') = ?",
                (source_rel,),
            ).fetchone()
            return r["record_kind"] if r else None
        finally:
            conn.close()

    def test_delta_added_lessons_archive_stamps_learning(self) -> None:
        # End-to-end delta path + the archive-seed fix in ONE test: the lessons
        # compactor writes logs/archive/lessons-YYYY-MM.md, which reaches the
        # index via delta_update_for_file. The basename-anchored seed must stamp
        # record_kind='learning' there (a 'logs/lessons' substring would miss the
        # 'archive/' segment -> NULL -> unreachable by recall_lessons).
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._build()

        archive = self._write(
            "agents/logs/archive/lessons-2026-03.md",
            "## L\n\nTRAP: always batch the writes for throughput.\n",
        )
        r = self._delta(archive)
        self.assertEqual(r["action"], "created")
        self.assertEqual(
            self._record_kind_for("docs/agents/logs/archive/lessons-2026-03.md"),
            "learning",
            "delta-added lessons-archive chunk must seed record_kind=learning",
        )

    def test_body_only_edit_does_not_recompute_or_load_embedder(self) -> None:
        # Seed a labeled corpus + an UNLABELED doc. Editing only the unlabeled
        # doc's body leaves the deterministic-exemplar set identical → the
        # prototype recompute must NOT fire. We assert recompute is not called.
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        plain = self._write("notes/plain.md", f"## N\n\n{_ABSTAIN_BODY}\n")
        self._build()

        before = _meta(self.cfg.index_path, "facet_prototypes")
        plain.write_text(
            f"## N\n\n{_ABSTAIN_BODY} The river was calm and the picnic pleasant.\n",
            encoding="utf-8",
        )
        with mock.patch.object(
            indexer, "recompute_prototypes_from_index"
        ) as recompute_spy, mock.patch.object(
            indexer, "_reclassify_non_deterministic_against_prototypes"
        ) as reclassify_spy:
            r = self._delta(plain)
        self.assertEqual(r["action"], "modified")
        recompute_spy.assert_not_called()
        # The corpus-wide re-classify is the precise entry the task names: a
        # non-exemplar-changing delta must not enter it (no corpus-wide cosine
        # pass, no embedder load for re-classification).
        reclassify_spy.assert_not_called()
        # Prototypes meta is untouched by a non-exemplar-changing delta.
        self.assertEqual(_meta(self.cfg.index_path, "facet_prototypes"), before)


class DeltaCorpusReclassifyTests(unittest.TestCase):
    """A delta that changes the deterministic-exemplar set re-classifies the
    WHOLE corpus's non-deterministic chunks against the recomputed prototypes,
    so every chunk's facet columns equal a full rebuild of the identical final
    corpus — not merely the prototypes.

    Predictable transitions (flip, abstain-recovery, deterministic-unchanged)
    use the axis-aligned keyword embedder so the destination class is exact; the
    multi-part re-embed case uses the content-sensitive embedder and asserts
    column equivalence against a full rebuild (it cannot pre-predict the class,
    but it guards the section-reassembly representation a keyword embedder
    masks).
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, body: str) -> Path:
        p = self.docs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        return p

    def _build_kw(self) -> None:
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)

    def _delta_kw(self, path: Path) -> dict:
        with mock.patch.object(
            indexer, "make_embedder", return_value=_FakeEmbedder()
        ), mock.patch.object(
            indexer, "_embedder_providers", return_value=["CPUExecutionProvider"]
        ):
            return indexer.delta_update_for_file(self.cfg, path)

    def _full_rebuild_cols_kw(self, index_name: str) -> dict[str, tuple]:
        ref_cfg = replace(self.cfg, index_path=self.repo / index_name)
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(ref_cfg)
        return _all_chunk_facet_cols(ref_cfg.index_path)

    def _row_for(self, db_path: Path, source_rel: str) -> tuple:
        """The single chunk's facet tuple for a one-section doc, by source_path."""
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            r = conn.execute(
                "SELECT content_type, lifecycle_state, authority, "
                "facet_confidence, action_vector, corpus_date FROM chunks "
                "WHERE replace(source_path, '\\', '/') = ?",
                (source_rel,),
            ).fetchone()
            assert r is not None, f"no chunk for {source_rel}"
            return tuple(r)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # GOLD STANDARD: full chunk-facet-column equivalence vs a full rebuild,
    # covering a classified→abstain FLIP on a chunk in a DIFFERENT file than the
    # delta target (the corpus-wide / "other files' chunks" case), plus a
    # deterministic chunk that must stay untouched.
    # ------------------------------------------------------------------

    def test_classified_chunk_flips_to_abstain_matches_full_rebuild(self) -> None:
        # Seed 3 routable classes so the note classifies, then DELETE the
        # decision exemplar via a delta → prototypes drop to {rule, trap} → the
        # note's decision-keyword vector scores 0 against both → abstains.
        decision_doc = self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        # A note in a SEPARATE file that classifies to 'decision' on first build.
        note = self._write("notes/freeform.md", f"## N\n\n{_CLASSIFY_BODY}\n")
        self._build_kw()

        note_rel = "docs/notes/freeform.md"
        self.assertEqual(self._row_for(self.cfg.index_path, note_rel)[0], "decision")

        # Delete the only decision exemplar → exemplar set shrinks to 2 classes.
        # Every non-deterministic section here is single-chunk, so the corpus-
        # wide re-classify must reuse stored vectors and NOT load the embedder
        # (the cost contract: re-embed only for multi-part sections). The delete
        # path also inserts nothing, so a make_embedder call could only come
        # from the re-classify.
        decision_doc.unlink()
        with mock.patch.object(
            indexer, "make_embedder", side_effect=AssertionError(
                "embedder loaded during a single-chunk-only re-classify"
            )
        ), mock.patch.object(
            indexer, "_embedder_providers", return_value=["CPUExecutionProvider"]
        ):
            r = indexer.delta_update_for_file(self.cfg, decision_doc)
        self.assertEqual(r["action"], "deleted")

        # The note (a DIFFERENT file, untouched by the delta) must now abstain.
        note_cols = self._row_for(self.cfg.index_path, note_rel)
        self.assertIsNone(note_cols[0], "cross-file note did not re-classify to abstain")

        # GOLD STANDARD: every chunk's full facet column tuple equals a full
        # rebuild of the identical final corpus.
        delta_cols = _all_chunk_facet_cols(self.cfg.index_path)
        full_cols = self._full_rebuild_cols_kw("ref-flip.db")
        self.assertEqual(delta_cols, full_cols)

    def test_flip_invalidates_facet_cache_via_facets_restamped(self) -> None:
        # The cross-file flip moves a FILTER column (content_type) on a chunk the
        # delta did not insert/delete; the watcher's facet-rowid cache would go
        # stale without the corpus-wide facets_restamped extension.
        decision_doc = self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._write("notes/freeform.md", f"## N\n\n{_CLASSIFY_BODY}\n")
        self._build_kw()

        decision_doc.unlink()
        r = self._delta_kw(decision_doc)
        self.assertTrue(
            r["facets_restamped"],
            "a cross-file content_type flip must raise facets_restamped",
        )

    def test_mutation_prototype_only_self_heal_fails_flip(self) -> None:
        # MUTATION-CHECK: stub the corpus-wide re-classify (the current
        # prototype-only auto-repair). The cross-file note keeps its stale
        # 'decision' label while a full rebuild shows abstain → the gold-standard
        # equivalence MUST break, proving the re-classify is load-bearing.
        decision_doc = self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        note = self._write("notes/freeform.md", f"## N\n\n{_CLASSIFY_BODY}\n")
        self._build_kw()
        note_rel = "docs/notes/freeform.md"

        decision_doc.unlink()
        with mock.patch.object(
            indexer,
            "_reclassify_non_deterministic_against_prototypes",
            return_value=False,
        ):
            self._delta_kw(decision_doc)

        # Stale: the note still reads 'decision' (prototypes recomputed, labels
        # not), whereas a full rebuild abstains.
        self.assertEqual(self._row_for(self.cfg.index_path, note_rel)[0], "decision")
        delta_cols = _all_chunk_facet_cols(self.cfg.index_path)
        full_cols = self._full_rebuild_cols_kw("ref-mut.db")
        self.assertNotEqual(
            delta_cols, full_cols,
            "prototype-only auto-repair unexpectedly matched a full rebuild; the "
            "corpus-wide re-classify is not being exercised",
        )

    # ------------------------------------------------------------------
    # abstain → classify recovery (a previously-abstained chunk now classifies)
    # ------------------------------------------------------------------

    def test_abstained_chunk_recovers_classification_matches_full_rebuild(self) -> None:
        # Seed only a trap doc → 1 routable class → no prototypes built → the
        # rule-keyword note abstains. Adding a rule exemplar via delta makes
        # {rule, trap}; the note's rule vector now classifies to 'rule'.
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        note = self._write("notes/freeform.md", f"## N\n\n{_RULE_BODY}\n")
        self._build_kw()

        note_rel = "docs/notes/freeform.md"
        # <2 classes at first build → no prototypes → note abstains.
        self.assertFalse(_meta(self.cfg.index_path, "facet_prototypes"))
        self.assertIsNone(self._row_for(self.cfg.index_path, note_rel)[0])

        new_rule = self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        r = self._delta_kw(new_rule)
        self.assertEqual(r["action"], "created")

        # The previously-abstained note (different file) now classifies to rule.
        note_cols = self._row_for(self.cfg.index_path, note_rel)
        self.assertEqual(note_cols[0], "rule", "abstained note did not recover")
        self.assertIsNotNone(note_cols[3], "recovered note must carry a confidence")

        delta_cols = _all_chunk_facet_cols(self.cfg.index_path)
        full_cols = self._full_rebuild_cols_kw("ref-recover.db")
        self.assertEqual(delta_cols, full_cols)

    # ------------------------------------------------------------------
    # deterministic chunk untouched by the corpus-wide re-classify
    # ------------------------------------------------------------------

    def test_deterministic_chunk_untouched_by_reclassify(self) -> None:
        # A path-labeled rule doc is a deterministic exemplar (content_type set,
        # facet_confidence NULL). The corpus-wide re-classify only touches
        # non-deterministic chunks, so its columns must be byte-identical
        # pre/post a delta that does change the exemplar set elsewhere.
        rule_doc = self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        self._build_kw()

        rule_rel = "docs/rules/coding.md"
        before = self._row_for(self.cfg.index_path, rule_rel)
        self.assertEqual((before[0], before[3]), ("rule", None))

        # Add a decision exemplar elsewhere → exemplar set changes → re-classify
        # fires; the deterministic rule chunk must be left exactly as-is.
        new_dec = self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._delta_kw(new_dec)

        after = self._row_for(self.cfg.index_path, rule_rel)
        self.assertEqual(before, after, "deterministic chunk was mutated by re-classify")

    # ------------------------------------------------------------------
    # multi-part NON-DETERMINISTIC section: the re-embed representation path
    # ------------------------------------------------------------------

    def _long_shared_body(self) -> str:
        # One H2 section > MAX_SECTION_CHARS (6000) so the parser splits it into
        # >=2 `(part N/M)` chunks. Written byte-identically into BOTH a non-
        # deterministic note and a deterministic decision exemplar: under the
        # content-sensitive embedder identical text → identical vector, so the
        # note's reassembled SECTION vector equals the single decision exemplar's
        # centroid (cosine 1.0). That makes the re-embed representation load-
        # bearing — a bug that reused a single part's stored vector instead of
        # the reassembled section would drop the cosine and the note would
        # abstain / diverge from a full rebuild.
        filler = " ".join(
            f"A long passage of prose for section reassembly, paragraph {i} here."
            for i in range(220)
        )
        return f"## Long Section\n\n{filler}\n"

    def _build_cs(self) -> None:
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ):
            indexer.build_index(self.cfg)

    def _delta_cs(self, path: Path) -> dict:
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ), mock.patch.object(
            indexer, "_embedder_providers", return_value=["CPUExecutionProvider"]
        ):
            return indexer.delta_update_for_file(self.cfg, path)

    def _full_rebuild_cols_cs(self, index_name: str) -> dict[str, tuple]:
        ref_cfg = replace(self.cfg, index_path=self.repo / index_name)
        with mock.patch.object(
            indexer, "make_embedder", return_value=_ContentSensitiveEmbedder()
        ):
            indexer.build_index(ref_cfg)
        return _all_chunk_facet_cols(ref_cfg.index_path)

    def _count_chunks_for(self, source_rel: str) -> int:
        conn = sqlite3.connect(str(self.cfg.index_path))
        try:
            return conn.execute(
                "SELECT COUNT(*) FROM chunks "
                "WHERE replace(source_path, '\\', '/') = ?",
                (source_rel,),
            ).fetchone()[0]
        finally:
            conn.close()

    def test_multipart_nondeterministic_reclassify_matches_full_rebuild(self) -> None:
        # Exercises the re-embed representation path: the multi-part non-
        # deterministic note shares a byte-identical body with the single
        # decision exemplar, so its reassembled section vector == the decision
        # centroid (cosine 1.0) and it classifies to 'decision' after the delta.
        # A keyword embedder would mask this (same keyword → same vector
        # regardless of split); the content-sensitive embedder makes the
        # reassembly genuinely load-bearing.
        shared = self._long_shared_body()
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        # Multi-part NON-deterministic note in a file the delta won't touch.
        # At build 1 only {trap} is routable → no prototypes → guaranteed
        # abstain (independent of any cosine threshold).
        long_note = self._write("notes/long.md", shared)
        self._build_cs()
        long_rel = "docs/notes/long.md"
        self.assertGreater(
            self._count_chunks_for(long_rel), 1,
            "fixture must split the long note into multiple parts",
        )
        self.assertFalse(_meta(self.cfg.index_path, "facet_prototypes"))
        self.assertIsNone(self._row_for(self.cfg.index_path, long_rel)[0])

        # Add a multi-part decision exemplar (path-labeled) with the SAME body →
        # classes {trap, decision}; the decision centroid == embed(shared). The
        # corpus-wide re-classify re-embeds the note's reassembled section →
        # cosine 1.0 to decision → it classifies to 'decision'.
        new_dec = self._write("decisions/long.md", shared)
        self._delta_cs(new_dec)
        self.assertEqual(
            self._row_for(self.cfg.index_path, long_rel)[0], "decision",
            "the multi-part note's reassembled section vector did not classify "
            "to decision (re-embed representation not preserved)",
        )

        # GOLD STANDARD: the whole corpus's facet columns equal a full rebuild,
        # including the re-embedded multi-part section.
        delta_cols = _all_chunk_facet_cols(self.cfg.index_path)
        full_cols = self._full_rebuild_cols_cs("ref-multipart.db")
        self.assertEqual(delta_cols, full_cols)

    # ------------------------------------------------------------------
    # multi-part section whose DB rowid order disagrees with part order
    # (a partial-part delta re-insert) — the reassembly-ordering gate
    # ------------------------------------------------------------------

    def _two_part_body(self, marker: str) -> str:
        # One level-2-heading section > MAX_SECTION_CHARS (6000) so it splits into
        # exactly two `(part N/M)` chunks with DISTINCT content per part (alpha
        # region first, omega region second), so reassembling the parts in the
        # wrong order produces different text. `marker` is a fixed-length token
        # placed early in part 1 (far from the ~6000-char cut and its overlap
        # zone): swapping it for another same-length token re-embeds ONLY part 1
        # (part 2's text is byte-identical), so a delta re-inserts exactly one
        # part — the lever that makes `ORDER BY rowid` disagree with part order.
        head = f"Region alpha opens with the {marker} token recorded for ordering."
        alpha = " ".join(
            f"Alpha paragraph {i} discussing the early region of this section."
            for i in range(60)
        )
        omega = " ".join(
            f"Omega paragraph {i} discussing the late region of this section."
            for i in range(60)
        )
        body = f"{head} {alpha} {omega}"
        # Guard the fixture's premise: the body must actually exceed the split
        # threshold (otherwise it stays single-part and the test is vacuous).
        assert len(body) > 6000, "fixture body must exceed MAX_SECTION_CHARS"
        return f"## Shared Section\n\n{body}\n"

    def _note_chunks_by_rowid(self, source_rel: str) -> list[str]:
        """The note's section_path values in DB rowid order — the order the
        corpus-wide re-classify reads them in before reassembly."""
        conn = sqlite3.connect(str(self.cfg.index_path))
        conn.row_factory = sqlite3.Row
        try:
            return [
                r["section_path"]
                for r in conn.execute(
                    "SELECT section_path FROM chunks "
                    "WHERE replace(source_path, '\\', '/') = ? ORDER BY rowid",
                    (source_rel,),
                )
            ]
        finally:
            conn.close()

    def test_partial_part_reinsert_reclassify_matches_full_rebuild(self) -> None:
        # The reassembly-ORDER gate. A multi-part non-deterministic note has its
        # FIRST part re-inserted by a delta (length-preserving marker swap), so
        # the changed part gets a NEW higher rowid while the unchanged part keeps
        # its OLD lower one → `ORDER BY rowid` yields the parts reversed. The
        # corpus-wide re-classify must still reassemble in PART order so the
        # note's section vector matches a full rebuild of the identical corpus.
        #
        # The note's FINAL body is byte-identical to a multi-part decision
        # exemplar, so under correct part order the reassembled section vector
        # equals the decision centroid (cosine 1.0 → classifies 'decision');
        # under scrambled rowid order it diverges → abstains / wrong vector.
        first_body = self._two_part_body("AAAA")
        final_body = self._two_part_body("BBBB")
        long_rel = "docs/notes/long.md"

        # Build 1: only {trap} routable → no prototypes → the note abstains.
        self._write("errors-resolved.md", f"## E\n\n{_TRAP_BODY}\n")
        note = self._write("notes/long.md", first_body)
        self._build_cs()
        self.assertGreater(
            self._count_chunks_for(long_rel), 1,
            "fixture must split the note into multiple parts",
        )
        # Sanity: parser order == part order at build time.
        self.assertEqual(
            self._note_chunks_by_rowid(long_rel),
            ["## Shared Section (part 1/2)", "## Shared Section (part 2/2)"],
        )

        # Delta 1: length-preserving edit of part 1 only. Re-inserts exactly one
        # part (the first) and leaves part 2 byte-identical → rowid order now
        # disagrees with part order. No exemplar change → no corpus re-classify.
        note.write_text(final_body, encoding="utf-8")
        r1 = self._delta_cs(note)
        self.assertEqual(r1["inserted"], 1, "exactly one part must re-insert")
        self.assertEqual(r1["deleted"], 1, "exactly one part must be replaced")
        # Proof the scramble actually happened: rowid order is now REVERSED.
        self.assertEqual(
            self._note_chunks_by_rowid(long_rel),
            ["## Shared Section (part 2/2)", "## Shared Section (part 1/2)"],
            "delta must reverse rowid order vs part order for the gate to bite",
        )

        # Delta 2: add a multi-part decision exemplar whose body == the note's
        # FINAL body → exemplar set changes → corpus-wide re-classify fires and
        # reads the note `ORDER BY rowid` (scrambled). Correct part-ordered
        # reassembly → cosine 1.0 to the decision centroid → note classifies
        # 'decision'. Trusting rowid order reassembles the wrong text → divergence.
        new_dec = self._write("decisions/long.md", final_body)
        self._delta_cs(new_dec)
        self.assertEqual(
            self._row_for(self.cfg.index_path, long_rel)[0], "decision",
            "scrambled-rowid reassembly did not match the full-rebuild section "
            "vector (multi-part order not canonical)",
        )

        # GOLD STANDARD: every chunk's full facet column tuple equals a full
        # rebuild of the identical final corpus. This is what FAILS when the
        # reassembly trusts rowid/input order and PASSES once it sorts by part.
        delta_cols = _all_chunk_facet_cols(self.cfg.index_path)
        full_cols = self._full_rebuild_cols_cs("ref-partial-part.db")
        self.assertEqual(delta_cols, full_cols)


class EmptyRebuildClearsPrototypesTests(unittest.TestCase):
    """An allowed zero-chunk rebuild must clear the facet_prototypes meta.

    `reset_corpus` wipes chunks but not daecore_meta, and the empty-corpus
    early-return path skips the populated path's prototype (over)write. Without
    an explicit clear, a later delta would load centroids describing a corpus
    that no longer exists.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        self.docs = self.repo / "docs"
        self.docs.mkdir(parents=True, exist_ok=True)
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, body: str) -> None:
        p = self.docs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    def test_allowed_empty_rebuild_clears_stale_prototypes(self) -> None:
        import os

        # Seed a 2-class corpus so prototypes are persisted.
        self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)
        self.assertTrue(_meta(self.cfg.index_path, "facet_prototypes"))

        # Remove every source file, then do an ALLOWED empty rebuild (the guard
        # would otherwise raise EmptyRebuildError against the populated index).
        for rel in ("decisions/0001.md", "rules/coding.md"):
            (self.docs / rel).unlink()
        with mock.patch.dict(os.environ, {"DAECORE_ALLOW_EMPTY_REBUILD": "1"}), \
                mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            result = indexer.build_index(self.cfg)
        self.assertEqual(result["chunk_count"], 0)

        # The empty index must carry NO centroids (committed — set_meta does not
        # self-commit, and this is outside the populated path's transaction).
        self.assertFalse(
            _meta(self.cfg.index_path, "facet_prototypes"),
            "an allowed empty rebuild left stale facet_prototypes behind",
        )

    def test_mutation_skipping_clear_leaves_stale_prototypes(self) -> None:
        # MUTATION-CHECK: if the empty-path clear+commit is removed, the prior
        # build's prototypes survive in the now-empty index. We simulate the
        # pre-fix behavior by asserting that the meta a populated build wrote is
        # exactly what would persist WITHOUT the clear — i.e. the clear is the
        # only thing emptying it. Done by patching set_meta to a no-op for the
        # 'facet_prototypes' key during the empty rebuild and confirming the old
        # value would then survive.
        import os

        self._write("decisions/0001.md", f"## D\n\n{_DECISION_BODY}\n")
        self._write("rules/coding.md", f"## R\n\n{_RULE_BODY}\n")
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)
        before = _meta(self.cfg.index_path, "facet_prototypes")
        self.assertTrue(before)

        for rel in ("decisions/0001.md", "rules/coding.md"):
            (self.docs / rel).unlink()

        real_set_meta = storage.set_meta

        def _skip_proto_clear(conn, key, value):
            # Drop only the empty-path prototype clear; everything else stands.
            if key == "facet_prototypes" and value == "":
                return
            return real_set_meta(conn, key, value)

        with mock.patch.dict(os.environ, {"DAECORE_ALLOW_EMPTY_REBUILD": "1"}), \
                mock.patch.object(storage, "set_meta", _skip_proto_clear), \
                mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)

        # Without the clear, the stale prototypes survive the empty rebuild.
        self.assertEqual(_meta(self.cfg.index_path, "facet_prototypes"), before)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
