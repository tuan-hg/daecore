"""Unit tests for the embedding-prototype facet classifier (no real model)."""
from __future__ import annotations

import numpy as np
import pytest

from daecore.config.schema import OverrideConfig, RootConfig
from daecore.retrieval import facet_classifier as fc

# Deterministic 3-d toy embedding space: trap on axis 0, decision on axis 1.
_VECS = {
    "trap one": [1.0, 0.0, 0.0],
    "trap two": [0.9, 0.1, 0.0],
    "dec one": [0.0, 1.0, 0.0],
    "dec two": [0.1, 0.9, 0.0],
    "q_trap": [0.95, 0.05, 0.0],     # clearly trap
    "q_ambiguous": [0.7, 0.7, 0.0],  # equidistant → abstain (margin)
    "q_orthogonal": [0.0, 0.0, 1.0],  # near nothing → abstain
    "q_weak": [0.2, 0.1, 0.97],      # top1≈0.2 < min_confidence → abstain despite margin
}


def _fake_embed(texts):
    return np.asarray([_VECS[t] for t in texts], dtype=np.float64)


def _prototypes():
    return fc.build_prototypes(
        {"trap": ["trap one", "trap two"], "decision": ["dec one", "dec two"]},
        _fake_embed,
        embedder_model="toy",
    )


class TestLabelSection:
    def test_decisions_path(self):
        assert fc.label_section("docs/decisions/0001-foo.md", "x") == "decision"

    def test_rules_path(self):
        assert fc.label_section(".agent/rules/code-health.md", "x") == "rule"
        assert fc.label_section("some/dir/RULES.md", "x") == "rule"

    def test_errors_resolved_is_trap(self):
        assert fc.label_section("docs/agents/logs/errors-resolved.md", "x") == "trap"

    def test_lessons_prefix_trap_vs_pattern(self):
        lessons = "docs/agents/logs/lessons.md"
        assert fc.label_section(lessons, "TRAP (2026-01-01): ...") == "trap"
        assert fc.label_section(lessons, "PATTERN: reusable ...") == "pattern"
        assert fc.label_section(lessons, "REVIEW_PATTERN: ...") == "pattern"

    def test_lessons_archive_path_classifies_by_prefix(self):
        # label_section must also reach the production archive shape
        # (logs/archive/lessons-YYYY-MM.md), else archive entries get a NULL
        # content_type. Same root gap as label_record_kind.
        archive = "docs/agents/logs/archive/lessons-2026-03.md"
        assert fc.label_section(archive, "TRAP (2026-03-01): ...") == "trap"
        assert fc.label_section(archive, "PATTERN: reusable ...") == "pattern"

    def test_no_signal_returns_none(self):
        assert fc.label_section("docs/random/notes.md", "anything") is None
        assert fc.label_section(None, "") is None


class TestBuildPrototypes:
    def test_centroids_are_l2_normed_and_aligned(self):
        protos = _prototypes()
        assert protos.classes == ("trap", "decision")
        assert protos.counts == {"trap": 2, "decision": 2}
        assert protos.dim == 3
        assert protos.embedder_model == "toy"
        norms = np.linalg.norm(protos.matrix, axis=1)
        assert np.allclose(norms, 1.0)

    def test_empty_class_is_dropped(self):
        protos = fc.build_prototypes(
            {"trap": ["trap one"], "pattern": [], "decision": []},
            _fake_embed,
        )
        assert protos.classes == ("trap",)

    def test_no_exemplars_raises(self):
        with pytest.raises(ValueError):
            fc.build_prototypes({"trap": [], "pattern": []}, _fake_embed)


class TestLabelRecordKind:
    def test_errors_resolved_is_incident(self):
        assert fc.label_record_kind(
            "docs/agents/logs/errors-resolved.md", "x"
        ) == "incident"

    def test_errors_resolved_archive_is_incident(self):
        # The archive filename keeps the 'errors-resolved' substring, so the
        # seed spans active + archive (the parity baseline does too).
        assert fc.label_record_kind(
            "docs/agents/logs/archive/errors-resolved-2025.md", "x"
        ) == "incident"

    def test_lessons_is_learning_regardless_of_prefix(self):
        lessons = "docs/agents/logs/lessons.md"
        # Unlike label_section (trap vs pattern split), every lessons entry is a
        # learning — trap, pattern, and heuristic all qualify.
        assert fc.label_record_kind(lessons, "TRAP: ...") == "learning"
        assert fc.label_record_kind(lessons, "PATTERN: ...") == "learning"
        assert fc.label_record_kind(lessons, "REVIEW_PATTERN: ...") == "learning"

    def test_lessons_archive_is_learning(self):
        # Production archive shape: logs/archive/lessons-YYYY-MM.md. The
        # 'archive/' segment breaks a 'logs/lessons' substring, so the seed must
        # filename-anchor (basename startswith 'lessons') the way errors anchors
        # on the 'errors-resolved' substring. recall_lessons routes SOLELY by
        # record_kind, so a missed archive = whole-archive under-recall.
        assert fc.label_record_kind(
            "docs/agents/logs/archive/lessons-2026-03.md", "TRAP: ..."
        ) == "learning"

    def test_no_signal_returns_none(self):
        assert fc.label_record_kind("docs/decisions/0001-foo.md", "x") is None
        assert fc.label_record_kind(".agent/rules/code-health.md", "x") is None
        assert fc.label_record_kind("docs/random/notes.md", "anything") is None
        assert fc.label_record_kind(None, "") is None


class TestBuildRecordKindPrototypes:
    def test_record_kinds_constant(self):
        assert fc.RECORD_KINDS == ("incident", "learning")

    def test_build_with_classes_param(self):
        labeled = {
            "incident": np.asarray([[1.0, 0.0], [0.9, 0.1]]),
            "learning": np.asarray([[0.0, 1.0], [0.1, 0.9]]),
        }
        protos = fc.build_prototypes_from_vectors(
            labeled, classes=fc.RECORD_KINDS, embedder_model="toy",
        )
        assert protos.classes == ("incident", "learning")
        assert protos.counts == {"incident": 2, "learning": 2}
        assert np.allclose(np.linalg.norm(protos.matrix, axis=1), 1.0)

    def test_record_kind_key_ignored_under_default_classes(self):
        # Default classes= is ROUTABLE_CLASSES (content_type axis): a record_kind
        # key is dropped unless the caller passes classes=RECORD_KINDS.
        labeled = {
            "trap": np.asarray([[1.0, 0.0]]),
            "incident": np.asarray([[0.0, 1.0]]),
        }
        protos = fc.build_prototypes_from_vectors(labeled)
        assert protos.classes == ("trap",)


class TestCarriedRecordKind:
    """Delta re-classify carry-back gate — what record_kind survives a
    content_type re-stamp, matching a full rebuild of the same corpus.
    """

    def test_deterministic_seed_survives_any_content_type(self):
        # confidence None = deterministic log seed; it fires regardless of
        # content_type, so a re-classified content_type never drops it.
        assert fc.carried_record_kind("incident", None, "decision") == ("incident", None)
        assert fc.carried_record_kind("learning", None, "rule") == ("learning", None)
        assert fc.carried_record_kind("incident", None, None) == ("incident", None)

    def test_embedding_record_kind_survives_experiential_content_type(self):
        # confidence set = embedding-derived; kept while content_type stays in the
        # pollution gate (None or experiential).
        assert fc.carried_record_kind("incident", 0.4, "trap") == ("incident", 0.4)
        assert fc.carried_record_kind("learning", 0.5, "pattern") == ("learning", 0.5)
        assert fc.carried_record_kind("incident", 0.4, None) == ("incident", 0.4)

    def test_embedding_record_kind_dropped_when_content_type_leaves_gate(self):
        # A flip to a confident decision/rule would leave record_kind NULL on a
        # full rebuild, so the embedding-derived value is dropped to match.
        assert fc.carried_record_kind("incident", 0.4, "decision") == (None, None)
        assert fc.carried_record_kind("learning", 0.5, "rule") == (None, None)

    def test_null_stays_null(self):
        assert fc.carried_record_kind(None, None, "decision") == (None, None)
        assert fc.carried_record_kind(None, None, "trap") == (None, None)


class TestClassify:
    def test_confident_section_routes(self):
        res = fc.classify("q_trap", _prototypes(), _fake_embed)
        assert res.content_type == "trap"
        assert res.abstained is False
        assert res.margin >= fc.DEFAULT_MARGIN_THRESHOLD
        assert set(res.scores) == {"trap", "decision"}

    def test_ambiguous_section_abstains(self):
        res = fc.classify("q_ambiguous", _prototypes(), _fake_embed)
        assert res.content_type is None
        assert res.abstained is True
        assert res.margin < fc.DEFAULT_MARGIN_THRESHOLD

    def test_threshold_is_honored(self):
        res = fc.classify("q_ambiguous", _prototypes(), _fake_embed, margin_threshold=0.0)
        assert res.content_type in {"trap", "decision"}
        assert res.abstained is False

    def test_single_class_prototype_abstains(self):
        # A single prototype class can't discriminate (no runner-up to be
        # "nearer" than), so classify abstains — guards a 1-class corpus from
        # stamping everything as the lone class (the prior fail-open).
        protos = fc.build_prototypes({"trap": ["trap one", "trap two"]}, _fake_embed)
        hit = fc.classify("q_trap", protos, _fake_embed)
        assert hit.content_type is None
        assert hit.abstained is True

    def test_weak_top1_abstains_despite_margin(self):
        # top1 cosine ~0.2 < DEFAULT_MIN_CONFIDENCE while the margin clears its
        # threshold: an unrelated section near nothing must not be stamped.
        res = fc.classify("q_weak", _prototypes(), _fake_embed)
        assert res.content_type is None
        assert res.confidence < fc.DEFAULT_MIN_CONFIDENCE
        assert res.margin >= fc.DEFAULT_MARGIN_THRESHOLD


class TestPersistence:
    def test_save_load_round_trip(self, tmp_path):
        protos = _prototypes()
        path = tmp_path / "facet_prototypes.json"
        fc.save_prototypes(path, protos)
        loaded = fc.load_prototypes(path)
        assert loaded.classes == protos.classes
        assert loaded.counts == protos.counts
        assert loaded.embedder_model == protos.embedder_model
        assert loaded.dim == protos.dim
        assert np.allclose(loaded.matrix, protos.matrix)
        a = fc.classify("q_trap", protos, _fake_embed)
        b = fc.classify("q_trap", loaded, _fake_embed)
        assert a.content_type == b.content_type == "trap"

    def test_load_rejects_wrong_schema_version(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"schema_version": 999, "classes": {}}', encoding="utf-8")
        with pytest.raises(ValueError):
            fc.load_prototypes(path)


class TestParseFrontmatter:
    def test_extracts_three_keys_lowercased(self):
        text = "---\ntype: Decision\nstatus: Locked\nauthority: Canonical\n---\n# Body\n"
        assert fc.parse_frontmatter(text) == {
            "type": "decision", "status": "locked", "authority": "canonical",
        }

    def test_no_frontmatter_returns_empty(self):
        assert fc.parse_frontmatter("# Just a heading\nno frontmatter\n") == {}

    def test_quoted_value(self):
        assert fc.parse_frontmatter('---\ntype: "rule"\n---\nx')["type"] == "rule"

    def test_none_and_empty_input(self):
        assert fc.parse_frontmatter(None) == {}
        assert fc.parse_frontmatter("") == {}

    def test_partial_keys_only(self):
        assert fc.parse_frontmatter("---\nstatus: draft\n---\nx") == {"status": "draft"}


class TestDeterministicResolution:
    def test_override_forces_content_type_over_embedding(self):
        # An unconventional layout the path signal can't label; the pin wins.
        ov = OverrideConfig(path_glob="weird/**", content_type="decision")
        r = fc.resolve_deterministic_facets(
            "weird/layout/x.md", "## Anything", "freeform body", {}, [ov]
        )
        assert (r.content_type, r.source) == ("decision", "override")

    def test_override_beats_frontmatter(self):
        ov = OverrideConfig(path_glob="**", content_type="rule")
        r = fc.resolve_deterministic_facets(
            "a/b.md", "## H", "b", {"type": "decision"}, [ov]
        )
        assert (r.content_type, r.source) == ("rule", "override")

    def test_frontmatter_type_beats_path_signal(self):
        # RULES.md path-labels to 'rule'; explicit frontmatter type wins.
        r = fc.resolve_deterministic_facets("x/RULES.md", "## H", "b", {"type": "decision"}, [])
        assert (r.content_type, r.source) == ("decision", "frontmatter")

    def test_path_signal_when_no_override_or_frontmatter(self):
        r = fc.resolve_deterministic_facets("docs/decisions/1.md", "## H", "b", {}, [])
        assert (r.content_type, r.source) == ("decision", "path")

    def test_no_signal_defers_to_classifier(self):
        r = fc.resolve_deterministic_facets("notes/random.md", "## Notes", "prose", {}, [])
        assert r.content_type is None and r.source is None

    def test_invalid_frontmatter_type_ignored(self):
        r = fc.resolve_deterministic_facets("notes/x.md", "## H", "prose", {"type": "bogus"}, [])
        assert r.content_type is None

    def test_heading_locked_sets_active(self):
        r = fc.resolve_deterministic_facets("docs/decisions/1.md", "## Decisions LOCKED", "b", {}, [])
        assert r.lifecycle == "active"

    def test_heading_open_decisions_sets_pending(self):
        r = fc.resolve_deterministic_facets("docs/d/1.md", "## Open decisions", "b", {}, [])
        assert r.lifecycle == "pending_validation"

    def test_frontmatter_status_beats_heading(self):
        r = fc.resolve_deterministic_facets("x.md", "## Locked", "b", {"status": "superseded"}, [])
        assert r.lifecycle == "superseded"

    def test_terminal_keyword_beats_active_in_same_heading(self):
        r = fc.resolve_deterministic_facets("x.md", "## Superseded (was locked)", "b", {}, [])
        assert r.lifecycle == "superseded"

    def test_authority_and_lifecycle_from_override(self):
        ov = OverrideConfig(
            path_glob="**", content_type="decision", authority="canonical", lifecycle="active",
        )
        r = fc.resolve_deterministic_facets("a.md", "## H", "b", {}, [ov])
        assert (r.authority, r.lifecycle) == ("canonical", "active")

    def test_authority_from_frontmatter(self):
        r = fc.resolve_deterministic_facets("a.md", "## H", "b", {"authority": "local"}, [])
        assert r.authority == "local"

    def test_first_matching_override_wins(self):
        first = OverrideConfig(path_glob="docs/**", content_type="rule")
        second = OverrideConfig(path_glob="docs/decisions/**", content_type="decision")
        r = fc.resolve_deterministic_facets("docs/decisions/1.md", "## H", "b", {}, [first, second])
        assert r.content_type == "rule"  # first-match-wins, mirrors exclude_globs

    def test_authority_from_root_longest_match(self):
        roots = [RootConfig(path="docs", authority="canonical"),
                 RootConfig(path="docs/daecore", authority="local")]
        r = fc.resolve_deterministic_facets("docs/daecore/rfcs/x.md", "## H", "b", {}, [], roots)
        assert r.authority == "local"  # nested root beats the broader one
        r2 = fc.resolve_deterministic_facets("docs/decisions/y.md", "## H", "b", {}, [], roots)
        assert r2.authority == "canonical"

    def test_root_authority_below_frontmatter_and_override(self):
        roots = [RootConfig(path="docs", authority="canonical")]
        r = fc.resolve_deterministic_facets("docs/x.md", "## H", "b", {"authority": "local"}, [], roots)
        assert r.authority == "local"  # frontmatter beats root
        ov = OverrideConfig(path_glob="docs/**", authority="imported")
        r2 = fc.resolve_deterministic_facets("docs/x.md", "## H", "b", {"authority": "local"}, [ov], roots)
        assert r2.authority == "imported"  # override beats both

    def test_no_root_match_yields_none_authority(self):
        roots = [RootConfig(path="docs", authority="canonical")]
        r = fc.resolve_deterministic_facets("other/x.md", "## H", "b", {}, [], roots)
        assert r.authority is None
