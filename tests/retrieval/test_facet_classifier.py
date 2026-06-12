"""Unit tests for the deterministic facet classifier."""
from __future__ import annotations

import pytest

from daecore.config.schema import OverrideConfig, RootConfig
from daecore.retrieval import facet_classifier as fc


class TestLabelSection:
    def test_decisions_path(self):
        assert fc.label_section("docs/decisions/0001-foo.md", "x") == "decision"

    def test_rules_path(self):
        assert fc.label_section(".agent/rules/code-health.md", "x") == "rule"
        assert fc.label_section("some/dir/RULES.md", "x") == "rule"

    def test_errors_resolved_is_trap(self):
        assert fc.label_section("docs/agents/logs/errors-resolved.md", "x") == "trap"

    def test_lessons_prefix_trap_and_pattern_both_return_trap(self):
        # PATTERN and REVIEW_PATTERN lessons entries route to 'trap' (not 'pattern')
        # because all learned generalizations share the trap facet.
        lessons = "docs/agents/logs/lessons.md"
        assert fc.label_section(lessons, "TRAP (2026-01-01): ...") == "trap"
        assert fc.label_section(lessons, "PATTERN: reusable ...") == "trap"
        assert fc.label_section(lessons, "REVIEW_PATTERN: ...") == "trap"

    def test_lessons_archive_path_classifies_by_prefix(self):
        # label_section must also reach the production archive shape
        # (logs/archive/lessons-YYYY-MM.md) — all prefixed entries map to 'trap'.
        archive = "docs/agents/logs/archive/lessons-2026-03.md"
        assert fc.label_section(archive, "TRAP (2026-03-01): ...") == "trap"
        assert fc.label_section(archive, "PATTERN: reusable ...") == "trap"

    def test_rfcs_path_returns_design(self):
        assert fc.label_section("docs/daecore/rfcs/semantic-routing.md", "x") == "design"

    def test_no_signal_returns_none(self):
        assert fc.label_section("docs/random/notes.md", "anything") is None
        assert fc.label_section(None, "") is None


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

    def test_frontmatter_constraint_folds_to_rule(self):
        # 'constraint' is a sub-slice of 'rule'; it must fold at stamp time.
        r = fc.resolve_deterministic_facets("docs/x.md", "## H", "b", {"type": "constraint"}, [])
        assert (r.content_type, r.source) == ("rule", "frontmatter")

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
        assert r.content_type == "rule"

    def test_authority_from_root_longest_match(self):
        roots = [RootConfig(path="docs", authority="canonical"),
                 RootConfig(path="docs/daecore", authority="local")]
        r = fc.resolve_deterministic_facets("docs/daecore/rfcs/x.md", "## H", "b", {}, [], roots)
        assert r.authority == "local"
        r2 = fc.resolve_deterministic_facets("docs/decisions/y.md", "## H", "b", {}, [], roots)
        assert r2.authority == "canonical"

    def test_root_authority_below_frontmatter_and_override(self):
        roots = [RootConfig(path="docs", authority="canonical")]
        r = fc.resolve_deterministic_facets("docs/x.md", "## H", "b", {"authority": "local"}, [], roots)
        assert r.authority == "local"
        ov = OverrideConfig(path_glob="docs/**", authority="imported")
        r2 = fc.resolve_deterministic_facets("docs/x.md", "## H", "b", {"authority": "local"}, [ov], roots)
        assert r2.authority == "imported"

    def test_no_root_match_yields_none_authority(self):
        roots = [RootConfig(path="docs", authority="canonical")]
        r = fc.resolve_deterministic_facets("other/x.md", "## H", "b", {}, [], roots)
        assert r.authority is None
