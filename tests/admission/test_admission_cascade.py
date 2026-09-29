"""Corpus-admission cascade unit + integration tests.

Covers the knowledge-vs-junk gate that replaced the legacy `init --auto`
parser-shape inference probe:

  - Stage-1 (pure-Python, no model): data-dump sniff, location-independent routing,
    and the path-reject of knowledge-shaped test/evaluation fixtures.
  - Stage-2 selective student and Stage-3 in-wheel prototype scorer: admit /
    exclude / uncertain -> admit+flag via a STUB embedder and prototypes (no ONNX,
    so this whole file runs in a normal collected pytest pass), plus the
    embedder-unavailable and embedder-exception fail-open contracts. The retired
    one-class cold-start branch is gone -- the prototype set ships in-wheel.
  - The admission sampler: head + interior windows, capped at the 512-token
    admission budget (decoupled from the retrieval clamp).
  - Authority stamping: `resolve_deterministic_facets` reuse via optional
    roots/overrides; 'unknown' (ranking-neutral) when none are passed.
  - The synthetic-config builder: (dir, ext) grouping, walker-excluded leak
    closure, facet-name preservation.
  - The load-bearing seam: a registered TOML-LESS workspace still indexes its
    knowledge docs (>0 chunks) AND a present daecore.toml still wins (read
    support retained).

A real-embedder Stage-3 test is intentionally NOT here -- the prototype-margin
math is embedder-agnostic and a deterministic stub exercises every branch;
loading the production gte embedder in a multi-test file native-crashes the run.
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.admission.cascade import (
    AdmissionReport,
    FileVerdict,
    build_config_data,
    classify_workspace,
)
from daecore.admission.ignore_policy import _compile_ignore, _is_ignored
from daecore.admission.prototypes import RELEASE_BANDS
from tests.admission._support import (
    _JUNK,
    _KNOW,
    _AbstainingStudent,
    _inject_stub_prototypes,
    _MarkerEmbedder,
    _write,
)

# ---------------------------------------------------------------------------
# Stage-1: data-dump sniff
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("suffix", ["txt", "rst", "adoc", "org"])
def test_uniform_prose_outside_known_roots_is_kept_for_review(tmp_path, suffix):
    # Repeated facts can have perfectly uniform lines. Line shape alone must
    # not erase the document before the semantic gate gets to inspect it.
    body = "\n".join(
        "Keep inspection records for three years. Final approval belongs to the shift lead."
        for _ in range(40)
    )
    name = f"notes.{suffix}"
    _write(tmp_path, name, body)
    report = classify_workspace(
        tmp_path, embed_fn=None, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    assert name not in {v.rel_path for v in report.rejected}
    assert name in {v.rel_path for v in report.unsure}


def test_uniform_numeric_noise_can_still_be_rejected_by_semantic_gate(tmp_path, monkeypatch):
    _inject_stub_prototypes(monkeypatch)
    _write(tmp_path, "table.txt", "\n".join(
        f"row{i:04d},value,2026-06-20,active" for i in range(40)
    ))
    embed = _MarkerEmbedder({"KNOWMARK": _KNOW}, default=_JUNK)
    report = classify_workspace(tmp_path, embed_fn=embed,
        student_model=_AbstainingStudent(), bands=RELEASE_BANDS)
    verdict = next(row for row in report.rejected if row.rel_path == "table.txt")
    assert verdict.stage == "stage3"
    assert any("row0000" in text for batch in embed.calls for text in batch)


def test_useful_prose_under_documentation_root_survives_unavailable_models(tmp_path):
    body = (
        "# Retry policy\n\n"
        "When a downstream call fails we retry with exponential backoff. The\n"
        "first retry waits 200ms, doubling each attempt up to a 5s ceiling.\n\n"
        "## Rationale\n\n"
        "A fixed delay either hammers a struggling dependency or wastes time on\n"
        "a transient blip; backoff adapts to both. Jitter spreads the herd.\n\n"
        "- cap attempts at 5 so a permanently-down dependency surfaces fast\n"
        "- log every retry with the attempt number for incident forensics\n"
    )
    _write(tmp_path, "docs/retry.md", body)
    report = classify_workspace(
        tmp_path, embed_fn=None, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path for v in report.admitted}
    assert "docs/retry.md" in admitted
    v = next(v for v in report.admitted if v.rel_path == "docs/retry.md")
    assert v.stage == "fail-open"
    assert "docs/retry.md" in {item.rel_path for item in report.unsure}


@pytest.mark.parametrize("directory", ["docs", "notes", "records"])
def test_folder_name_cannot_bypass_a_noise_content_decision(tmp_path, monkeypatch, directory):
    _inject_stub_prototypes(monkeypatch)
    path = f"{directory}/output.md"
    _write(tmp_path, path, "JUNK_DOCUMENT temporary waiting output, ready for disposal.\n")
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "JUNK_DOCUMENT": _JUNK}, default=_KNOW,
    )
    report = classify_workspace(tmp_path, embed_fn=embedder,
        student_model=_AbstainingStudent(), bands=RELEASE_BANDS)
    verdict = next(item for item in report.rejected if item.rel_path == path)
    assert verdict.stage == "stage3"


def test_knowledge_shaped_fixture_under_eval_rejected_by_path(tmp_path):
    # The probe's only blind spot: a fixture byte-identical to a real lesson
    # log. It must be rejected BY PATH at the walker, so it never reaches the
    # embedding gate. Same content under docs/ admits.
    lesson_body = (
        "# Lessons\n\n"
        "- TRAP (2026-06-20): a real-looking lesson entry with a root cause and\n"
        "  a fix that reads exactly like a genuine knowledge doc would.\n"
        "- PATTERN (2026-06-20): another plausible reusable-approach entry.\n"
    )
    _write(tmp_path, "eval/fixtures/lessons.md", lesson_body)
    _write(tmp_path, "tests/data/lessons.md", lesson_body)
    _write(tmp_path, "docs/lessons.md", lesson_body)

    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    all_seen = (
        {v.rel_path for v in report.admitted}
        | {v.rel_path for v in report.rejected}
    )
    # The fixture and tests copies are pruned at the walker, so they
    # are neither admitted nor an admission-stage reject -- they never become
    # candidates at all.
    assert "eval/fixtures/lessons.md" not in all_seen
    assert "tests/data/lessons.md" not in all_seen
    # The docs/ copy is admitted.
    assert "docs/lessons.md" in {v.rel_path for v in report.admitted}


def test_multi_ext_discovery_md_txt_jsonl(tmp_path):
    # .md / .txt / .jsonl prose are all discoverable. With no Stage-2 model,
    # dense JSONL fails open for review rather than being rejected by syntax.
    prose = (
        "# Glossary\n\nA careful prose document with several sentences of real\n"
        "explanatory content spread across multiple lines of varying length.\n\n"
        "It continues with a second paragraph to give the sniff enough signal.\n"
    )
    _write(tmp_path, "docs/notes.txt", prose)
    _write(
        tmp_path, "docs/qa.jsonl",
        '{"q": "what is the retry policy and why does it use backoff with jitter"}\n'
        '{"q": "another genuinely prose-shaped question with enough words here"}\n'
        '"a bare string line, not an object, breaking json-per-line density"\n'
        "Some trailing prose that is clearly not a JSON object at all here.\n",
    )
    _write(
        tmp_path, "docs/dump.jsonl",
        "\n".join(f'{{"k": {i}, "v": "x"}}' for i in range(30)),
    )
    report = classify_workspace(
        tmp_path, embed_fn=None, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path for v in report.admitted}
    assert "docs/notes.txt" in admitted
    assert "docs/qa.jsonl" in admitted
    assert "docs/dump.jsonl" in admitted
    assert "docs/dump.jsonl" in {v.rel_path for v in report.unsure}


# ---------------------------------------------------------------------------
# Aligned markdown tables must not read as a machine dump
# ---------------------------------------------------------------------------

def test_is_data_dump_exempts_markdown_table_rows_from_uniformity():
    # Unit-level: the uniformity ratio itself must not count aligned `|`-led
    # table rows -- isolates the sniff-level fix from the Stage-1 order fix
    # below.
    from daecore.admission.cascade import _is_data_dump

    header = "| Package    | Version    | Status    |"
    sep = "| ---------- | ---------- | --------- |"
    rows = "\n".join(
        f"| pkg-{i:02d}      | 1.{i:02d}.0    | supported |" for i in range(18)
    )
    sample = f"{header}\n{sep}\n{rows}\n"
    is_dump, reason = _is_data_dump(sample)
    assert not is_dump, f"aligned table rows must not trip the uniformity sniff: {reason}"


def test_stage1_reviews_aligned_markdown_table_under_documentation_folder(tmp_path):
    # An aligned markdown TABLE (pipe-delimited, column-padded so every row
    # is nearly the same length) reads as "uniform line length" to a naive
    # sniff, but it is prose structure (a compat matrix), not a machine dump.
    # It must not be confidently rejected at Stage-1 (end-to-end).
    header = "| Package    | Version    | Status    |"
    sep = "| ---------- | ---------- | --------- |"
    rows = "\n".join(
        f"| pkg-{i:02d}      | 1.{i:02d}.0    | supported |" for i in range(18)
    )
    body = f"# Compatibility Matrix\n\n{header}\n{sep}\n{rows}\n"
    _write(tmp_path, "docs/compat-matrix.md", body)
    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    assert "docs/compat-matrix.md" not in {v.rel_path for v in report.rejected}
    assert "docs/compat-matrix.md" in {v.rel_path for v in report.admitted}


@pytest.mark.parametrize("suffix", ["md", "markdown", "mdx"])
def test_stage1_markdown_uniformity_signal_routes_to_semantic_review(
    tmp_path, monkeypatch, suffix,
):
    # Similar line lengths alone are not enough to reject Markdown. This holds
    # both under a recognized knowledge root and for a root-level document:
    # either may contain aligned prose, policy clauses, or generated tables.
    # Other eligible formats have the same protection, tested with real prose.
    from daecore.admission import cascade as admission_mod

    monkeypatch.setattr(
        admission_mod, "_is_data_dump",
        lambda sample, **_kwargs: (True, "line-length uniformity 95% >= 90%"),
    )
    nested = f"docs/dump-like.{suffix}"
    root = f"ROOT_DUMP.{suffix}"
    _write(tmp_path, nested, "irrelevant; the sniff is stubbed\n" * 10)
    _write(tmp_path, root, "irrelevant; the sniff is stubbed\n" * 10)

    report = classify_workspace(
        tmp_path, embed_fn=None, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    assert nested not in {v.rel_path for v in report.rejected}
    admitted = {v.rel_path: v for v in report.admitted}
    assert nested in admitted
    assert admitted[nested].stage == "fail-open"
    assert nested in {u.rel_path for u in report.unsure}

    assert root in admitted
    assert admitted[root].stage == "fail-open"
    assert root in {u.rel_path for u in report.unsure}


# ---------------------------------------------------------------------------
# .daecoreignore
# ---------------------------------------------------------------------------

def test_ignore_compile_translates_patterns():
    rules = _compile_ignore(
        "# a comment\n"
        "\n"
        "*.log\n"
        "scratch/\n"
        "/TODO.md\n"
        "!docs/keep.log\n"
    )
    # Each non-negated, non-comment pattern produces at least one rule; the
    # negation is preserved as a (True, ...) entry. Verify by behavior:
    assert _is_ignored("app.log", rules) is True            # *.log
    assert _is_ignored("src/app.log", rules) is True        # *.log at depth
    assert _is_ignored("scratch/notes.md", rules) is True   # scratch/ tree
    assert _is_ignored("TODO.md", rules) is True            # anchored root
    assert _is_ignored("docs/TODO.md", rules) is False      # anchored: root only


def test_ignore_negation_re_allows_last_match_wins():
    rules = _compile_ignore("*.log\n!docs/keep.log\n")
    assert _is_ignored("docs/keep.log", rules) is False  # negation wins (later)
    assert _is_ignored("other.log", rules) is True       # still ignored


def test_ignore_anchored_does_not_match_nested():
    rules = _compile_ignore("/build.md\n")
    assert _is_ignored("build.md", rules) is True
    assert _is_ignored("docs/build.md", rules) is False


def test_ignore_matching_is_case_sensitive_across_os():
    """`.daecoreignore` matching must be case-SENSITIVE on every OS
    (gitignore-consistent). `fnmatch.fnmatch` normalizes case via
    `os.path.normcase` -- a no-op on POSIX, but case-INSENSITIVE on Windows --
    so the exact same pattern set silently behaves differently depending on
    the operator's OS. `fnmatch.fnmatchcase` is case-sensitive everywhere."""
    rules = _compile_ignore("*.log\n")
    assert _is_ignored("app.log", rules) is True, "sanity: the exact-case pattern still matches"
    assert _is_ignored("app.LOG", rules) is False, (
        "a differently-cased extension must NOT match -- gitignore semantics "
        "are case-sensitive regardless of host OS"
    )


def test_ignore_policy_rejects_matching_file_under_knowledge_root(tmp_path):
    # An operator can ignore a path even under docs/ (the ignore check runs
    # before any content model). The ignored file routes through
    # a Stage-1 reject -> it lands in the synthetic source's exclude_globs.
    from daecore.admission.ignore_policy import compile_pattern_layers

    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted with several\n"
        "sentences of real content for the sniff to pass.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content the operator explicitly ignored via the\n"
        "composed ignore policy even though it sits under docs/.\n",
    )
    report = classify_workspace(
        tmp_path, embed_fn=None,
        ignore_rules=compile_pattern_layers(("docs/scratch/wip.md",)), bands=RELEASE_BANDS,
    )
    assert "docs/real.md" in {v.rel_path for v in report.admitted}
    rejected = {v.rel_path: v for v in report.rejected}
    assert "docs/scratch/wip.md" in rejected
    assert "ignore policy" in rejected["docs/scratch/wip.md"].reason


def test_ignored_directory_is_pruned_before_admission(tmp_path):
    # A DIRECTORY ignore excludes the whole subtree at enumeration time: the
    # walk prunes it (walker-excluded evidence), so its files never reach the
    # content gates at all. Non-recursive synthetic sources cannot re-reach a
    # pruned subtree, so the coverage identity holds without per-file rejects.
    from daecore.admission.ignore_policy import compile_pattern_layers

    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted with several\n"
        "sentences of real content for the sniff to pass.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content under an ignored directory.\n",
    )
    report = classify_workspace(
        tmp_path, embed_fn=None,
        ignore_rules=compile_pattern_layers(("docs/scratch/",)), bands=RELEASE_BANDS,
    )
    assert "docs/real.md" in {v.rel_path for v in report.admitted}
    seen = {v.rel_path for v in report.admitted} | {v.rel_path for v in report.rejected}
    assert "docs/scratch/wip.md" not in seen
    assert any(
        ex.rel_path == "docs/scratch" and "ignore policy" in ex.reason
        for ex in report.walker_excluded
    )


def test_repo_daecoreignore_is_inert(tmp_path):
    # A repository-local .daecoreignore is never read: the configuration
    # authority composes the only ignore policy, so a repo file that would
    # exclude docs/a.md has no effect on admission.
    _write(tmp_path, ".daecoreignore", "docs/a.md\n")
    _write(
        tmp_path, "docs/a.md",
        "# A\n\nKnowledge prose admitted normally; the repo-local ignore file\n"
        "is inert so nothing extra is excluded.\n",
    )
    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    assert "docs/a.md" in {v.rel_path for v in report.admitted}


# ---------------------------------------------------------------------------
# Stage-3: two-class in-wheel prototype scorer (stub embedder + stub prototypes)
# ---------------------------------------------------------------------------
#
# The real ProtoScorer loads the packaged prototypes and embeds them via the
# production gte model -- which native-crashes a multi-test run. So these tests
# monkeypatch `load_prototypes` with a tiny orthonormal stub set (knowledge ->
# KNOWMARK, junk -> JUNKMARK) and drive Stage 3 with a marker->vector stub
# embed_fn, exactly the `test_prototypes.py` convention lifted to the full
# cascade. Bands reference `ADMIT_HI` / `EXCL_LO` symbolically (they are
# eval-locked and expected to change).

def _vec_for_margin(margin: float) -> list[float]:
    """A 2D unit vector whose nearest-exemplar knowledge_sim - junk_sim equals
    `margin` against the orthonormal (_KNOW, _JUNK) stub prototypes. Solves
    cos(theta) - sin(theta) == margin (mirrors test_prototypes.py)."""
    clamped = max(-1.0, min(1.0, margin / math.sqrt(2)))
    theta = math.acos(clamped) - math.pi / 4
    return [math.cos(theta), math.sin(theta)]


def _unsure_note(marker: str) -> str:
    # Root-level prose (no knowledge-root segment, not a dump) -> Stage-1 UNSURE,
    # carrying `marker` for the stub embedder to map at Stage 3.
    return (
        f"# Note\n\nRoot-level prose left UNSURE at Stage-1; the stub embedder\n"
        f"maps this {marker} sample toward a chosen prototype class with a few\n"
        f"sentences of varying length so the dump sniff reads it as prose.\n"
    )


def test_stage3_prototype_admits_knowledge_leaning_sample(tmp_path, monkeypatch):
    _inject_stub_prototypes(monkeypatch)
    _write(tmp_path, "NOTES.md", _unsure_note("ADMIT_SAMPLE"))
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "ADMIT_SAMPLE": _KNOW}, default=_JUNK,
    )
    report = classify_workspace(
        tmp_path, embed_fn=embedder, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path: v for v in report.admitted}
    assert "NOTES.md" in admitted
    v = admitted["NOTES.md"]
    assert v.stage == "stage3"
    assert v.verdict == "admit"
    # A confident-knowledge admit is NOT flagged for review.
    assert "NOTES.md" not in {u.rel_path for u in report.unsure}


def test_stage3_prototype_excludes_junk_leaning_sample(tmp_path, monkeypatch):
    _inject_stub_prototypes(monkeypatch)
    _write(tmp_path, "NOTES.md", _unsure_note("EXCLUDE_SAMPLE"))
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "EXCLUDE_SAMPLE": _JUNK}, default=_KNOW,
    )
    report = classify_workspace(
        tmp_path, embed_fn=embedder, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    rejected = {v.rel_path: v for v in report.rejected}
    assert "NOTES.md" in rejected, "confident-junk margin must exclude (this is the one sanctioned drop)"
    v = rejected["NOTES.md"]
    assert v.stage == "stage3"
    assert v.verdict == "reject"
    assert "NOTES.md" not in {a.rel_path for a in report.admitted}


def test_stage3_prototype_uncertain_admits_and_flags(tmp_path, monkeypatch):

    _inject_stub_prototypes(monkeypatch)
    midpoint = (RELEASE_BANDS.admit_hi + RELEASE_BANDS.excl_lo) / 2.0
    uncertain_vec = _vec_for_margin(midpoint)
    _write(tmp_path, "NOTES.md", _unsure_note("UNCERTAIN_SAMPLE"))
    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "UNCERTAIN_SAMPLE": uncertain_vec},
        default=_KNOW,
    )
    report = classify_workspace(
        tmp_path, embed_fn=embedder, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path: v for v in report.admitted}
    # FAIL-OPEN: the uncertain band ADMITS (never silently drops)...
    assert "NOTES.md" in admitted, "uncertain band must fail-open admit"
    v = admitted["NOTES.md"]
    assert v.stage == "stage3"
    assert "uncertain" in v.reason
    # ...and FLAGS the admit for operator review (report.unsure).
    assert "NOTES.md" in {u.rel_path for u in report.unsure}


def test_no_embedder_admits_all_unsure(tmp_path):
    # embed_fn=None with enough ADMIT docs -> still fail-open on every unsure.
    for i in range(4):
        _write(
            tmp_path, f"docs/k{i}.md",
            f"# K{i}\n\nKnowledge-root prose number {i} with a few sentences of\n"
            "real-looking content for the sniff to pass cleanly.\n",
        )
    _write(
        tmp_path, "STRAY.md",
        "# Stray\n\nRoot-level prose that is UNSURE at Stage-1; with no embedder\n"
        "it must be admitted, never dropped for lack of a model.\n",
    )
    report = classify_workspace(
        tmp_path, embed_fn=None, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path: v for v in report.admitted}
    assert "STRAY.md" in admitted
    v = admitted["STRAY.md"]
    assert v.stage == "fail-open", "no-embedder admit rides the fail-open stage, not stage2"
    assert "STRAY.md" in {u.rel_path for u in report.unsure}, "fail-open admit is flagged"


def test_embedder_failure_fails_open(tmp_path):
    for i in range(4):
        _write(
            tmp_path, f"docs/k{i}.md",
            f"# K{i}\n\nKnowledge-root prose number {i} with a few sentences of\n"
            "real-looking content for the sniff to pass cleanly.\n",
        )
    _write(
        tmp_path, "STRAY.md",
        "# Stray\n\nRoot-level prose, UNSURE at Stage-1; the embedder raises, so\n"
        "the gate must fail OPEN and admit it.\n",
    )

    def _boom(texts):
        raise RuntimeError("embedder OOM")

    report = classify_workspace(
        tmp_path, embed_fn=_boom, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )
    admitted = {v.rel_path: v for v in report.admitted}
    assert "STRAY.md" in admitted, "an embed exception must fail OPEN (admit), never drop"
    v = admitted["STRAY.md"]
    assert v.stage == "fail-open"
    assert "STRAY.md" in {u.rel_path for u in report.unsure}


# ---------------------------------------------------------------------------
# An unreadable/emptied Stage-3 admission sample must never be embedded -- it
# must admit+flag directly, never land in ANY band (including confident-exclude)
# via a meaningless '' embedding.
# ---------------------------------------------------------------------------

def test_stage3_whitespace_only_sample_admits_and_flags_without_embedding(tmp_path, monkeypatch):
    """A real whitespace-only file (non-zero bytes, so the walker's
    byte-size-based empty-file drop does not remove it) reaches Stage 3 as
    UNSURE. Its admission sample reads as blank. Pre-fix, `'' or ''` still
    embeds and scores it -- pinned here to the JUNK direction (default),
    landing in the confident-EXCLUDE band. Post-fix it must admit+flag
    without ever being embedded."""
    _inject_stub_prototypes(monkeypatch)
    # Whitespace-only body: passes the walker (non-zero size) but every line
    # is blank once stripped, so `_read_admission_sample` returns a
    # whitespace-only (falsy-when-stripped) string. Root-level -> Stage-1
    # UNSURE (not a knowledge root), so Stage 3 actually runs on it.
    _write(tmp_path, "BLANK.md", "   \n\t\n   \n")
    embedder = _MarkerEmbedder({"KNOWMARK": _KNOW, "JUNKMARK": _JUNK}, default=_JUNK)
    report = classify_workspace(tmp_path, embed_fn=embedder, bands=RELEASE_BANDS)
    admitted = {v.rel_path: v for v in report.admitted}
    assert "BLANK.md" in admitted, (
        "an empty/whitespace Stage-3 sample must fail-open admit, never reject"
    )
    v = admitted["BLANK.md"]
    assert v.confidence is None, "no real margin was computed -- it was never embedded"
    assert "BLANK.md" in {u.rel_path for u in report.unsure}, "must be flagged for review"


def test_stage3_none_sample_admits_and_flags_without_embedding(tmp_path, monkeypatch):
    """An unreadable admission snapshot must fail open without embedding."""
    from daecore.admission import cascade as admission_mod

    _inject_stub_prototypes(monkeypatch)
    _write(tmp_path, "RACY.md", _unsure_note("RACY_SAMPLE"))

    real_snapshot = admission_mod._snapshot_candidate

    def _flaky_snapshot(candidate, destination):
        if candidate.path.name == "RACY.md":
            raise OSError('simulated read race')
        return real_snapshot(candidate, destination)

    monkeypatch.setattr(admission_mod, "_snapshot_candidate", _flaky_snapshot)

    embedder = _MarkerEmbedder(
        {"KNOWMARK": _KNOW, "JUNKMARK": _JUNK, "RACY_SAMPLE": _JUNK}, default=_JUNK,
    )
    report = classify_workspace(tmp_path, embed_fn=embedder, bands=RELEASE_BANDS)
    admitted = {v.rel_path: v for v in report.admitted}
    assert "RACY.md" in admitted, "a None Stage-2 sample must fail-open admit, never reject"
    assert admitted["RACY.md"].confidence is None
    assert "RACY.md" in {u.rel_path for u in report.unsure}
    assert embedder.calls == [], (
        "embed_fn must never be called when the only unsure candidate's "
        "sample is unreadable -- not even to score a bare ''"
    )


# ---------------------------------------------------------------------------
# Admission sampler: head + interior windows, 512-token cap
# ---------------------------------------------------------------------------

def test_admission_sample_small_file_is_head_only(tmp_path):
    from daecore.admission.cascade import _read_admission_sample

    body = "# Small\n\nShort knowledge content well under the admission budget.\n"
    p = _write(tmp_path, "small.md", body)
    # Head-only: the whole file is returned (newline-agnostic -- Windows
    # write_text emits \r\n, which the byte reader preserves).
    assert _read_admission_sample(p).replace("\r\n", "\n") == body


def test_admission_sample_includes_head_and_interior_windows(tmp_path):
    from daecore.admission.cascade import ADMISSION_SAMPLE_MAX_CHARS, _read_admission_sample

    # A file well over the budget: a distinct HEAD token, then a DENSE repeat of
    # an INTERIOR token so any mid / three-quarter window lands on at least one.
    head = "HEADTOKEN " + ("h" * 1500)
    interior = ("INTERIORTOKEN " + ("i" * 90)) * 50
    p = _write(tmp_path, "big.md", head + interior)
    sample = _read_admission_sample(p)
    assert sample is not None
    assert len(sample) <= ADMISSION_SAMPLE_MAX_CHARS
    assert "HEADTOKEN" in sample, "the head window must be present"
    assert "INTERIORTOKEN" in sample, "an interior window past the head must be appended"


def test_admission_sample_caps_at_the_character_envelope(tmp_path):
    from daecore.admission.cascade import ADMISSION_SAMPLE_MAX_CHARS, _read_admission_sample

    p = _write(tmp_path, "huge.md", "z" * 100_000)
    sample = _read_admission_sample(p)
    assert sample is not None
    assert len(sample) <= ADMISSION_SAMPLE_MAX_CHARS, "sample must cap at the admission budget"
    # The character envelope is separate from both the exact 512-token
    # admission clamp and the 1,024-token retrieval window.
    assert ADMISSION_SAMPLE_MAX_CHARS == 2048


# ---------------------------------------------------------------------------
# Discovery-lane provenance
# ---------------------------------------------------------------------------

_DOC = (
    "# Guide\n\nKnowledge-root prose admitted at Stage-1 with several sentences\n"
    "of real content for the dump sniff to pass cleanly.\n"
)


def test_discovery_admission_is_stamped_as_cascade(tmp_path):
    _write(tmp_path, "docs/guide.md", _DOC)
    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    v = next(v for v in report.admitted if v.rel_path == "docs/guide.md")
    assert v.discovered_by == "cascade"


# ---------------------------------------------------------------------------
# Prototype-cache fingerprint fix: the admission embed budget is part of
# the cache key. test_prototypes.py is out of scope for this lane, so the fix is
# pinned here.
# ---------------------------------------------------------------------------

class _RecordingEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return np.asarray(
            [_KNOW if "KNOWMARK" in t else _JUNK for t in texts], dtype=np.float64,
        )


def _fp_stub_prototypes():
    from daecore.admission.prototypes import Prototype

    return [
        Prototype(id="k1", archetype="readme", label="knowledge",
                  source="daecore", content="KNOWMARK exemplar"),
        Prototype(id="j1", archetype="lockfile", label="junk",
                  source="synthetic", content="JUNKMARK exemplar"),
    ]


def test_prototype_cache_fingerprint_includes_embed_budget(tmp_path):
    from daecore.admission.prototypes import ProtoScorer

    protos = _fp_stub_prototypes()
    embedder = _MarkerEmbedder({"KNOWMARK": _KNOW, "JUNKMARK": _JUNK}, default=_KNOW)
    fp512 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint="m", embed_budget=512,
        prototypes=protos, cache_dir=tmp_path / "c", bands=RELEASE_BANDS,
    ).fingerprint
    fp1024 = ProtoScorer(
        embed_fn=embedder, embedder_fingerprint="m", embed_budget=1024,
        prototypes=protos, cache_dir=tmp_path / "c", bands=RELEASE_BANDS,
    ).fingerprint
    assert "maxseq=512" in fp512
    assert fp512 != fp1024, "a geometry (embed-budget) change must change the cache key"


def test_prototype_cache_busts_on_embed_budget_change(tmp_path):
    from daecore.admission.prototypes import ProtoScorer

    protos = _fp_stub_prototypes()
    proto_texts = [p.content for p in protos]
    rec = _RecordingEmbedder()
    cache = tmp_path / "cache"

    ProtoScorer(
        embed_fn=rec, embedder_fingerprint="m", embed_budget=512,
        prototypes=protos, cache_dir=cache, bands=RELEASE_BANDS,
    ).score("a KNOWMARK sample")
    n1 = len(rec.calls)
    assert proto_texts in rec.calls, "first scorer embeds the prototype set once"

    # Same fingerprint string + cache dir but a DIFFERENT embed budget: the
    # (512-embedded) cache must NOT be reused -- the 1024 run has to re-embed.
    ProtoScorer(
        embed_fn=rec, embedder_fingerprint="m", embed_budget=1024,
        prototypes=protos, cache_dir=cache, bands=RELEASE_BANDS,
    ).score("a KNOWMARK sample")
    assert len(rec.calls) > n1, "a budget change must bust the prototype-vector cache"
    assert proto_texts in rec.calls[n1:]


# ---------------------------------------------------------------------------
# AdmissionReport.format_report must surface the flagged/unsure dimension
# ---------------------------------------------------------------------------

def test_format_report_surfaces_flagged_count_and_section():
    """The operator-facing report must show the flagged/unsure
    dimension, not just admitted/rejected/walker-excluded -- an uncertain-band
    admit is exactly the file an operator most needs to see surfaced."""
    flagged_verdict = FileVerdict(
        "STRAY.md", "admit", "stage3", "uncertain: prototype margin 0.010 -> fail-open admit+flag",
        confidence=0.01,
    )
    plain_admit = FileVerdict("docs/guide.md", "admit", "stage1", "prose under a knowledge root")
    report = AdmissionReport(
        root=Path("."),
        admitted=(flagged_verdict, plain_admit),
        rejected=(FileVerdict(
            "docs/junk.jsonl", "reject", "stage1", "matched configured ignore policy",
        ),),
        unsure=(flagged_verdict,),
        walker_excluded=(),
    )
    text = report.format_report()
    assert "flagged=1" in text, "the header must count the flagged/unsure dimension"
    # A dedicated section calls out the flagged file for operator review,
    # distinct from the plain ADMITTED listing.
    lines = text.splitlines()
    section_idx = next(i for i, ln in enumerate(lines) if "FLAGGED" in ln.upper())
    assert any("STRAY.md" in ln for ln in lines[section_idx:]), (
        "a FLAGGED/UNSURE section must list the flagged file"
    )


def test_format_report_omits_flagged_section_when_nothing_flagged():
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict("docs/guide.md", "admit", "stage1", "prose under a knowledge root"),),
        rejected=(),
        unsure=(),
        walker_excluded=(),
    )
    text = report.format_report()
    assert "flagged=0" in text


def test_format_report_surfaces_stage2_degradation():
    report = AdmissionReport(
        root=Path("."), admitted=(), rejected=(), unsure=(),
        student_error="invalid packaged student",
    )

    assert "stage2=DEGRADED" in report.format_report()


def test_classify_report_fingerprints_the_exact_walker_candidates(tmp_path):
    """The admission report owns the candidate snapshot used by the build.

    Persisting a later independent walk can certify files that admission never
    evaluated.  The snapshot therefore includes content fingerprints captured
    from the same candidate list that feeds Stage 1 and Stage 2.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    guide = docs / "guide.md"
    guide.write_text("# Guide\n\nOperator-authored knowledge.\n", encoding="utf-8")

    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)

    assert report.discovery_inventory is not None
    assert report.discovery_inventory.complete is True
    fingerprints = {
        item.rel_path: item.sha256
        for item in report.discovery_inventory.candidates
    }
    assert fingerprints["docs/guide.md"] == hashlib.sha256(guide.read_bytes()).hexdigest()


def test_admission_evaluates_the_same_bytes_recorded_in_its_inventory(
    tmp_path, monkeypatch,
):
    """An endpoint-equal ABA rewrite must not decouple verdict from receipt."""
    from daecore.admission import cascade

    docs = tmp_path / 'docs'
    docs.mkdir()
    guide = docs / 'guide.jsonl'
    original = '# Guide\n\nOperator-authored knowledge and procedure.\n'
    machine_dump = '\n'.join(
        f'{{"ts": {i}, "event": "generated"}}' for i in range(20)
    )
    guide.write_text(original, encoding='utf-8')
    original_hash = hashlib.sha256(guide.read_bytes()).hexdigest()
    real_snapshot = cascade._snapshot_admission_inputs

    def snapshot_then_rewrite(root, candidates, *, capture_content_snapshot, **kwargs):
        captured = real_snapshot(
            root,
            candidates,
            capture_content_snapshot=capture_content_snapshot,
            **kwargs,
        )
        guide.write_text(machine_dump, encoding='utf-8')
        return captured

    monkeypatch.setattr(cascade, '_snapshot_admission_inputs', snapshot_then_rewrite)

    report = classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)
    guide.write_text(original, encoding='utf-8')

    assert 'docs/guide.jsonl' in report.admitted_paths
    assert report.discovery_inventory is not None
    assert report.discovery_inventory.candidates[0].sha256 == original_hash


# ---------------------------------------------------------------------------
# Synthetic-config builder
# ---------------------------------------------------------------------------

def test_build_config_groups_by_dir_and_ext_and_pins_excludes():
    report = AdmissionReport(
        root=Path("."),
        admitted=(
            FileVerdict("docs/a.md", "admit", "stage1", "x"),
            FileVerdict("docs/b.jsonl", "admit", "stage1", "x"),
            FileVerdict("README.md", "admit", "stage1", "x"),
        ),
        rejected=(FileVerdict(
            "docs/junk.jsonl", "reject", "stage1", "matched configured ignore policy",
        ),),
        unsure=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    assert data["schema_version"] == 1
    by_glob = {(s["path"], s["glob"]): s for s in data["sources"]}
    # docs/*.jsonl source excludes the rejected jsonl, pinning the resolved set.
    jsonl_src = by_glob[("docs", "*.jsonl")]
    assert "docs/junk.jsonl" in jsonl_src["exclude_globs"]
    # Root .md -> top_level_md.
    assert ("." , "*.md") in by_glob
    assert by_glob[(".", "*.md")]["name"] == "top_level_md"


def test_build_config_excludes_walker_dropped_files():
    # The leak: walker file-level excludes (oversize CHANGELOG, empty file) are
    # still physically present, so a `*.md` glob re-finds them. They MUST land in
    # exclude_globs or the synthetic source silently re-admits a dropped file.
    from daecore.admission.discovery import ExcludedPath

    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict("docs/real.md", "admit", "stage1", "x"),),
        rejected=(),
        unsure=(),
        walker_excluded=(
            ExcludedPath("docs/CHANGELOG.md", "too large"),
            ExcludedPath("docs/empty.md", "empty file"),
        ),
    )
    data = build_config_data(report)
    src = next(s for s in data["sources"] if (s["path"], s["glob"]) == ("docs", "*.md"))
    assert "docs/CHANGELOG.md" in src["exclude_globs"]
    assert "docs/empty.md" in src["exclude_globs"]


def test_build_config_preserves_facet_dir_name():
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict("decisions/adr-001.md", "admit", "stage1", "x"),),
        rejected=(),
        unsure=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    # A dir literally named `decisions` keeps that name so the indexer's
    # source-name facet tier fires.
    assert data["sources"][0]["name"] == "decisions"


def test_build_config_empty_when_nothing_admitted():
    report = AdmissionReport(
        root=Path("."), admitted=(), rejected=(), unsure=(), walker_excluded=(),
    )
    data = build_config_data(report)
    assert data["sources"] == []



def test_deep_dir_source_name_survives_loader_parse(tmp_path):
    """A >=3-level knowledge dir must build a VALID source name through the
    real loader.

    `_source_name_for_dir` joins every path segment; an ordinary deep doc dir
    (`docs/decisions/payment-processing` -> 33 chars) overflows the loader's
    `^[a-z][a-z0-9_]{0,31}$` source-name regex. Unchecked, `_parse_source`
    raises `ConfigError`, the WHOLE autodetect config build aborts, and the
    indexer's broad `except` turns that into a silent `return None` -> zero
    chunks for the entire toml-less workspace. The name must be capped.

    This drives `build_config_data` -> `loader._build_config` (where name
    validation lives), NOT just the data builder -- a `build_config_data`-only
    assertion passes even when the name overflows.
    """
    from daecore.config.loader import _SOURCE_NAME_RE, _build_config

    deep = "docs/decisions/payment-processing"
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict(f"{deep}/adr.md", "admit", "stage1", "x"),),
        rejected=(),
        unsure=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    # The load-bearing assertion: the loader parses it without raising.
    cfg = _build_config(data, None, tmp_path)
    assert len(cfg.sources) == 1
    name = cfg.sources[0].name
    assert _SOURCE_NAME_RE.match(name), f"{name!r} ({len(name)}) overflows the loader regex"


def test_deep_dir_two_extensions_survive_loader_parse(tmp_path):
    """The collision-break re-cap guard.

    Two admitted extensions in the SAME deep dir produce the same base name;
    the second collision-breaks to `<base>_2`. If the base is already at the
    32-char cap, the `_2` suffix pushes it to 33 -> `ConfigError` -> the same
    silent zero-chunk failure on the SECOND source. Every final unique name
    (after the suffix) must satisfy the loader regex.
    """
    from daecore.config.loader import _SOURCE_NAME_RE, _build_config

    deep = "docs/architecture/decision-records"
    report = AdmissionReport(
        root=Path("."),
        admitted=(
            FileVerdict(f"{deep}/a.md", "admit", "stage1", "x"),
            FileVerdict(f"{deep}/b.jsonl", "admit", "stage1", "x"),
        ),
        rejected=(),
        unsure=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    cfg = _build_config(data, None, tmp_path)
    names = [s.name for s in cfg.sources]
    assert len(names) == 2
    assert len(set(names)) == 2, f"names not unique: {names}"
    for name in names:
        assert _SOURCE_NAME_RE.match(name), f"{name!r} ({len(name)}) overflows the loader regex"


# ---------------------------------------------------------------------------
# Load-bearing seam: TOML-less workspace still indexes (>0 chunks)
# ---------------------------------------------------------------------------

_DIM = 768
_INDEX_KEY = b"a" * 32


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch, _daecore_env_isolation):
    # Keep Daecore's generated logs outside the workspace being classified.
    # Background mutation workers may emit while admission snapshots the root;
    # generated control-plane state is not part of the test corpus.
    monkeypatch.setenv(
        "DAECORE_HOME",
        str(tmp_path.parent / f"{tmp_path.name}-daecore-home"),
    )
    # The session-wide environment fixture creates its fallback home before
    # this module can redirect DAECORE_HOME. A live background worker may have
    # written one event in that setup window; it is harness state, not corpus.
    shutil.rmtree(tmp_path / "daecore-env", ignore_errors=True)
    return tmp_path


def _build_global(global_config, registry):
    from daecore.retrieval import indexer
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        return indexer.build_global_index(
            global_config,
            registry,
            target_encryption_key=_INDEX_KEY,
        )


def _chunks_by_workspace(index_path: Path) -> dict[str, int]:
    # Use the posture-aware evidence reader: fresh generations are SQLCipher,
    # and a raw stdlib sqlite connection correctly refuses them.
    from daecore import storage
    conn = storage.open_db_readonly(index_path, encryption_key=_INDEX_KEY)
    try:
        return {
            wsid: n
            for wsid, n in conn.execute(
                "SELECT workspace_id, COUNT(*) FROM chunks "
                "WHERE memory_id IS NULL GROUP BY workspace_id"
            )
        }
    finally:
        conn.close()


def _entry(wsid: str, root: Path, name: str):
    from daecore.workspace.registry import WorkspaceEntry
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-20T00:00:00Z",
    )


def test_tomlless_workspace_indexes_nonzero_chunks(tmp_path, controlled_embedder_assets):
    """Registered workspaces discover knowledge without repository configuration.

    A registered workspace with NO daecore.toml must still index its knowledge
    docs (convention discovery via the admission cascade), while an
    operator-excluded JSONL file and a knowledge-shaped evaluation fixture are
    filtered out.
    """
    from daecore.config import load_config
    from daecore.workspace.registry import load_registry, register_workspace

    repo = tmp_path / "repo-a"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text(
        "# Guide\n\nA real knowledge document with enough body content for the\n"
        "section parser to index it as at least one genuine chunk of prose.\n",
        encoding="utf-8",
    )
    # Valid JSONL syntax is not itself junk evidence. Pin this known telemetry
    # path with the operator-authoritative exclusion mechanism (the workspace
    # stanza's ignore layer).
    (docs / "telemetry.jsonl").write_text(
        "\n".join(f'{{"ts": {i}, "event": "x"}}' for i in range(40)),
        encoding="utf-8",
    )
    # Knowledge-shaped evaluation fixture -- path-rejected at the walker.
    evald = repo / "eval" / "fixtures"
    evald.mkdir(parents=True)
    (evald / "fixture.md").write_text(
        "# Fixture\n\nByte-plausible knowledge content that must be path-rejected\n"
        "so it never reaches the index.\n",
        encoding="utf-8",
    )
    # NO stanza sources declared — pure convention discovery.

    register_workspace(_entry("ws-a", repo, "repo-a"))
    from daecore.admission.discovery import DEFAULT_NOISE_IGNORE_PATTERNS
    from daecore.paths import home
    from tests._authority_fixtures import write_authority
    # The packaged template ships the noise defaults as the installation
    # [ignore] layer; mirror that here so `fixtures/` is policy-excluded.
    write_authority(
        home(),
        workspace_ids=("ws-a",),
        global_ignore=tuple(DEFAULT_NOISE_IGNORE_PATTERNS),
        stanza_bodies={
            "ws-a": (
                '[workspace."ws-a".ignore]\n'
                'patterns = ["docs/telemetry.jsonl"]'
            ),
        },
    )
    # In global mode the active config is resolved from the registry; the
    # bare load reads the configuration authority.
    cfg = load_config(repo_root=repo)
    assert cfg.is_global is True

    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    assert by_wsid.get("ws-a", 0) >= 1, "toml-less workspace must index its docs"

    # The junk .jsonl and the eval/ fixture must not have contributed chunks:
    # the only indexed source_path should be the guide.
    from daecore import storage
    conn = storage.open_db_readonly(cfg.index_path, encryption_key=_INDEX_KEY)
    try:
        paths = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT source_path FROM chunks WHERE workspace_id='ws-a'"
            )
        }
    finally:
        conn.close()
    joined = " ".join(paths)
    assert "telemetry.jsonl" not in joined
    assert "fixture.md" not in joined


def test_declared_stanza_sources_win_over_admission(tmp_path, controlled_embedder_assets):
    """Declared stanza sources are sovereign: they index without admission."""
    from daecore.config import load_config
    from daecore.workspace.registry import load_registry, register_workspace

    repo = tmp_path / "repo-b"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "x.md").write_text(
        "# X\n\nWorkspace doc body with enough content to make a real chunk for\n"
        "the section parser to index here.\n",
        encoding="utf-8",
    )
    register_workspace(_entry("ws-b", repo, "repo-b"))
    from daecore.paths import home
    from tests._authority_fixtures import write_authority
    write_authority(
        home(),
        workspace_ids=("ws-b",),
        stanza_bodies={
            "ws-b": (
                '[[workspace."ws-b".sources]]\n'
                'name = "docs"\npath = "docs"\nrecursive = true\nglob = "*.md"'
            ),
        },
    )
    cfg = load_config(repo_root=repo)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-b", 0) >= 1


def test_autodetect_loads_embedder_once_for_stage3(tmp_path):
    """The lazy-load seam loads the Stage-3 embedder once per workspace.

    `make_embedder` builds a fresh model every call. The Stage-3 prototype scorer invokes
    `embed_fn` twice in one pass (embed the prototype set, then the unsure
    samples). The `_embed_fn` closure must memoize the model so both calls reuse
    one instance; otherwise the lazy-load-only-on-UNSURE seam loads the model
    twice, doubling exactly the cost the seam exists to bound.

    The fixture forces the semantic route so a fast acceptance cannot hide a
    duplicate model construction.
    """
    from daecore.admission import cascade as admission_cascade
    from daecore.retrieval import indexer

    repo = tmp_path / "repo-c"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    # Documentation and root-level prose both require content checks.
    for i in range(3):
        (docs / f"k{i}.md").write_text(
            f"# Knowledge {i}\n\nReal documentation body number {i} with several\n"
            "sentences of varying length so the dump sniff reads it as prose.\n",
            encoding="utf-8",
        )
    # A root-level prose note -> Stage-1 UNSURE -> forces Stage-2 to run.
    (repo / "STRAY.md").write_text(
        "# Stray note\n\nRoot-level prose outside any knowledge root, left UNSURE\n"
        "by Stage-1 so the prototype gate (and its embedder) must run.\n",
        encoding="utf-8",
    )

    calls = {"n": 0}

    def _factory(*args, **kwargs):
        calls["n"] += 1
        return _FakeEmbedder()


    with (
        mock.patch.object(indexer, "make_embedder", side_effect=_factory),
        mock.patch.object(
            admission_cascade,
            "load_student_model",
            return_value=_AbstainingStudent(),
        ),
    ):
        # Stage-3 embedding is opt-in: `embed_for_admission=True` is the index
        # BUILD path; the signature-fold / recall / watcher callers resolve
        # without it. This test pins the model memoization ON that opt-in path.
        cfg = indexer._autodetect_workspace_config(
            repo, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2", embed_for_admission=True,
        )

    assert cfg is not None, "autodetect must build a config for a toml-less repo"
    assert calls["n"] == 1, (
        f"embedder built {calls['n']} times; the Stage-3 _embed_fn closure must "
        "memoize the model so both embed_fn calls reuse one instance"
    )


def test_autodetect_default_does_not_load_embedder(tmp_path):
    """REGRESSION (daemon crash-loop / `/mcp` timeout): autodetect WITHOUT
    `embed_for_admission` must never load the embedder, even with UNSURE files.

    The registry-signature fold, the recall-tool surface, and the watcher's
    routing map all resolve toml-less workspaces on hot paths (every CLI call,
    the daemon startup, a file event). They need only the source LIST, so
    Stage-3 must fail-open (admit student abstentions, load no model) by default --
    otherwise a single toml-less registered workspace embeds the repo through
    onnxruntime on those hot paths and the daemon spawn-loops past the relay
    timeout.
    """
    from daecore.retrieval import indexer

    repo = tmp_path / "repo-d"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    for i in range(3):
        (docs / f"k{i}.md").write_text(
            f"# Knowledge {i}\n\nReal documentation body number {i} with several\n"
            "sentences of varying length so the dump sniff reads it as prose.\n",
            encoding="utf-8",
        )
    # A stray UNSURE file -> Stage 3 would run if embedding were on by default.
    (repo / "STRAY.md").write_text(
        "# Stray note\n\nRoot-level prose left UNSURE by Stage-1.\n",
        encoding="utf-8",
    )

    calls = {"n": 0}

    def _factory(*args, **kwargs):
        calls["n"] += 1
        return _FakeEmbedder()

    with mock.patch.object(indexer, "make_embedder", side_effect=_factory):
        # Default path (embed_for_admission omitted) -- the hot-path callers.
        cfg = indexer._autodetect_workspace_config(repo, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")

    assert cfg is not None, "autodetect must still build a config (fail-open admit)"
    assert calls["n"] == 0, (
        f"embedder built {calls['n']} times on the default (no-embed) autodetect "
        "path; the signature/recall/watcher hot paths must never trigger an embed"
    )
    assert {s.path for s in cfg.sources}, "fail-open admission must still yield sources"


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield


def test_an_unqualified_embedder_stops_the_build_instead_of_skipping_the_workspace(tmp_path):
    from daecore.admission.prototypes import UnqualifiedAdmissionEmbedder
    from daecore.retrieval import indexer

    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'README.md').write_text('# Note\n\nRoot-level prose left UNSURE by Stage-1.\n', encoding='utf-8')
    with pytest.raises(UnqualifiedAdmissionEmbedder):
        indexer._autodetect_workspace_config(repo, embedder_model='daecore/unqualified', embed_for_admission=True)
