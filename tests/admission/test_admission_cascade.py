"""Corpus-admission cascade unit + integration tests.

Covers the knowledge-vs-junk gate that replaced the legacy `init --auto`
parser-shape inference probe:

  - Stage-1 (pure-Python, no model): data-dump sniff, knowledge-root ADMIT,
    and the path-reject of knowledge-shaped fixtures under eval/ tests/.
  - Stage-2 (one-class centroid): admit/reject via a STUB embedder (no ONNX,
    so this whole file runs in a normal collected pytest pass), plus the
    cold-start and no-embedder fail-open contracts.
  - The synthetic-config builder: (dir, ext) grouping, walker-excluded leak
    closure, facet-name preservation.
  - The load-bearing seam: a registered TOML-LESS workspace still indexes its
    knowledge docs (>0 chunks) AND a present daecore.toml still wins (read
    support retained).

A real-embedder Stage-2 test is intentionally NOT here -- the centroid math is
embedder-agnostic and a deterministic stub exercises every branch; loading the
ONNX comprehension classifier in a multi-test file native-crashes the run.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.admission import (
    AdmissionReport,
    FileVerdict,
    _compile_ignore,
    _is_ignored,
    build_config_data,
    classify_workspace,
)

# ---------------------------------------------------------------------------
# Stage-1: data-dump sniff
# ---------------------------------------------------------------------------

def _write(root: Path, rel: str, body: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body, encoding="utf-8")
    return p


def test_stage1_rejects_jsonl_telemetry_dump(tmp_path):
    # A .jsonl telemetry dump: every line a standalone JSON object.
    body = "\n".join(
        f'{{"ts": {i}, "event": "click", "user": "u{i}"}}' for i in range(40)
    )
    _write(tmp_path, "docs/events.jsonl", body)
    report = classify_workspace(tmp_path, embed_fn=None)
    rejected = {v.rel_path for v in report.rejected}
    assert "docs/events.jsonl" in rejected
    reason = next(v.reason for v in report.rejected if v.rel_path == "docs/events.jsonl")
    assert "data dump" in reason


def test_stage1_rejects_uniform_line_length_dump(tmp_path):
    # A CSV-like dump: every row near-identical length, no JSON.
    body = "\n".join(f"row{i:04d},value,2026-06-20,active" for i in range(40))
    _write(tmp_path, "docs/table.txt", body)
    report = classify_workspace(tmp_path, embed_fn=None)
    assert "docs/table.txt" in {v.rel_path for v in report.rejected}


def test_stage1_admits_prose_under_knowledge_root(tmp_path):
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
    report = classify_workspace(tmp_path, embed_fn=None)
    admitted = {v.rel_path for v in report.admitted}
    assert "docs/retry.md" in admitted
    v = next(v for v in report.admitted if v.rel_path == "docs/retry.md")
    assert v.stage == "stage1"


def test_knowledge_shaped_fixture_under_eval_rejected_by_path(tmp_path):
    # The probe's only blind spot: a fixture byte-identical to a real lesson
    # log. It must be rejected BY PATH at the walker (eval/ is a skip-dir), so
    # it never reaches the embedding gate. Same content under docs/ admits.
    lesson_body = (
        "# Lessons\n\n"
        "- TRAP (2026-06-20): a real-looking lesson entry with a root cause and\n"
        "  a fix that reads exactly like a genuine knowledge doc would.\n"
        "- PATTERN (2026-06-20): another plausible reusable-approach entry.\n"
    )
    _write(tmp_path, "eval/fixtures/lessons.md", lesson_body)
    _write(tmp_path, "tests/data/lessons.md", lesson_body)
    _write(tmp_path, "docs/lessons.md", lesson_body)

    report = classify_workspace(tmp_path, embed_fn=None)
    all_seen = (
        {v.rel_path for v in report.admitted}
        | {v.rel_path for v in report.rejected}
    )
    # The eval/ and tests/ copies are pruned at the WALKER (skip-dir), so they
    # are neither admitted nor an admission-stage reject -- they never become
    # candidates at all.
    assert "eval/fixtures/lessons.md" not in all_seen
    assert "tests/data/lessons.md" not in all_seen
    # The docs/ copy is admitted.
    assert "docs/lessons.md" in {v.rel_path for v in report.admitted}


def test_multi_ext_discovery_md_txt_jsonl(tmp_path):
    # .md / .txt / .jsonl prose all discoverable; a junk .jsonl still rejected.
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
    report = classify_workspace(tmp_path, embed_fn=None)
    admitted = {v.rel_path for v in report.admitted}
    rejected = {v.rel_path for v in report.rejected}
    assert "docs/notes.txt" in admitted
    assert "docs/qa.jsonl" in admitted
    assert "docs/dump.jsonl" in rejected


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


def test_daecoreignore_rejects_matching_file_under_knowledge_root(tmp_path):
    # An operator can ignore a path even under docs/ (the ignore check runs
    # BEFORE the knowledge-root ADMIT shortcut). The ignored file routes through
    # a Stage-1 reject -> it lands in the synthetic source's exclude_globs.
    _write(tmp_path, ".daecoreignore", "docs/scratch/\n")
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted with several\n"
        "sentences of real content for the sniff to pass.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content the operator explicitly ignored via\n"
        ".daecoreignore even though it sits under docs/.\n",
    )
    report = classify_workspace(tmp_path, embed_fn=None)
    assert "docs/real.md" in {v.rel_path for v in report.admitted}
    rejected = {v.rel_path: v for v in report.rejected}
    assert "docs/scratch/wip.md" in rejected
    assert ".daecoreignore" in rejected["docs/scratch/wip.md"].reason


def test_absent_daecoreignore_is_noop(tmp_path):
    _write(
        tmp_path, "docs/a.md",
        "# A\n\nKnowledge prose admitted normally; no .daecoreignore present so\n"
        "nothing extra is excluded.\n",
    )
    report = classify_workspace(tmp_path, embed_fn=None)
    assert "docs/a.md" in {v.rel_path for v in report.admitted}
    assert not (tmp_path / ".daecoreignore").exists()


# ---------------------------------------------------------------------------
# Stage-2: one-class centroid (stub embedder, no ONNX)
# ---------------------------------------------------------------------------

class _DirectionEmbedder:
    """Deterministic stub: maps a marker substring to a fixed unit direction.

    Lets a test build a centroid pointing one way and place an UNSURE file's
    sample either near it (admit) or orthogonal (reject) -- exercising the gate
    math with zero model dependency.
    """

    def __init__(self, mapping: dict[str, np.ndarray], default: np.ndarray):
        self._mapping = mapping
        self._default = default

    def embed(self, texts, batch_size=None, parallel=None):
        out = []
        for t in texts:
            vec = self._default
            for marker, v in self._mapping.items():
                if marker in t:
                    vec = v
                    break
            out.append(vec.astype(np.float32))
        return out


def test_stage2_admits_unsure_near_centroid(tmp_path):
    # Three ADMIT docs under a knowledge root point "north"; an UNSURE root-level
    # file also reads "north" -> admitted by the centroid gate.
    near = np.array([1.0, 0.0, 0.0])
    for i in range(3):
        _write(
            tmp_path, f"docs/k{i}.md",
            f"# Knowledge {i} NORTH\n\nReal documentation body for doc {i} with\n"
            "enough sentences of varying length to look like genuine prose.\n",
        )
    _write(
        tmp_path, "NORTH_NOTE.md",
        "# A root note NORTH\n\nProse at the repo root, outside any knowledge\n"
        "root, so Stage-1 leaves it UNSURE for the centroid gate to judge.\n",
    )
    embedder = _DirectionEmbedder({"NORTH": near}, default=np.array([0.0, 1.0, 0.0]))
    report = classify_workspace(tmp_path, embed_fn=embedder.embed)
    assert "NORTH_NOTE.md" in {v.rel_path for v in report.admitted}
    v = next(v for v in report.admitted if v.rel_path == "NORTH_NOTE.md")
    assert v.stage == "stage2"


def test_stage2_rejects_unsure_orthogonal_to_centroid(tmp_path):
    near = np.array([1.0, 0.0, 0.0])
    far = np.array([0.0, 1.0, 0.0])
    for i in range(3):
        _write(
            tmp_path, f"docs/k{i}.md",
            f"# Knowledge {i} NORTH\n\nReal documentation body for doc {i} with\n"
            "enough sentences of varying length to look like genuine prose.\n",
        )
    _write(
        tmp_path, "EAST_NOTE.md",
        "# A root note EAST\n\nProse at the repo root that the stub embedder maps\n"
        "orthogonal to the knowledge centroid, so the gate rejects it.\n",
    )
    embedder = _DirectionEmbedder(
        {"NORTH": near, "EAST": far}, default=far,
    )
    report = classify_workspace(tmp_path, embed_fn=embedder.embed)
    assert "EAST_NOTE.md" in {v.rel_path for v in report.rejected}
    v = next(v for v in report.rejected if v.rel_path == "EAST_NOTE.md")
    assert v.stage == "stage2"


def test_stage2_cold_start_admits_all_unsure(tmp_path):
    # Only ONE admit doc (< CENTROID_MIN_ADMIT_DOCS) -> fail-open: the unsure
    # root note is admitted with no centroid, never rejected.
    _write(
        tmp_path, "docs/only.md",
        "# Only doc\n\nThe single knowledge-root doc; too few to trust a\n"
        "centroid, so the gate must not reject anything.\n",
    )
    _write(
        tmp_path, "ROOT_NOTE.md",
        "# Root note\n\nA prose note outside any knowledge root, left UNSURE by\n"
        "Stage-1 and admitted by cold-start fail-open.\n",
    )

    def _boom(texts):  # must never be called in cold-start
        raise AssertionError("embedder must not run when ADMIT docs < floor")

    report = classify_workspace(tmp_path, embed_fn=_boom)
    assert "ROOT_NOTE.md" in {v.rel_path for v in report.admitted}
    v = next(v for v in report.admitted if v.rel_path == "ROOT_NOTE.md")
    assert v.stage == "cold-start"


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
    report = classify_workspace(tmp_path, embed_fn=None)
    assert "STRAY.md" in {v.rel_path for v in report.admitted}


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

    report = classify_workspace(tmp_path, embed_fn=_boom)
    assert "STRAY.md" in {v.rel_path for v in report.admitted}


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
        rejected=(FileVerdict("docs/junk.jsonl", "reject", "stage1", "dump"),),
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
    from daecore.auto_init.walker import ExcludedPath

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


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _build_global(global_config, registry):
    from daecore.retrieval import indexer
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        return indexer.build_global_index(global_config, registry)


def _chunks_by_workspace(index_path: Path) -> dict[str, int]:
    conn = sqlite3.connect(str(index_path))
    try:
        return {
            wsid: n
            for wsid, n in conn.execute(
                "SELECT workspace_id, COUNT(*) FROM chunks "
                "WHERE memory_class='corpus' GROUP BY workspace_id"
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
        sources_origin="autodetect",
        added_at="2026-06-20T00:00:00Z",
    )


def test_tomlless_workspace_indexes_nonzero_chunks(tmp_path):
    """The run_auto_init-deletion footgun guard.

    A registered workspace with NO daecore.toml must still index its knowledge
    docs (convention discovery via the admission cascade), while a junk .jsonl
    and a knowledge-shaped fixture under eval/ are filtered out.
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
    # Junk that must NOT be indexed.
    (docs / "telemetry.jsonl").write_text(
        "\n".join(f'{{"ts": {i}, "event": "x"}}' for i in range(40)),
        encoding="utf-8",
    )
    # Knowledge-shaped fixture under eval/ -- path-rejected at the walker.
    evald = repo / "eval"
    evald.mkdir()
    (evald / "fixture.md").write_text(
        "# Fixture\n\nByte-plausible knowledge content that must be path-rejected\n"
        "so it never reaches the index.\n",
        encoding="utf-8",
    )
    # NO daecore.toml written.
    assert not (repo / "daecore.toml").exists()

    register_workspace(_entry("ws-a", repo, "repo-a"))
    # In global mode the active config is resolved from the registry; build it
    # by loading the (absent) toml with the repo root, which flips to global via
    # the registry presence.
    cfg = load_config(repo_root=repo)
    assert cfg.is_global is True

    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    assert by_wsid.get("ws-a", 0) >= 1, "toml-less workspace must index its docs"

    # The junk .jsonl and the eval/ fixture must not have contributed chunks:
    # the only indexed source_path should be the guide.
    conn = sqlite3.connect(str(cfg.index_path))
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


def test_present_toml_still_wins_over_admission(tmp_path):
    """daecore.toml read-support retained: a present toml bypasses admission."""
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
    (repo / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    register_workspace(_entry("ws-b", repo, "repo-b"))
    cfg = load_config(repo_root=repo)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-b", 0) >= 1


def test_autodetect_loads_embedder_once_for_stage2(tmp_path):
    """The lazy-load seam loads the Stage-2 embedder ONCE per workspace.

    `make_embedder` is not memoized -- it builds a fresh model every call (the
    >1000s `factory_call` on cold disk). `stage2_admit_unsure` invokes the
    `embed_fn` twice in one pass (centroid build, then the unsure samples). The
    `_embed_fn` closure must memoize the model so both calls reuse one instance;
    otherwise the lazy-load-only-on-UNSURE seam loads the model twice, doubling
    exactly the cost the seam exists to bound.

    Needs a workspace with UNSURE files AND >= CENTROID_MIN_ADMIT_DOCS admits so
    Stage-2 actually fires (the happy-path seam test is all-knowledge-root ->
    no UNSURE -> Stage-2 never runs -> would not exercise this at all).
    """
    from daecore.retrieval import indexer

    repo = tmp_path / "repo-c"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    # >= 3 knowledge-root docs -> Stage-1 ADMIT -> a trusted centroid.
    for i in range(3):
        (docs / f"k{i}.md").write_text(
            f"# Knowledge {i}\n\nReal documentation body number {i} with several\n"
            "sentences of varying length so the dump sniff reads it as prose.\n",
            encoding="utf-8",
        )
    # A root-level prose note -> Stage-1 UNSURE -> forces Stage-2 to run.
    (repo / "STRAY.md").write_text(
        "# Stray note\n\nRoot-level prose outside any knowledge root, left UNSURE\n"
        "by Stage-1 so the centroid gate (and its embedder) must run.\n",
        encoding="utf-8",
    )

    calls = {"n": 0}

    def _factory(*args, **kwargs):
        calls["n"] += 1
        return _FakeEmbedder()

    with mock.patch.object(indexer, "make_embedder", side_effect=_factory):
        # Stage-2's embed is opt-in: `embed_for_admission=True` is the index
        # BUILD path; the signature-fold / recall / watcher callers resolve
        # without it. This test pins the model memoization ON that opt-in path.
        cfg = indexer._autodetect_workspace_config(
            repo, embedder_model="daecore/x", embed_for_admission=True,
        )

    assert cfg is not None, "autodetect must build a config for a toml-less repo"
    assert calls["n"] == 1, (
        f"embedder built {calls['n']} times; the Stage-2 _embed_fn closure must "
        "memoize the model so both embed_fn calls reuse one instance"
    )


def test_autodetect_default_does_not_load_embedder(tmp_path):
    """REGRESSION (daemon crash-loop / `/mcp` timeout): autodetect WITHOUT
    `embed_for_admission` must never load the embedder, even with UNSURE files.

    The registry-signature fold, the recall-tool surface, and the watcher's
    routing map all resolve toml-less workspaces on hot paths (every CLI call,
    the daemon startup, a file event). They need only the source LIST, so
    Stage-2 must fail-open (admit all unsure, load no model) by default --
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
    # A stray UNSURE file -> Stage-2 WOULD fire if embedding were on by default.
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
        cfg = indexer._autodetect_workspace_config(repo, embedder_model="daecore/x")

    assert cfg is not None, "autodetect must still build a config (fail-open admit)"
    assert calls["n"] == 0, (
        f"embedder built {calls['n']} times on the default (no-embed) autodetect "
        "path; the signature/recall/watcher hot paths must never trigger an embed"
    )
    assert {s.path for s in cfg.sources}, "fail-open admission must still yield sources"
