"""The receipt of a discovery pass, and the sources and builds made from it.

  - Every eligible file is taken, whatever its text looks like; no model runs.
  - The composed ignore policy leaves files and folders out before they are
    captured, and a repository-local `.daecoreignore` is never read.
  - The receipt fingerprints the candidates its own walk captured.
  - The source builder: (dir, ext) grouping, facet-name preservation, and names
    the configuration loader accepts.
  - A registered workspace with no declared sources still indexes its
    documents, and declared sources still win.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
from pathlib import Path
from unittest import mock

import pytest

from daecore.admission.receipt import ELIGIBLE_REASON, receipt_for_workspace
from daecore.admission.report import AdmissionReport, FileVerdict
from daecore.admission.source_naming import build_config_data
from daecore.eligibility import ExcludedPath
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval.workspace_admission import WorkspaceAdmission
from tests._helpers.embedders import FakeEmbedder
from tests.admission._support import _write

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


def test_every_eligible_file_is_taken_whatever_its_text_looks_like(tmp_path):
    _write(tmp_path, 'docs/guide.md', '# Guide\n\nOperator-authored knowledge.\n')
    _write(tmp_path, 'notes/numbers.md', '\n'.join(f'{i:06d} {i * 7:06d}' for i in range(200)))
    _write(tmp_path, 'events.md', '\n'.join(f'{{"ts": {i}, "event": "generated"}}' for i in range(40)))

    report = receipt_for_workspace(tmp_path)

    assert set(report.admitted_paths) == ({'docs/guide.md', 'notes/numbers.md', 'events.md'})
    assert {(v.verdict, v.stage, v.reason) for v in report.admitted} == {('admit', 'eligible', ELIGIBLE_REASON)}
    assert report.rejected == ()


# ---------------------------------------------------------------------------
# Ignore policy
# ---------------------------------------------------------------------------

def test_ignore_policy_leaves_out_a_matching_file_before_it_is_captured(tmp_path):
    # An operator can ignore a path even under docs/. The eligibility rules
    # leave the file out before it is captured, so it never joins the
    # admitted paths.
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content the operator explicitly ignored via the\n"
        "composed ignore policy even though it sits under docs/.\n",
    )
    report = receipt_for_workspace(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ("docs/scratch/wip.md",)))
    assert "docs/real.md" in {v.rel_path for v in report.admitted}
    assert "docs/scratch/wip.md" not in {v.rel_path for v in report.rejected}
    assert ExcludedPath("docs/scratch/wip.md", "ignore policy excludes this file") in report.walker_excluded


def test_an_ignored_directory_is_pruned_by_the_walk(tmp_path):
    # A DIRECTORY ignore excludes the whole subtree at enumeration time: the
    # walk prunes it (walker-excluded evidence), so its files are never
    # captured. Non-recursive synthetic sources cannot re-reach a
    # pruned subtree, so the coverage identity holds without per-file rejects.
    _write(
        tmp_path, "docs/real.md",
        "# Real\n\nGenuine knowledge prose that should be admitted.\n",
    )
    _write(
        tmp_path, "docs/scratch/wip.md",
        "# WIP\n\nScratch content under an ignored directory.\n",
    )
    report = receipt_for_workspace(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path, ("docs/scratch/",)))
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
    # exclude docs/a.md has no effect on discovery.
    _write(tmp_path, ".daecoreignore", "docs/a.md\n")
    _write(
        tmp_path, "docs/a.md",
        "# A\n\nKnowledge prose admitted normally; the repo-local ignore file\n"
        "is inert so nothing extra is excluded.\n",
    )
    report = receipt_for_workspace(tmp_path)
    assert "docs/a.md" in {v.rel_path for v in report.admitted}


# ---------------------------------------------------------------------------
# Discovery-lane provenance
# ---------------------------------------------------------------------------

def test_a_discovered_file_is_stamped_as_cascade(tmp_path):
    _write(tmp_path, "docs/guide.md", "# Guide\n\nA guide with a few sentences of real content.\n")
    report = receipt_for_workspace(tmp_path)
    v = next(v for v in report.admitted if v.rel_path == "docs/guide.md")
    assert v.discovered_by == "cascade"


def test_the_receipt_fingerprints_the_exact_walker_candidates(tmp_path):
    """The receipt owns the candidate snapshot used by the build.

    Persisting a later independent walk could certify files this pass never
    captured, so the snapshot holds the fingerprints of its own candidates.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    guide = docs / "guide.md"
    guide.write_text("# Guide\n\nOperator-authored knowledge.\n", encoding="utf-8")

    report = receipt_for_workspace(tmp_path)

    assert report.discovery_inventory is not None
    assert report.discovery_inventory.complete is True
    fingerprints = {
        item.rel_path: item.sha256
        for item in report.discovery_inventory.candidates
    }
    assert fingerprints["docs/guide.md"] == hashlib.sha256(guide.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Synthetic-config builder
# ---------------------------------------------------------------------------

def test_build_config_groups_by_dir_and_suffix(tmp_path):
    report = AdmissionReport(
        root=tmp_path,
        admitted=(
            FileVerdict("docs/a.md", "admit", "eligible", "x"),
            FileVerdict("docs/b.txt", "admit", "eligible", "x"),
            FileVerdict("README.md", "admit", "eligible", "x"),
        ),
        rejected=(FileVerdict(
            "docs/junk.txt", "reject", "extraction", "no text layer",
        ),),
        walker_excluded=(),
    )
    data = build_config_data(report)
    assert set(data) == {"sources"}
    # One source per folder and suffix, taking the folder's own files. The
    # receipt's admitted paths, not exclusion lines, keep rejected files out.
    assert all(set(source) == {"name", "path", "files"} for source in data["sources"])
    by_files = {(s["path"], *s["files"]): s for s in data["sources"]}
    assert set(by_files) == {("docs", "/*.md"), ("docs", "/*.txt"), (".", "/*.md")}
    assert by_files[(".", "/*.md")]["name"] == "top_level_md"


def test_a_discovered_source_takes_only_admitted_files(tmp_path):
    # Rejected and walker-dropped files (an oversize CHANGELOG, an empty file)
    # stay on disk where the source's `files` line matches them; the admitted
    # paths in the receipt keep them out.
    from daecore.config import Config
    from daecore.retrieval.build.discovery import paths_for_source
    from daecore.retrieval.workspace_resolution import sources_from_admission_report

    for name in ("real.md", "junk.md", "CHANGELOG.md", "empty.md"):
        _write(tmp_path, f"docs/{name}", "# Note\n")
    report = AdmissionReport(
        root=tmp_path,
        admitted=(FileVerdict("docs/real.md", "admit", "eligible", "x"),),
        rejected=(FileVerdict("docs/junk.md", "reject", "extraction", "x"),),
        walker_excluded=(
            ExcludedPath("docs/CHANGELOG.md", "too large"),
            ExcludedPath("docs/empty.md", "empty file"),
        ),
    )
    config = Config(
        repo_root=tmp_path, config_path=None, index_path=tmp_path / "index.db",
        embedder_model="test", reranker_model="test",
        sources=sources_from_admission_report(report), admission_report=report,
    )
    [source] = config.sources
    assert paths_for_source(config, source) == [tmp_path / "docs" / "real.md"]


def test_build_config_preserves_facet_dir_name():
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict("decisions/adr-001.md", "admit", "eligible", "x"),),
        rejected=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    # A dir literally named `decisions` keeps that name so the indexer's
    # source-name facet tier fires.
    assert data["sources"][0]["name"] == "decisions"


def test_build_config_empty_when_nothing_admitted():
    report = AdmissionReport(
        root=Path("."), admitted=(), rejected=(), walker_excluded=(),
    )
    data = build_config_data(report)
    assert data["sources"] == []


# The source-name pattern the config loader enforces.
_SOURCE_NAME = r'[a-z][a-z0-9_]{0,31}'


def test_deep_dir_source_name_survives_loader_parse(tmp_path):
    """A >=3-level knowledge dir must build a VALID source name through the
    real loader.

    `_source_name_for_dir` joins every path segment; an ordinary deep doc dir
    (`docs/decisions/payment-processing` -> 33 chars) overflows the loader's
    `^[a-z][a-z0-9_]{0,31}$` source-name regex. Unchecked, `_parse_source`
    raises `ConfigError`, the WHOLE autodetect config build aborts, and the
    indexer's broad `except` turns that into a silent `return None` -> zero
    chunks for the entire toml-less workspace. The name must be capped.

    This drives `build_config_data` -> `config_from_source_payload` (where name
    validation lives), NOT just the data builder -- a `build_config_data`-only
    assertion passes even when the name overflows.
    """
    from daecore.config import config_from_source_payload

    deep = "docs/decisions/payment-processing"
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict(f"{deep}/adr.md", "admit", "eligible", "x"),),
        rejected=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    # The load-bearing assertion: the loader parses it without raising.
    cfg = config_from_source_payload(data, repo_root=tmp_path)
    assert len(cfg.sources) == 1
    name = cfg.sources[0].name
    assert re.fullmatch(_SOURCE_NAME, name), f"{name!r} ({len(name)}) overflows the loader regex"


def test_deep_dir_two_extensions_survive_loader_parse(tmp_path):
    """The collision-break re-cap guard.

    Two admitted extensions in the SAME deep dir produce the same base name;
    the second collision-breaks to `<base>_2`. If the base is already at the
    32-char cap, the `_2` suffix pushes it to 33 -> `ConfigError` -> the same
    silent zero-chunk failure on the SECOND source. Every final unique name
    (after the suffix) must satisfy the loader regex.
    """
    from daecore.config import config_from_source_payload

    deep = "docs/architecture/decision-records"
    report = AdmissionReport(
        root=Path("."),
        admitted=(
            FileVerdict(f"{deep}/a.md", "admit", "eligible", "x"),
            FileVerdict(f"{deep}/b.txt", "admit", "eligible", "x"),
        ),
        rejected=(),
        walker_excluded=(),
    )
    data = build_config_data(report)
    cfg = config_from_source_payload(data, repo_root=tmp_path)
    names = [s.name for s in cfg.sources]
    assert len(names) == 2
    assert len(set(names)) == 2, f"names not unique: {names}"
    for name in names:
        assert re.fullmatch(_SOURCE_NAME, name), f"{name!r} ({len(name)}) overflows the loader regex"


# ---------------------------------------------------------------------------
# Load-bearing seam: TOML-less workspace still indexes (>0 chunks)
# ---------------------------------------------------------------------------

_DIM = 768
_INDEX_KEY = b"a" * 32


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch, _daecore_env_isolation):
    # Keep Daecore's generated logs outside the workspace being classified.
    # Background mutation workers may emit while discovery snapshots the root;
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
    from daecore.retrieval import embedders
    from daecore.retrieval.build import global_build
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=FakeEmbedder(dim=_DIM, value=1.0)
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        return global_build.build_global_index(
            global_config,
            registry,
            target_encryption_key=_INDEX_KEY,
        )


def _chunks_by_workspace(index_path: Path) -> dict[str, int]:
    # Use the posture-aware evidence reader: fresh generations are SQLCipher,
    # and a raw stdlib sqlite connection correctly refuses them.
    from daecore.storage.index import connections
    conn = connections.open_db_readonly(index_path, encryption_key=_INDEX_KEY)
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
    docs (convention discovery), while an
    operator-excluded text file is filtered out. A fixture folder is read like
    any other folder: its name carries no meaning.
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
    # JSON-shaped text is not itself junk evidence. Pin this known telemetry
    # path with the operator-authoritative exclusion mechanism (the workspace
    # stanza's ignore layer).
    (docs / "telemetry.txt").write_text(
        "\n".join(f'{{"ts": {i}, "event": "x"}}' for i in range(40)),
        encoding="utf-8",
    )
    # A knowledge-shaped evaluation fixture: indexed like the guide.
    evald = repo / "eval" / "fixtures"
    evald.mkdir(parents=True)
    (evald / "fixture.md").write_text(
        "# Fixture\n\nByte-plausible knowledge content in a fixture folder, which\n"
        "the shipped ignore lines no longer leave out of the index.\n",
        encoding="utf-8",
    )
    # NO stanza sources declared — pure convention discovery.

    register_workspace(_entry("ws-a", repo, "repo-a"))
    from daecore.admission.discovery import DEFAULT_NOISE_IGNORE_PATTERNS
    from daecore.paths import home
    from tests._authority_fixtures import write_authority
    # The packaged template ships the noise defaults as the installation
    # [ignore] layer; mirror that here.
    write_authority(
        home(),
        workspace_ids=("ws-a",),
        global_ignore=tuple(DEFAULT_NOISE_IGNORE_PATTERNS),
        stanza_bodies={
            "ws-a": (
                '[workspace."ws-a".ignore]\n'
                'patterns = ["docs/telemetry.txt"]'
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

    # The excluded .txt must not have contributed chunks; the fixture did.
    from daecore.storage.index import connections
    conn = connections.open_db_readonly(cfg.index_path, encryption_key=_INDEX_KEY)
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
    assert "telemetry.txt" not in joined
    assert "guide.md" in joined and "fixture.md" in joined


def test_declared_stanza_sources_win_over_discovery(tmp_path, controlled_embedder_assets):
    """Declared stanza sources are sovereign: they index without discovery."""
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
                'name = "docs"\npath = "docs"\nfiles = ["*.md"]'
            ),
        },
    )
    cfg = load_config(repo_root=repo)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-b", 0) >= 1


def test_resolving_a_workspace_builds_no_model(tmp_path):
    """The registry signature, the recall tools and the watcher resolve workspaces on hot paths."""
    from daecore.retrieval import embedders, workspace_resolution

    repo = tmp_path / "repo-d"
    for i in range(3):
        _write(repo, f"docs/k{i}.md", f"# Knowledge {i}\n\nReal documentation body number {i}.\n")
    _write(repo, "STRAY.md", "# Stray note\n\nRoot-level prose.\n")

    with mock.patch.object(embedders, "make_embedder", side_effect=AssertionError("no model may be built")):
        cfg = workspace_resolution.autodetect_workspace_config(WorkspaceAdmission(repo))

    assert cfg is not None
    assert {s.path for s in cfg.sources}
