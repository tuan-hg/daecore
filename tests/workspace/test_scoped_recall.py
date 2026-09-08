"""Scoped recall across registered workspaces.

Covers the request's workspace selector, corpus eligibility, and the global
memory channel.

Where a request's own workspace comes from is `test_request_scope.py`; what a
selector is allowed to name is `test_selectors.py`. This file is about what the
corpus channel does once membership is decided.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests._helpers.model_stubs import model_free_release_stack

import pytest

import daecore.server as server
from daecore.config import ConfigError
from daecore.retrieval import indexer
from daecore.retrieval.searcher import SemanticSearcher
from daecore.retrieval.selection import ChunkSelection
from daecore.storage.index_generations import resolve_index_path
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests._config_factory import load_test_config as load_config

_INDEX_KEY = b"W" * 32


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-14T00:00:00Z",
    )


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")





# ---------------------------------------------------------------------------
# workspaces= -> workspace_ids resolver
# ---------------------------------------------------------------------------

def _fake_global_config():
    return SimpleNamespace(
        is_global=True,
        embedder_model="m",
    )


class TestResolveWorkspaceIds:
    def test_default_uses_this_requests_current_workspace(self, tmp_path):
        root = tmp_path / 'a'
        root.mkdir()
        register_workspace(_entry('ws-a', root, 'repo-a'))
        selection = server._resolve_workspace_ids(_fake_global_config(), cwd=str(root))
        assert (selection.state, selection.workspace_ids) == ('pinned', ('ws-a',))

    @pytest.mark.parametrize('selector', [None, '', ' ', 'active', 'global', 'ws-a', 'repo-a', 'ws-a,ws-b', '*', [], ['']])
    def test_retired_or_malformed_scope_forms_are_refused(self, tmp_path, selector):
        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        with pytest.raises(ValueError):
            server._resolve_workspace_ids(_fake_global_config(), selector)

    def test_all_compiles_only_enabled_members_including_an_empty_registry(self, tmp_path):
        from daecore.workspace.registry import set_workspace_disabled

        empty = server._resolve_workspace_ids(_fake_global_config(), 'all')
        assert (empty.state, empty.workspace_ids) == ('pinned', ())
        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        register_workspace(_entry('ws-b', tmp_path / 'b', 'repo-b'))
        assert server._resolve_workspace_ids(_fake_global_config(), 'all').workspace_ids == ('ws-a', 'ws-b')
        set_workspace_disabled('ws-b', True)
        assert server._resolve_workspace_ids(_fake_global_config(), 'all').workspace_ids == ('ws-a',)
        set_workspace_disabled('ws-a', True)
        assert server._resolve_workspace_ids(_fake_global_config(), 'all').workspace_ids == ()

    def test_exact_public_names_resolve_and_partial_errors_never_widen(self, tmp_path):
        from daecore.workspace.registry import set_workspace_disabled

        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        register_workspace(_entry('ws-b', tmp_path / 'b', 'repo-b'))
        assert server._resolve_workspace_ids(_fake_global_config(), ['repo-b', 'repo-a']).workspace_ids == ('ws-a', 'ws-b')
        for names in (['repo-a', 'unknown'], ['Repo-a'], ['ws-a'], ['repo-a', 'repo-a']):
            with pytest.raises(ValueError):
                server._resolve_workspace_ids(_fake_global_config(), names)
        set_workspace_disabled('ws-b', True)
        with pytest.raises(ValueError, match='disabled'):
            server._resolve_workspace_ids(_fake_global_config(), ['repo-a', 'repo-b'])

    def test_ambiguous_names_require_the_exact_displayed_label(self, tmp_path):
        from daecore.workspace.scope import display_label

        register_workspace(_entry('ws-a', tmp_path / 'a', 'same-name'))
        register_workspace(_entry('ws-b', tmp_path / 'b', 'same-name'))
        with pytest.raises(ValueError, match='ambiguous'):
            server._resolve_workspace_ids(_fake_global_config(), ['same-name'])
        registry = load_registry()
        label = display_label(registry.get('ws-a'), registry)
        assert server._resolve_workspace_ids(_fake_global_config(), [label]).workspace_ids == ('ws-a',)


# ---------------------------------------------------------------------------
# Corpus _rowids_for_workspace filter + NULL exemption (composition)
# ---------------------------------------------------------------------------

def _build_two_workspace_index(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        b, doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))
    # Registration and stanza authorship are one unit in production intake;
    # mirror it here or the per-workspace resolve fails the exactly-one-stanza
    # contract. The repo daecore.toml written by _make_workspace is inert.
    sync_authority_with_registry({
        "ws-a": docs_source_stanza("ws-a"),
        "ws-b": docs_source_stanza("ws-b"),
    })
    cfg = load_config(a / "daecore.toml", repo_root=a)
    with model_free_release_stack():
        from daecore.operations.contract import Initiator
        from daecore.operations.runtime import operation_scope

        with operation_scope("daecore.cli.refresh", initiator=Initiator.INTERNAL):
            indexer.build_global_index(
                cfg,
                load_registry(),
                target_encryption_key=_INDEX_KEY,
            )
    return cfg


def _rowids_for(index_path, wsid):
    # Builds go generational (index.db.gen-NNNN + pointer flip); resolve the
    # logical base path to the currently-served generation before opening a
    # raw connection, or this silently connects to a nonexistent/empty file.
    from daecore import storage

    conn = storage.open_db(
        resolve_index_path(index_path),
        encryption_key=_INDEX_KEY,
    )
    try:
        return {
            int(r[0])
            for r in conn.execute(
                "SELECT rowid FROM chunks WHERE workspace_id = ?", (wsid,)
            )
        }
    finally:
        conn.close()


def _open_searcher(cfg) -> SemanticSearcher:
    # SemanticSearcher._load() pre-checks Path(db_path).exists() on the
    # LOGICAL path before ever calling storage.open_db (which self-resolves
    # the pointer). Under the generational layout the bare base file doesn't
    # exist once a pointer is installed, so an unresolved path here leaves
    # searcher.conn = None. Resolve first, matching the production call
    # sites that open an already-built index (e.g. server/lifecycle.py's
    # get_searcher).
    with mock.patch(
        "daecore.storage.index_key.resolve_index_key",
        return_value=_INDEX_KEY,
    ):
        return SemanticSearcher(
            str(resolve_index_path(cfg.index_path)),
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        )


def _selected_rowids(searcher, workspace_ids):
    selection = (ChunkSelection.corpus(state=None) & ChunkSelection.workspaces(workspace_ids)) | ChunkSelection.memory()
    return {int(r[0]) for r in searcher.conn.execute(
        'SELECT c.rowid FROM chunks c WHERE ' + selection.sql, selection.parameters,
    )}


class TestWorkspaceEligibility:
    def test_in_filter_excludes_other_workspace(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        rows_a = _rowids_for(cfg.index_path, "ws-a")
        rows_b = _rowids_for(cfg.index_path, "ws-b")
        assert rows_a and rows_b  # both workspaces produced corpus rows

        searcher = _open_searcher(cfg)
        try:
            scoped = _selected_rowids(searcher, ("ws-a",))
            assert rows_a <= scoped, "ws-a corpus rows must be in scope"
            assert not (rows_b & scoped), "ws-b corpus rows must be excluded"
        finally:
            searcher.close()

    def test_null_workspace_corpus_rows_are_excluded(self, tmp_path):
        # Strict corpus selection is fail-closed: an unstamped corpus row cannot
        # prove membership in the selected workspace.  Store-owned memory rows
        # remain global through the separate memory_id exemption below.
        cfg = _build_two_workspace_index(tmp_path)
        rows_b = _rowids_for(cfg.index_path, "ws-b")

        from daecore import storage

        conn = storage.open_db(
            resolve_index_path(cfg.index_path),
            encryption_key=_INDEX_KEY,
        )
        try:
            conn.execute("UPDATE chunks SET workspace_id = NULL WHERE workspace_id = 'ws-b'")
            conn.commit()
        finally:
            conn.close()

        searcher = _open_searcher(cfg)
        try:
            scoped = _selected_rowids(searcher, ("ws-a",))
            assert not (rows_b & scoped), "NULL-workspace corpus rows must fail closed"
        finally:
            searcher.close()

    def test_stamped_memory_rows_stay_exempt(self, tmp_path):
        # A memory row stamped with its origin workspace_id (non-NULL) must STILL
        # survive a scoped corpus filter: memory is governed by its own scope
        # axis, not the corpus workspace filter. Exemption is by a non-NULL
        # memory_id, not by NULL workspace_id.
        cfg = _build_two_workspace_index(tmp_path)
        from daecore import storage
        from tests._helpers.evidence_ids import mem_ref

        conn = storage.open_db(
            resolve_index_path(cfg.index_path),
            encryption_key=_INDEX_KEY,
        )
        try:
            conn.execute(
                f"""UPDATE chunks
                   SET memory_id = '{mem_ref("scoped-recall-stamp")}',
                       correction_revision_identity = 'rev-test',
                       corpus_state = NULL,
                       corpus_state_reason = NULL,
                       coverage_state = NULL,
                       coverage_gap_evidence = NULL,
                       clock_confidence = NULL
                   WHERE workspace_id = 'ws-b'"""
            )
            conn.commit()
            stamped = {
                int(r[0])
                for r in conn.execute(
                    "SELECT rowid FROM chunks WHERE workspace_id = 'ws-b'"
                )
            }
        finally:
            conn.close()
        assert stamped  # the re-tagged rows exist

        searcher = _open_searcher(cfg)
        try:
            scoped = _selected_rowids(searcher, ("ws-a",))
            assert stamped <= scoped, (
                "stamped memory rows must be exempt via memory_id, not NULL "
                "workspace_id"
            )
        finally:
            searcher.close()

    def test_separate_workspace_selections_do_not_alias(self, tmp_path):
        cfg = _build_two_workspace_index(tmp_path)
        searcher = _open_searcher(cfg)
        try:
            a_only = _selected_rowids(searcher, ("ws-a",))
            both = _selected_rowids(searcher, ("ws-a", "ws-b"))
            # Each predicate preserves its own workspace membership.
            assert both >= a_only
            assert len(both) > len(a_only)
        finally:
            searcher.close()




class TestNoProjectIdAxis:
    def test_searcher_recall_path_reads_no_project_id(self):
        # Boundary: the soft-scoping path must NEVER read the multi-CLIENT
        # project_id / store.enc encryption axis — it lives within ONE operator
        # trust domain (the corpus workspace_id axis only). Assert the source of
        # the per-request cwd-boost methods carries no such reference.
        import inspect

        from daecore.retrieval import searcher as searcher_mod
        for name in ("_rank_snapshot", "_fetch_rows", "_dense_retrieve", "_bm25_retrieve_scored"):
            src = inspect.getsource(getattr(searcher_mod.SemanticSearcher, name))
            # Strip comments + docstrings: the boundary note above legitimately
            # NAMES project_id to declare the axis is untouched. The contract is
            # that no executable line READS it.
            code_lines = []
            for line in src.splitlines():
                stripped = line.strip()
                if stripped.startswith('#'):
                    continue
                code = line.split('#', 1)[0]
                code_lines.append(code)
            code = "\n".join(code_lines)
            assert "project_id" not in code, f"{name} must not read project_id"
            assert "store.enc" not in code, f"{name} must not read store.enc"




# ---------------------------------------------------------------------------
# Retired memory-scope configuration
# ---------------------------------------------------------------------------

class TestMemoryScopeCoherence:
    def test_retired_scope_table_fails_loud(self, tmp_path):
        a = tmp_path / "a"
        a.mkdir(parents=True, exist_ok=True)
        (a / "daecore.toml").write_text(
            'schema_version = 1\n\n[scope]\nmode = "strict"\n\n'
            '[[sources]]\nname = "docs"\npath = "docs"\nrecursive = true\n'
            'glob = "*.md"\n',
            encoding="utf-8",
        )
        (a / "docs").mkdir(exist_ok=True)
        (a / "docs" / "a.md").write_text("# A\n\nAlpha body content.\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=r"\[scope\] is retired"):
            load_config(a / "daecore.toml", repo_root=a)

    def test_config_has_no_memory_scope_axis(self, tmp_path):
        a = tmp_path / "solo"
        _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content body here.\n")
        cfg = load_config(a / "daecore.toml", repo_root=a)
        assert cfg.is_global is True
        assert not hasattr(cfg, "scope")
