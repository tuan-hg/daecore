"""build_index / build_index_into — ScannerUnavailableError handling.

Covers the fail-closed scanner gate on the SOLE build core
(`_build_global_index_core`). When a workspace's
auto-parser sources can't be scanned (the injection scanner is unavailable):

1. build_index re-raises ScannerUnavailableError when the scanner is missing
   and auto-parser sources are present (no silent partial/empty index).
2. DAECORE_ALLOW_EMPTY_REBUILD=1 relaxes the gate, building from non-auto
   sources only (explicit opt-out for broken environments).
3. build_index_into re-raises ScannerUnavailableError regardless of
   DAECORE_ALLOW_EMPTY_REBUILD — the warmup orchestrator decides.

These contracts moved from the deleted single-repo `_build_index_core` (which
raised in the `build_index` wrapper before any destructive op) to the global
core's per-workspace collect step. The module-level `_collect_chunks` patch
still intercepts it because the core calls `_collect_chunks(pcfg)` per workspace.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from unittest import mock

import pytest


def _stub_sqlite_vec():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()

from daecore.config import load_config  # noqa: E402
from daecore.retrieval import indexer  # noqa: E402
from daecore.retrieval.indexer import ScannerUnavailableError  # noqa: E402
from daecore.storage.index_generations import index_exists  # noqa: E402
from daecore.workspace.registry import (  # noqa: E402
    WorkspaceEntry,
    register_workspace,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _make_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "a.md").write_text("# A\n\nSome body content.\n", encoding="utf-8")


def _register(root: Path) -> None:
    register_workspace(
        WorkspaceEntry(
            workspace_id="ws-a",
            display_name="repo-a",
            root_path=str(root),
            sources_origin="toml",
            added_at="2026-06-20T00:00:00Z",
        )
    )


def _raises_scanner(_config):
    raise ScannerUnavailableError("scanner unavailable: test stub")


def test_build_index_raises_when_scanner_missing_and_no_override(tmp_path):
    """Scanner missing, no override → ScannerUnavailableError; no index written."""
    a = tmp_path / "repo-a"
    _make_workspace(a)
    _register(a)
    cfg = load_config(a / "daecore.toml", repo_root=a)

    with mock.patch.dict(os.environ), \
            mock.patch.object(indexer, "_collect_chunks", side_effect=_raises_scanner):
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        with pytest.raises(ScannerUnavailableError):
            indexer.build_index(cfg)

    # No index installed (the build raised before any pointer commit). Check
    # through the generational pointer: the bare logical path is never written
    # even by a SUCCESSFUL build, so a bare-path exists() check would
    # false-pass against a wrongly committed generation.
    assert not index_exists(cfg.index_path), (
        "build_index must not install an index when the scanner is unavailable"
    )


def test_build_index_proceeds_with_override(tmp_path):
    """DAECORE_ALLOW_EMPTY_REBUILD=1 relaxes the gate → non-auto sources only."""
    a = tmp_path / "repo-a"
    _make_workspace(a)
    _register(a)
    cfg = load_config(a / "daecore.toml", repo_root=a)

    def _no_auto(config):
        # Simulates _collect_chunks_no_auto returning empty (auto sources only).
        return []

    with mock.patch.dict(os.environ), \
            mock.patch.object(indexer, "_collect_chunks", side_effect=_raises_scanner), \
            mock.patch.object(indexer, "_collect_chunks_no_auto", side_effect=_no_auto):
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        # Must NOT raise — override is active; 0-chunk swap allowed by override.
        result = indexer.build_index(cfg)
    assert result is not None


def test_build_index_into_raises_regardless_of_override(tmp_path):
    """build_index_into re-raises ScannerUnavailableError even with the override.

    The warmup orchestrator, not the core, decides whether to warm with an
    unscanned bundle (allow_scanner_fallback=False).
    """
    a = tmp_path / "repo-a"
    _make_workspace(a)
    _register(a)
    cfg = load_config(a / "daecore.toml", repo_root=a)
    dest = tmp_path / "next.db"

    with mock.patch.dict(os.environ), \
            mock.patch.object(indexer, "_collect_chunks", side_effect=_raises_scanner):
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        with pytest.raises(ScannerUnavailableError):
            indexer.build_index_into(cfg, str(dest))


def test_scanner_unavailable_error_is_typed_exception():
    """ScannerUnavailableError is a RuntimeError subclass."""
    err = ScannerUnavailableError("test")
    assert isinstance(err, RuntimeError)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
