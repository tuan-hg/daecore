"""Global index-build ScannerUnavailableError handling.

Covers the fail-closed scanner gate on both global-build implementations. When
a workspace's auto-parser sources cannot be scanned:

1. build_index re-raises ScannerUnavailableError when the scanner is missing
   and auto-parser sources are present (no silent partial/empty index).
2. DAECORE_ALLOW_EMPTY_REBUILD=1 relaxes the gate, building from non-auto
   sources only (explicit opt-out for broken environments).
The resumable path resolves the posture once through
`retrieval.build.source.auto_sources_enabled` before allocating a candidate.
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


def test_build_index_raises_when_scanner_missing_and_no_override(tmp_path):
    """Scanner missing, no override → ScannerUnavailableError; no index written."""
    a = tmp_path / "repo-a"
    _make_workspace(a)
    _register(a)
    cfg = load_config(a / "daecore.toml", repo_root=a)

    from daecore.retrieval.build import source

    with mock.patch.dict(os.environ), mock.patch.object(
        source,
        "auto_sources_enabled",
        side_effect=ScannerUnavailableError("scanner unavailable: test stub"),
    ):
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

    from daecore.retrieval.build import source

    def _scanner_gate(_config, *, allow_scanner_fallback):
        if allow_scanner_fallback:
            return False
        raise ScannerUnavailableError("scanner unavailable: test stub")

    with mock.patch.dict(os.environ), mock.patch.object(
        source,
        "auto_sources_enabled",
        side_effect=_scanner_gate,
    ) as gate:
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        # Must NOT raise — override is active; 0-chunk swap allowed by override.
        result = indexer.build_index(cfg)
    assert result is not None
    assert result["chunk_count"] == 0
    assert gate.call_count == 1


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
