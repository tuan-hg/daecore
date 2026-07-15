"""Enforcement tests for ``_workspace_filter_memtable_entries`` (server/scoping.py).

Auto-detect and TOML-override coverage for the install-wide ``[scope]``
config lives in ``tests/workspace/test_scoped_recall.py``
(``TestMemoryScopeCoherence``), and the relaxed-to-strict doctor transition
signal lives in ``tests/doctor/test_zero_state_no_provisioning.py``. Strict-mode
memtable-filter enforcement already has coverage in
``tests/retrieval/test_recall_union.py``; this file adds the remaining modes
and the fail-closed-with-no-active-workspace case.
"""
from __future__ import annotations


def _make_entry(workspace_id: str | None, chunk_id: str = "chunk-1") -> dict:
    entry = {"chunk_id": chunk_id, "text": "hello world", "score": 0.8}
    if workspace_id is not None:
        entry["workspace_id"] = workspace_id
    return entry


def test_all_mode_surfaces_every_workspace():
    """``all`` mode returns entries from every workspace, attributed or not."""
    from daecore.server import _workspace_filter_memtable_entries

    entries = [
        _make_entry("ws-a", "c1"),
        _make_entry("ws-b", "c2"),
        _make_entry(None, "c3"),
    ]
    result = _workspace_filter_memtable_entries(
        entries, scope_mode="all", active_workspace_id="ws-a",
    )
    assert len(result) == 3


def test_relaxed_mode_surfaces_active_and_unattributed():
    """``relaxed`` mode keeps entries attributed to the active workspace OR
    unattributed (``workspace_id=None``), and hides other workspaces' entries."""
    from daecore.server import _workspace_filter_memtable_entries

    entries = [
        _make_entry("ws-a", "a-chunk"),
        _make_entry("ws-b", "b-chunk"),
        _make_entry(None, "unattributed-chunk"),
    ]
    result = _workspace_filter_memtable_entries(
        entries, scope_mode="relaxed", active_workspace_id="ws-a",
    )
    ids = [r["chunk_id"] for r in result]
    assert "a-chunk" in ids
    assert "unattributed-chunk" in ids
    assert "b-chunk" not in ids


def test_strict_mode_fails_closed_with_no_active_workspace():
    """``strict`` mode with no active workspace hides everything, including
    entries attributed to a workspace -- there is no workspace to match."""
    from daecore.server import _workspace_filter_memtable_entries

    entries = [
        _make_entry("ws-a", "a-chunk"),
        _make_entry(None, "unattributed-chunk"),
    ]
    result = _workspace_filter_memtable_entries(
        entries, scope_mode="strict", active_workspace_id=None,
    )
    assert result == []
