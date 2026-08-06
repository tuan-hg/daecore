"""Cold-start registry identity for workspace ignore policy."""

from __future__ import annotations

import pytest

from daecore import admission
from daecore.config.loader import _compute_registry_signature
from daecore.workspace.registry import Registry, WorkspaceEntry


def test_toml_less_registry_identity_binds_readable_ignore_policy(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    registry = Registry((
        WorkspaceEntry(
            workspace_id="ws",
            display_name="workspace",
            root_path=str(root),
        ),
    ))
    before = _compute_registry_signature(registry, "embedder", "reranker")

    (root / ".daecoreignore").write_text("private/**\n", encoding="utf-8")
    assert _compute_registry_signature(registry, "embedder", "reranker") != before

    (root / ".daecoreignore").write_bytes(b"\xff")
    with pytest.raises(admission.InvalidIgnoreFileError):
        _compute_registry_signature(registry, "embedder", "reranker")


def test_registry_identity_does_not_bind_query_only_rerankers():
    registry = Registry(())

    first = _compute_registry_signature(registry, "embedder", "reranker-a")
    second = _compute_registry_signature(registry, "embedder", "reranker-b")

    assert first == second
