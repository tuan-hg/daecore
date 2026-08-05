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
    before = _compute_registry_signature(registry, "embedder")

    (root / ".daecoreignore").write_text("private/**\n", encoding="utf-8")
    assert _compute_registry_signature(registry, "embedder") != before

    (root / ".daecoreignore").write_bytes(b"\xff")
    with pytest.raises(admission.InvalidIgnoreFileError):
        _compute_registry_signature(registry, "embedder")
