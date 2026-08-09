"""Cold-start registry identity for workspace ignore policy."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

import daecore.admission.ignore_policy as admission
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


def test_toml_less_registry_fold_keeps_heavy_runtime_modules_unloaded(tmp_path):
    script = """
import json
import sys
from pathlib import Path
from daecore.config.loader import _compute_registry_signature
from daecore.workspace.registry import Registry, WorkspaceEntry

root = Path(sys.argv[1])
root.mkdir()
registry = Registry((WorkspaceEntry('ws', 'workspace', str(root)),))
_compute_registry_signature(registry, 'embedder', 'reranker')
blocked = {
    'daecore.admission.cascade',
    'daecore.admission.prototypes',
    'daecore.retrieval.indexer',
    'numpy',
    'sqlite_vec',
}
print(json.dumps(sorted(blocked.intersection(sys.modules))))
"""

    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "workspace")],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == []
