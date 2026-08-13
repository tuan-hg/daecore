"""Cold-start registry identity for workspace ignore policy."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from daecore.config.authority import AuthorityConfigError
from daecore.config.loader import _compute_registry_signature
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._authority_fixtures import write_authority


def test_registry_identity_binds_authority_ignore_policy(
    _isolate_config_env, tmp_path,
):
    """Ignore policy identity comes from the configuration authority: a
    stanza appearing (or its ignore layer changing) flips the cold-start
    fold; a repo-local `.daecoreignore` is inert; an unparseable authority
    file propagates — silently serving through an unknown exclusion policy
    is not a fail-soft state."""
    home = _isolate_config_env
    root = tmp_path / "workspace"
    root.mkdir()
    registry = Registry((
        WorkspaceEntry(
            workspace_id="ws-a",
            display_name="workspace",
            root_path=str(root),
        ),
    ))
    # No stanza yet: the fold still computes (NOSTANZA sentinel)...
    before = _compute_registry_signature(registry, "embedder", "reranker")
    # ...and flips when the workspace's stanza appears.
    write_authority(home, workspace_ids=("ws-a",))
    with_stanza = _compute_registry_signature(registry, "embedder", "reranker")
    assert with_stanza != before

    # A repo-local .daecoreignore no longer participates in identity.
    (root / ".daecoreignore").write_text("private/**\n", encoding="utf-8")
    assert _compute_registry_signature(registry, "embedder", "reranker") == with_stanza

    # The workspace's authority ignore layer does.
    write_authority(
        home,
        workspace_ids=("ws-a",),
        stanza_bodies={
            "ws-a": '[workspace."ws-a".ignore]\npatterns = ["private/**"]',
        },
    )
    assert _compute_registry_signature(registry, "embedder", "reranker") != with_stanza

    # An unparseable authority file must propagate, never fold silently.
    (home / "daecore.toml").write_bytes(b"\xff")
    with pytest.raises(AuthorityConfigError):
        _compute_registry_signature(registry, "embedder", "reranker")


def test_established_probe_pointer_spelling_matches_generations_suffix():
    # loader._installation_is_established spells the generation-pointer name
    # inline so the cold config path never imports the storage package (and
    # its native extensions). This pin breaks if the suffix ever moves.
    from daecore.storage.index_generations import POINTER_SUFFIX

    assert POINTER_SUFFIX == '.pointer.json'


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
