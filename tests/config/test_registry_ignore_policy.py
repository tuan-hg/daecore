"""Cold-start registry identity for workspace ignore policy."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from daecore.config import AuthorityConfigError, registry_signature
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
    before = registry_signature(registry, "embedder", "reranker")
    # ...and flips when the workspace's stanza appears.
    write_authority(home, workspace_ids=("ws-a",))
    with_stanza = registry_signature(registry, "embedder", "reranker")
    assert with_stanza != before

    # A repo-local .daecoreignore no longer participates in identity.
    (root / ".daecoreignore").write_text("private/**\n", encoding="utf-8")
    assert registry_signature(registry, "embedder", "reranker") == with_stanza

    # The workspace's authority ignore layer does.
    write_authority(
        home,
        workspace_ids=("ws-a",),
        stanza_bodies={
            "ws-a": '[workspace."ws-a".ignore]\npatterns = ["private/**"]',
        },
    )
    assert registry_signature(registry, "embedder", "reranker") != with_stanza

    # An unparseable authority file must propagate, never fold silently.
    (home / "daecore.toml").write_bytes(b"\xff")
    with pytest.raises(AuthorityConfigError):
        registry_signature(registry, "embedder", "reranker")


def test_established_probe_pointer_spelling_matches_generations_suffix():
    # loader._installation_is_established spells the generation-pointer name
    # inline so the cold config path never imports the storage package (and
    # its native extensions). This pin breaks if the suffix ever moves.
    from daecore.storage.index.pointer import POINTER_SUFFIX

    assert POINTER_SUFFIX == '.pointer.json'


def test_registry_identity_does_not_bind_query_only_rerankers():
    registry = Registry(())

    first = registry_signature(registry, "embedder", "reranker-a")
    second = registry_signature(registry, "embedder", "reranker-b")

    assert first == second


def test_toml_less_registry_fold_keeps_heavy_runtime_modules_unloaded(tmp_path):
    script = """
import importlib.util
import json
import sys
from pathlib import Path
from daecore.config import registry_signature
from daecore.workspace.registry import Registry, WorkspaceEntry

root = Path(sys.argv[1])
root.mkdir()
registry = Registry((WorkspaceEntry('ws', 'workspace', str(root)),))
registry_signature(registry, 'embedder', 'reranker')
blocked = {
    'daecore.retrieval.build.discovery',
    'daecore.retrieval.build.global_build',
    'daecore.retrieval.build.ledger_candidate',
    'daecore.retrieval.build.ledger_publication',
    'daecore.retrieval.build.publication',
    'daecore.retrieval.build.residency',
    'daecore.retrieval.build.source',
    'daecore.retrieval.build.workspace_build',
    'daecore.retrieval.embedders',
    'daecore.retrieval.file_ingest',
    'daecore.retrieval.file_turns',
    'daecore.retrieval.freshness',
    'daecore.retrieval.rebuild',
    'daecore.retrieval.sweep',
    'numpy',
}
loaded = sorted(blocked.intersection(sys.modules))
# Looking up a dotted module can import its parent. Check existence after measuring the fold.
missing = sorted(name for name in blocked if importlib.util.find_spec(name) is None)
print(json.dumps({'loaded': loaded, 'missing': missing}))
"""

    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "workspace")],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {'loaded': [], 'missing': []}
