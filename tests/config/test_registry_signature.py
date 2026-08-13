"""`registry_signature` derives from the configuration authority.

Global-mode staleness folds registry membership, model geometry, and one
canonical effective policy hash per registered workspace — all read from
`~/.daecore/daecore.toml`. Repository-local files are inert: editing a
repo `daecore.toml` or `.daecoreignore` must NOT perturb the fold, and
the fold must never resolve a workspace (no admission, no embedding).

No index is built here: only `load_config` is called and
`.registry_signature` compared, so the suite is ONNX-free.
"""
from __future__ import annotations

from pathlib import Path

from daecore.config import load_config
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._authority_fixtures import write_authority

_WS_DOC = "# Heading\n\nLesson body text for the workspace corpus.\n"


def _make_root(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "lessons.md").write_text(_WS_DOC, encoding="utf-8")


def _register(wsid: str, root: Path) -> None:
    register_workspace(
        WorkspaceEntry(
            workspace_id=wsid,
            display_name=wsid,
            root_path=str(root),
            added_at="2026-06-20T00:00:00Z",
        )
    )


def _sig(home: Path) -> str:
    """Resolve the installation config and return its registry_signature."""
    cfg = load_config(repo_root=home / "_caller_repo")
    assert cfg.is_global is True
    assert cfg.registry_signature is not None
    return cfg.registry_signature


def test_stanza_policy_edit_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    write_authority(
        home,
        workspace_ids=("ws-a",),
        stanza_bodies={
            "ws-a": (
                '[[workspace."ws-a".sources]]\n'
                'name = "docs"\npath = "docs"\nrecursive = true\nglob = "*.md"'
            ),
        },
    )
    after = _sig(home)
    assert before != after, "a stanza [[sources]] edit must invalidate the fold"


def test_global_induce_edit_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    write_authority(
        home,
        workspace_ids=("ws-a",),
        top_level="[induce]\nenabled = true\nconfidence_threshold = 0.9",
    )
    after = _sig(home)
    assert before != after, "[induce] rewrites chunk metadata — must invalidate"


def test_explicit_induce_defaults_are_an_identity_noop(_isolate_config_env):
    """Raw TOML spelling must not disagree with semantic change detection."""
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    write_authority(
        home,
        workspace_ids=("ws-a",),
        top_level=(
            "[induce]\n"
            "enabled = false\n"
            "confidence_threshold = 0.20\n"
            "min_corpus_size = 10\n"
            "reinduce_on_index = false\n"
            "[induce.classifier]\n"
            "enabled = false\n"
            "bundle_path = '.daecore/lora-p5a'\n"
            "score_threshold = 0.30"
        ),
    )

    assert _sig(home) == before


def test_global_ignore_edit_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    write_authority(
        home, workspace_ids=("ws-a",), global_ignore=("docs/tmp/",)
    )
    after = _sig(home)
    assert before != after, "the global [ignore] layer must invalidate the fold"


def test_membership_only_change_changes_signature(_isolate_config_env):
    home = _isolate_config_env
    ws_a = home / "ws_root_a"
    _make_root(ws_a)
    _register("ws-a", ws_a)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    ws_b = home / "ws_root_b"
    _make_root(ws_b)
    _register("ws-b", ws_b)
    write_authority(home, workspace_ids=("ws-a", "ws-b"))
    after = _sig(home)
    assert before != after, "adding a workspace must invalidate the fold"


def test_repo_local_files_are_inert(_isolate_config_env):
    """The replacement pin for the retired repo-toml fold: repository-local
    `daecore.toml` and `.daecoreignore` never participate in config identity."""
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    (ws / "daecore.toml").write_text(
        'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding="utf-8",
    )
    (ws / ".daecoreignore").write_text("docs/tmp/\n", encoding="utf-8")
    assert _sig(home) == before, "repo-local config files must be inert"


def test_disabled_toggle_does_not_change_signature(_isolate_config_env):
    """Availability is not a policy change; toggling `disabled` must not
    invalidate index or config identity (WorkspaceEntry docstring pin)."""
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    before = _sig(home)

    from daecore.workspace.registry import set_workspace_disabled

    set_workspace_disabled("ws-a", True)
    assert _sig(home) == before, "disable/enable must not perturb identity"


def test_signature_deterministic_across_calls(_isolate_config_env):
    home = _isolate_config_env
    ws = home / "ws_root"
    _make_root(ws)
    _register("ws-a", ws)
    write_authority(home, workspace_ids=("ws-a",))
    assert _sig(home) == _sig(home)
