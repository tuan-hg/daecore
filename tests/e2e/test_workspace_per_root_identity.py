"""End-to-end: every registered root is its own workspace, at the real verbs.

These drive `cmd_absorb` itself — not the resolver underneath it — because the
claim is about what a person gets when they register two checkouts of one
repository: two workspaces, two corpora, and a refusal rather than a guess when
their names collide.

Sources are `embedding_eligible = false` so the build never invokes the
comprehension classifier; the workspace model is what is under test, not
inference.
"""
from __future__ import annotations

import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

from daecore import storage
from daecore.storage.index_generations import resolve_index_path
from daecore.workspace.identity import normalize_root, qualified_name
from daecore.workspace.registry import load_registry
from daecore.workspace.scope import resolve_request_scope


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """These drive the guarded index and store writers through `absorb` itself."""
    yield


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "daecore-home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    return home


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=False,
    )
    return out.stdout.strip()


def _make_repo(root: Path, *, remote: str, body: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "note.md").write_text(body, encoding="utf-8")
    (root / "daecore.toml").write_text(
        "schema_version = 1\n\n"
        "[[sources]]\n"
        'name = "docs"\n'
        'path = "docs"\n'
        'glob = "*.md"\n'
        "recursive = true\n"
        "embedding_eligible = false\n",
        encoding="utf-8",
    )
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "probe@example.invalid")
    _git(root, "config", "user.name", "probe")
    _git(root, "config", "commit.gpgsign", "false")
    _git(root, "remote", "add", "origin", remote)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed", "--no-gpg-sign")
    return root


def _absorb(root: Path, **kwargs):
    from daecore.cli.absorb_commands import cmd_absorb

    return cmd_absorb(Namespace(
        path=str(root), yes=True, reattach=kwargs.pop("reattach", None), **kwargs,
    ))


def _chunk_workspaces(index_path) -> dict[str, int]:
    # `storage.open_db` resolves the served generation and its key; a raw
    # sqlite3 connection cannot read the encrypted store.
    if not resolve_index_path(index_path).exists():
        return {}
    conn = storage.open_db(index_path)
    try:
        return {
            str(r[0]): int(r[1]) for r in conn.execute(
                "SELECT workspace_id, COUNT(*) FROM chunks GROUP BY workspace_id"
            )
        }
    finally:
        conn.close()


ALPHA = (
    "# Alpha\n\nThe alpha workspace documentation, with enough durable body "
    "content for the section parser to index it as a real chunk.\n"
)


def _two_clones(tmp_path):
    a = _make_repo(
        tmp_path / "clone-a", remote="git@github.com:acme/widget.git", body=ALPHA,
    )
    b = tmp_path / "clone-b"
    subprocess.run(
        ["git", "clone", "-q", str(a), str(b)],
        capture_output=True, text=True, check=False,
    )
    _git(b, "remote", "set-url", "origin", "https://github.com/acme/widget.git")
    return a, b


def test_two_clones_of_one_repository_are_two_workspaces(tmp_path):
    a, b = _two_clones(tmp_path)
    # Same upstream and the same root commit, per Git itself.
    root_commit = ("rev-list", "--max-parents=0", "HEAD")
    assert _git(a, *root_commit) == _git(b, *root_commit) != ""

    assert _absorb(a) == 0
    assert _absorb(b) == 0

    registry = load_registry()
    assert len(registry.workspaces) == 2
    ids = {w.workspace_id for w in registry.workspaces}
    assert len(ids) == 2, "two checkouts must not collapse into one identity"
    roots = {normalize_root(w.root_path) for w in registry.workspaces}
    assert roots == {normalize_root(a), normalize_root(b)}


def test_a_linked_worktree_is_its_own_workspace(tmp_path):
    a = _make_repo(
        tmp_path / "main", remote="git@github.com:acme/widget.git", body=ALPHA,
    )
    worktree = tmp_path / "wt"
    _git(a, "worktree", "add", "-q", "-b", "side", str(worktree))

    assert _absorb(a) == 0
    assert _absorb(worktree) == 0
    assert len({w.workspace_id for w in load_registry().workspaces}) == 2


def test_each_workspace_owns_its_own_corpus_rows(tmp_path):
    a, b = _two_clones(tmp_path)
    assert _absorb(a) == 0
    assert _absorb(b) == 0

    from daecore.config import load_config

    by_workspace = _chunk_workspaces(load_config().index_path)
    registered = {w.workspace_id for w in load_registry().workspaces}
    assert set(by_workspace) == registered
    assert all(count > 0 for count in by_workspace.values())


def test_repeating_absorb_on_the_exact_root_is_a_no_op(tmp_path):
    a, _b = _two_clones(tmp_path)
    assert _absorb(a) == 0
    first = load_registry().workspaces[0]

    assert _absorb(a) == 0
    after = load_registry()
    assert len(after.workspaces) == 1
    assert after.workspaces[0].workspace_id == first.workspace_id


def test_absorbing_a_path_inside_a_registered_root_is_refused(tmp_path, capsys):
    a, _b = _two_clones(tmp_path)
    assert _absorb(a) == 0
    capsys.readouterr()

    assert _absorb(a / "docs") != 0
    err = capsys.readouterr().err
    assert "inside a registered workspace" in err
    assert len(load_registry().workspaces) == 1


def test_a_request_from_each_root_resolves_to_that_workspace(tmp_path):
    a, b = _two_clones(tmp_path)
    assert _absorb(a) == 0
    assert _absorb(b) == 0
    registry = load_registry()

    scope_a = resolve_request_scope(registry, a / "docs")
    scope_b = resolve_request_scope(registry, b)
    assert scope_a.resolved and scope_b.resolved
    assert scope_a.workspace_id != scope_b.workspace_id
    assert normalize_root(scope_a.root_path) == normalize_root(a)

    outside = tmp_path / "elsewhere"
    outside.mkdir()
    unresolved = resolve_request_scope(registry, outside)
    assert unresolved.state == "unresolved"
    assert unresolved.reason == "outside_registered_roots"


def test_colliding_names_refuse_reattachment_with_copyable_names(tmp_path, capsys):
    # Two checkouts in different parents but with the SAME folder name.
    a = _make_repo(
        tmp_path / "one" / "widget", remote="git@github.com:acme/widget.git",
        body=ALPHA,
    )
    b = _make_repo(
        tmp_path / "two" / "widget", remote="git@github.com:acme/widget.git",
        body=ALPHA,
    )
    assert _absorb(a) == 0
    assert _absorb(b) == 0
    destination = tmp_path / "moved"
    destination.mkdir()
    capsys.readouterr()

    assert _absorb(destination, reattach="widget") != 0
    err = capsys.readouterr().err
    assert "matches 2 workspaces" in err
    for entry in load_registry().workspaces:
        assert qualified_name(entry.display_name, entry.workspace_id) in err


def test_reattachment_moves_the_root_and_keeps_the_identity(tmp_path, capsys):
    a, _b = _two_clones(tmp_path)
    assert _absorb(a) == 0
    before = load_registry().workspaces[0]

    destination = tmp_path / "moved"
    a.rename(destination)
    capsys.readouterr()

    assert _absorb(destination, reattach=before.display_name) == 0
    after = load_registry()
    assert len(after.workspaces) == 1
    moved = after.workspaces[0]
    assert moved.workspace_id == before.workspace_id
    assert normalize_root(moved.root_path) == normalize_root(destination)

    # Repeating the exact reattachment is an honest no-op success — the same
    # contract as repeating absorb against a registered root, and what a retry
    # after crash recovery lands on.
    assert _absorb(destination, reattach=moved.display_name) == 0
    again = load_registry()
    assert len(again.workspaces) == 1
    assert again.workspaces[0].workspace_id == before.workspace_id


def test_absorbing_a_parent_over_a_registered_workspace_is_refused(
    tmp_path, capsys,
):
    a, _b = _two_clones(tmp_path)
    parent = tmp_path / "container"
    parent.mkdir()
    nested = parent / "inner"
    a.rename(nested)
    assert _absorb(nested) == 0
    capsys.readouterr()

    assert _absorb(parent) != 0
    err = capsys.readouterr().err
    assert "contains registered workspaces" in err
    assert len(load_registry().workspaces) == 1


def test_the_active_workspace_command_is_unparseable(tmp_path):
    from daecore.cli.parser import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["use", "anything"])
