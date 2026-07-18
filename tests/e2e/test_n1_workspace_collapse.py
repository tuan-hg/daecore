"""Adversarial end-to-end verification of the single-core collapse.

Proves (against the live cmd_ functions, not mocks) the three operator-named
contracts of the N=1 workspace model:

  1. `daecore refresh` on an EMPTY registry rejects (rc != 0) and hints at
     `daecore absorb`.
  2. `daecore absorb` on an empty / no-docs target rejects (rc != 0), hints,
     and does NOT register a workspace.
  3. A single `daecore absorb <repo>` then `daecore refresh` produces a
     populated index whose chunks carry the absorbed `workspace_id` (the N=1
     path through the SOLE global build core).

Isolation: `DAECORE_HOME` is pointed at a per-test temp dir so the operator's
real `~/.daecore/{config.toml,index.db}` is never read or written. Sources are
`embedding_eligible = false` so the build never invokes the comprehension
classifier (whose ONNX kernel crashes natively on this Windows box — orthogonal
to the N=1 workspace model itself).
"""
from __future__ import annotations

import sqlite3
from argparse import Namespace
from pathlib import Path

import pytest

from daecore import storage
from daecore.storage.index_generations import resolve_index_path
from daecore.workspace.registry import load_registry, registry_path


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """Airtight DAECORE_HOME isolation (belt-and-suspenders over conftest)."""
    home = tmp_path / "daecore-home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    # Stop git identity-derivation from reaching out to the real daecore repo
    # when a fixture repo has no .git of its own (keeps ids path-derived &
    # deterministic per test). Not strictly required but avoids surprises.
    return home


def _make_repo(root: Path, *, docs: int = 2, with_toml: bool = True,
               empty_source_dir: bool = False) -> Path:
    """Build a minimal indexable repo fixture under `root`.

    docs: number of markdown files to write into docs/.
    with_toml: emit a daecore.toml declaring a single non-eligible source.
    empty_source_dir: create the source dir but write ZERO docs into it (the
        toml-declares-a-source-but-it's-empty adversarial case).
    """
    root.mkdir(parents=True, exist_ok=True)
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    if not empty_source_dir:
        for i in range(docs):
            (docs_dir / f"note{i}.md").write_text(
                f"# Note {i}\n\nDurable lesson number {i} about the system.\n",
                encoding="utf-8",
            )
    if with_toml:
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
    return root


def _absorb_args(root: Path) -> Namespace:
    return Namespace(path=str(root), yes=True)


def _refresh_args(root: Path) -> Namespace:
    # `cmd_refresh` resolves the workspace root via `_refresh_workspace_root`,
    # which honors `--config` (the daecore.toml's parent), else $DAECORE_CONFIG,
    # else cwd -- it does NOT read a `path`/`root` arg. Point it at the repo's
    # toml so the intake gate validates THIS fixture workspace, not the real cwd.
    return Namespace(
        config=str(root / "daecore.toml"),
        rebuild_global=False,
        reembed_only=False,
    )


# --------------------------------------------------------------------------
# Edge case 1: refresh on an empty registry rejects + hints absorb.
# --------------------------------------------------------------------------
def test_refresh_empty_registry_rejects_and_hints(tmp_path, capsys):
    from daecore.cli.retrieval_commands import cmd_refresh

    repo = _make_repo(tmp_path / "repo")
    assert load_registry().workspaces == ()  # empty registry precondition

    rc = cmd_refresh(_refresh_args(repo))

    assert rc != 0, "refresh on an empty registry MUST reject (rc != 0)"
    err = capsys.readouterr().err.lower()
    assert "absorb" in err, f"reject hint must mention absorb; got: {err!r}"
    # No index should have been built into the global home.
    assert load_registry().workspaces == (), "refresh must not have registered anything"


# --------------------------------------------------------------------------
# Edge case 2a: absorb a no-docs repo (toml-less, empty) rejects + no register.
# --------------------------------------------------------------------------
def test_absorb_no_docs_no_toml_rejects_without_register(tmp_path, capsys):
    from daecore.cli.absorb_commands import cmd_absorb

    repo = (tmp_path / "empty-repo")
    repo.mkdir()
    # No docs, no daecore.toml -> autodetect finds zero candidates.

    rc = cmd_absorb(_absorb_args(repo))

    assert rc != 0, "absorb on a no-docs target MUST reject"
    err = capsys.readouterr().err.lower()
    assert "nothing to index" in err or "no indexable" in err, (
        f"reject must hint why; got: {err!r}"
    )
    assert load_registry().workspaces == (), (
        "absorb must NOT register an empty workspace"
    )
    assert not registry_path().exists(), "no registry file should be written"


# --------------------------------------------------------------------------
# Edge case 2b (the asymmetry probe): toml DECLARES a source but its dir is
# empty. n_sources==1 -> does absorb still reject, or register an empty ws?
# --------------------------------------------------------------------------
def test_absorb_toml_source_but_empty_dir(tmp_path):
    """A daecore.toml declaring a [[source]] over an existing-but-empty dir must
    REJECT (n_sources>0 but the sources resolve to zero files). Regression for
    the gate that keyed on declared-source count instead of resolved files,
    which would register a dead workspace and build a 0-chunk index.
    """
    from daecore.cli.absorb_commands import cmd_absorb
    from daecore.paths import home

    repo = _make_repo(
        tmp_path / "toml-empty", with_toml=True, empty_source_dir=True,
    )
    # The toml declares [[sources]] name="docs" path="docs" but docs/ is empty.

    rc = cmd_absorb(_absorb_args(repo))

    registered = load_registry()
    gidx = home() / "index.db"
    n = _chunk_count(gidx)

    # The operator invariant: a no-docs target must REJECT and must NOT leave a
    # workspace registered.
    assert rc != 0, "absorb on an empty toml source dir must reject (rc != 0)"
    assert registered.workspaces == (), (
        "absorb must NOT register a workspace whose sources yield 0 docs"
    )
    assert n == 0


def _chunk_count(index_path: Path) -> int:
    # Builds install generationally (index.db.gen-NNNN + pointer flip); the
    # logical base path must be resolved before existence checks / raw reads,
    # or a populated generational index reads as absent/empty.
    resolved = resolve_index_path(index_path)
    if not resolved.exists():
        return 0
    conn = storage.open_db(index_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        conn.close()


def _distinct_workspace_ids(index_path: Path) -> list:
    conn = storage.open_db(index_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT workspace_id FROM chunks "
            "WHERE memory_class = 'corpus'"
        ).fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


# --------------------------------------------------------------------------
# N=1 happy path: absorb then refresh -> populated, workspace-TAGGED index.
# --------------------------------------------------------------------------
def test_n1_absorb_then_refresh_tags_chunks(tmp_path):
    from daecore.cli.absorb_commands import cmd_absorb
    from daecore.cli.retrieval_commands import cmd_refresh
    from daecore.paths import home
    from daecore.workspace.identity import identify_workspace

    repo = _make_repo(tmp_path / "solo-repo", docs=3)

    rc_absorb = cmd_absorb(_absorb_args(repo))
    assert rc_absorb == 0, "absorb of a populated repo should succeed"

    reg = load_registry()
    assert reg is not None and len(reg.workspaces) == 1, (
        "exactly one workspace (the N=1 case) should be registered"
    )
    expected_wsid = identify_workspace(repo).workspace_id
    assert reg.workspaces[0].workspace_id == expected_wsid

    gidx = home() / "index.db"
    # Generational layout: the build lands in index.db.gen-NNNN + pointer,
    # never the bare logical filename — check through the pointer.
    from daecore.storage.index_generations import index_exists
    assert index_exists(gidx), "absorb must build the shared global index"

    # Now refresh (the second operator step) -- must succeed in global mode.
    rc_refresh = cmd_refresh(_refresh_args(repo))
    assert rc_refresh == 0, "refresh of the registered N=1 workspace must succeed"

    # The actual claim: chunks are TAGGED with the workspace_id, not NULL.
    assert _chunk_count(gidx) > 0, "index must be populated"
    wsids = _distinct_workspace_ids(gidx)
    assert wsids == [expected_wsid], (
        f"every corpus chunk must carry the absorbed workspace_id; "
        f"got distinct workspace_ids={wsids!r}, expected [{expected_wsid!r}]"
    )


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Absorb-then-refresh drives guarded index and store writers directly."""
    yield
