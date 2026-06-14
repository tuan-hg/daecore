"""`daecore absorb` CLI — loading-state wiring + result lines.

Covers the foreground presentation the `absorb` verb gained on top of the
multi-workspace build: a `term.task` spinner over the (captured, blocking)
source-resolution step, the `term.Progress` embedding bar surfaced by the
global rebuild, and the registered/rebuilt result lines. Output is asserted
under the captured/plain `term` tier (capsys is not a TTY), so a real glyph
downgrade is exercised and no assertion is coupled to an ANSI escape.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.cli import cmd_absorb
from daecore.retrieval import indexer
from daecore.workspace.registry import load_registry, read_active_workspace

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\nparser = "markdown_section"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _absorb(root: Path, **kw) -> int:
    args = SimpleNamespace(path=str(root), yes=True, **kw)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        return cmd_absorb(args)


def test_absorb_registers_and_builds(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _absorb(root)
    assert rc == 0

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    # The shared index exists and carries the absorbed workspace's chunks.
    assert (tmp_path / "home" / "index.db").exists()


def test_absorb_emits_loading_states(tmp_path, capsys):
    root = tmp_path / "repo-a"
    _make_workspace(
        root, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    rc = _absorb(root)
    assert rc == 0
    err = capsys.readouterr().err

    # Source resolution is wrapped in a term.task spinner; off a TTY it prints
    # the label once. The counted embedding loop surfaces a term.Progress bar.
    # Both must reach the operator, plus the two result lines.
    assert "resolving sources" in err
    assert "embedding" in err
    assert "registered workspace" in err
    assert "global index rebuilt" in err
    # capsys is not a TTY -> the plain/ASCII term tier; never raw ANSI.
    assert "\x1b[" not in err


def test_absorb_invalid_toml_fails_loud(tmp_path, capsys):
    root = tmp_path / "repo-bad"
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text("this = is = not valid toml\n", encoding="utf-8")

    rc = _absorb(root)
    assert rc == 1
    err = capsys.readouterr().err
    # The resolving-sources task renders its failure result line, and the
    # diagnostic still reaches stderr. The build must not have run.
    assert "resolving sources" in err
    assert "ERROR" in err
    assert load_registry() is None


def test_absorb_not_a_directory(tmp_path, capsys):
    missing = tmp_path / "nope"
    rc = cmd_absorb(SimpleNamespace(path=str(missing), yes=True))
    assert rc == 1
    assert "not a directory" in capsys.readouterr().err
    assert read_active_workspace() is None
