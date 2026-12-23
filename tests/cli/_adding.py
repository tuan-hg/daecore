"""Make a small workspace and add it with the models replaced."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from daecore.cli.commands.add import cmd_add
from tests._helpers.model_stubs import model_free_release_stack


def make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def add_folder(root: Path, **kw) -> int:
    args = SimpleNamespace(path=str(root), yes=True, **kw)
    with model_free_release_stack():
        return cmd_add(args)
