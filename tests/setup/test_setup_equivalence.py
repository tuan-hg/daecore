"""Interactive and unattended setup must produce equivalent installation state."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from daecore.setup import cli
from daecore.setup import render as render_mod


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope("daecore.cli.setup", initiator=Initiator.CLI):
        yield


def _normalise(path: str, content: bytes, root: Path) -> bytes:
    normalised = content.replace(str(root).replace("\\", "/").encode(), b"<root>")
    if path.endswith(".codex/config.toml"):
        normalised = re.sub(
            rb"content_hash:[0-9a-f]+",
            b"content_hash:<rendered>",
            normalised,
        )
    if path.endswith(".daecore/assurance-intent.json"):
        normalised = re.sub(
            rb'"updated_at": "[^"]+"',
            b'"updated_at": "<timestamp>"',
            normalised,
        )
    return normalised


def test_yes_and_interactive_yes_produce_equivalent_mutations(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME", "1")
    monkeypatch.setattr(render_mod, "_base_python_executable", lambda: None)
    monkeypatch.setattr(render_mod, "_resolve_relay_path", lambda: None)
    monkeypatch.setattr(render_mod, "_console_script", lambda name: f"C:/bin/{name}.exe")

    def run(label: str, *, assume_yes: bool) -> tuple[int, dict[str, bytes]]:
        root = tmp_path / label
        root.mkdir()
        home = root / "_home"
        home.mkdir()
        codex_home = home / ".codex"
        codex_home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        monkeypatch.setenv("CODEX_HOME", str(codex_home))
        monkeypatch.chdir(root)
        monkeypatch.setattr(
            cli.sys,
            "stdin",
            type("S", (), {"isatty": lambda self: True})(),
        )
        monkeypatch.setattr("builtins.input", lambda *_args, **_kwargs: "y")
        argv = ["--host", "codex", "--project-root", str(root)]
        if assume_yes:
            argv.append("--yes")
        return cli.main(argv), {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*")
            if path.is_file()
        }

    interactive_rc, interactive_files = run("interactive", assume_yes=False)
    unattended_rc, unattended_files = run("unattended", assume_yes=True)

    assert interactive_rc == unattended_rc == 0
    assert interactive_files.keys() == unattended_files.keys()
    for path, interactive_content in interactive_files.items():
        assert _normalise(path, interactive_content, tmp_path / "interactive") == _normalise(
            path,
            unattended_files[path],
            tmp_path / "unattended",
        ), path
