"""Interactive and unattended setup must produce equivalent installation state.

`--yes` documents itself as approving "the same resolved setup plan that an
interactive yes would apply". Two runs against identical fresh environments
must therefore leave byte-identical files, once paths and timestamps that
legitimately differ between the two roots are normalised away.
"""
from __future__ import annotations

import base64
import re
from pathlib import Path

import pytest

from daecore.setup import cli
from daecore.setup import render as render_mod


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _normalise(path: str, content: bytes, root: Path) -> bytes:
    """Erase the three things that legitimately differ between two roots.

    The run root itself, the marker hashes derived from content that embeds
    it (the Cursor hook command is rendered against the host root), and the
    intent-registry timestamp. Everything else must match byte for byte.
    """
    # Compare the full Windows hook script after decoding its literal argv.
    # Only the root path is then normalized, as for ordinary rendered paths.
    content = re.sub(
        rb'-EncodedCommand ([A-Za-z0-9+/=]+)',
        lambda match: b'-EncodedCommand ' + base64.b64decode(match[1]).decode('utf-16le').encode(),
        content,
    )
    normalised = content.replace(str(root).replace('\\', '/').encode(), b'<root>')
    normalised = normalised.replace(str(root).encode(), b'<root>')
    # The stable-relay dependency is JSON quoted even inside the TOML comment.
    normalised = normalised.replace(str(root).replace('\\', '\\\\').encode(), b'<root>')
    normalised = re.sub(
        rb'content_hash:[0-9a-f]+', b'content_hash:<rendered>', normalised,
    )
    normalised = re.sub(
        rb'"_daecore_setup_content_hash": "[0-9a-f]+"',
        b'"_daecore_setup_content_hash": "<rendered>"',
        normalised,
    )
    if path.endswith('assurance-intent.json'):
        normalised = re.sub(
            rb'"updated_at": "[^"]+"', b'"updated_at": "<timestamp>"', normalised,
        )
    return normalised


def test_yes_and_interactive_yes_produce_equivalent_mutations(tmp_path, monkeypatch):
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(render_mod, '_console_script', lambda name: f'C:/bin/{name}.exe')

    def run(label: str, *, assume_yes: bool) -> tuple[int, dict[str, bytes]]:
        root = tmp_path / label
        home = root / '_home'
        home.mkdir(parents=True)
        monkeypatch.setenv('HOME', str(home))
        monkeypatch.setenv('USERPROFILE', str(home))
        monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
        monkeypatch.setenv('COPILOT_HOME', str(home / '.copilot'))
        monkeypatch.setenv('DAECORE_HOME', str(root / 'daecore-home'))
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        monkeypatch.chdir(root)
        monkeypatch.setattr(
            cli.sys, 'stdin', type('S', (), {'isatty': lambda self: True})(),
        )
        monkeypatch.setattr('builtins.input', lambda *_args, **_kwargs: 'y')
        argv = ['--host', 'codex', '--host', 'cursor']
        if assume_yes:
            argv.append('--yes')
        return cli.main(argv), {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob('*')
            if path.is_file()
        }

    interactive_rc, interactive_files = run('interactive', assume_yes=False)
    unattended_rc, unattended_files = run('unattended', assume_yes=True)

    assert interactive_rc == unattended_rc == 0
    assert interactive_files
    assert interactive_files.keys() == unattended_files.keys()
    for path, interactive_content in interactive_files.items():
        assert _normalise(
            path, interactive_content, tmp_path / 'interactive',
        ) == _normalise(
            path, unattended_files[path], tmp_path / 'unattended',
        ), path
