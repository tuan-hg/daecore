"""Text snapshots of every gallery screen, so a visual change is a reviewable diff.

Each screen renders through the real presentation code twice: as a colour
terminal shows it once finished (live rows replayed by ``terminal_screen``)
and as the captured output agents and logs receive. Elapsed times are masked.
After an intended change, regenerate with ``DAECORE_UPDATE_SNAPSHOTS=1`` and
review the snapshot diff like any other change.
"""
from __future__ import annotations

import importlib.util
import os
import re
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY, Utf8Pipe

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS = Path(__file__).with_name('snapshots')
_ELAPSED = re.compile(r'\b\d+m \d\ds\b|\b\d+(?:\.\d+)?s\b')


def _load_gallery():
    spec = importlib.util.spec_from_file_location('cli_gallery', ROOT / 'tools' / 'cli_gallery.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GALLERY = _load_gallery()


def _render(name: str, stream) -> str:
    # One destination keeps errors and screens in order, as in a terminal.
    with redirect_stdout(stream), redirect_stderr(stream):
        GALLERY.SCREENS[name]()
    return stream.getvalue()


@pytest.mark.parametrize('form', ['tty', 'captured'])
@pytest.mark.parametrize('name', sorted(GALLERY.SCREENS))
def test_gallery_screen_matches_its_snapshot(name, form, monkeypatch):
    monkeypatch.setenv('COLUMNS', '80')
    if form == 'tty':
        monkeypatch.setenv('FORCE_COLOR', '1')
        monkeypatch.delenv('NO_COLOR', raising=False)
        lines = terminal_screen(_render(name, ColorTTY()), blank_rows=True)
    else:
        monkeypatch.setenv('NO_COLOR', '1')
        monkeypatch.delenv('FORCE_COLOR', raising=False)
        lines = strip_ansi(_render(name, Utf8Pipe())).splitlines()
    text = _ELAPSED.sub('<t>', '\n'.join(line.rstrip() for line in lines)).strip('\n') + '\n'
    path = SNAPSHOTS / f'{name}.{form}.txt'
    if os.environ.get('DAECORE_UPDATE_SNAPSHOTS') == '1':
        SNAPSHOTS.mkdir(exist_ok=True)
        path.write_bytes(text.encode('utf-8'))
    assert path.exists(), f'missing snapshot {path.name}: run with DAECORE_UPDATE_SNAPSHOTS=1'
    assert text == path.read_text(encoding='utf-8'), f'{path.name} changed: review the diff, then regenerate'
