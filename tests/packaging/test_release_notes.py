"""Release notes waiting in changelog.d/ follow its README before a release gathers them.

The release build stops at a note whose section Towncrier does not know, and a
long note is explaining what the documentation should; both are refused here,
when the note is written, instead of on release day. The release build itself
is also run as a draft, so notes it cannot assemble fail here too.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTES = ROOT / 'changelog.d'


def _notes() -> list[Path]:
    return sorted(path for path in NOTES.iterdir() if path.is_file() and path.name != 'README.md')


def test_every_release_note_is_named_for_a_section_the_release_build_knows():
    config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['tool']['towncrier']
    sections = '|'.join(sorted(kind['directory'] for kind in config['type']))
    name = re.compile(rf'(?:\+[a-z0-9][a-z0-9-]*|\d+)\.(?:{sections})\.md')
    assert [path.name for path in _notes() if not name.fullmatch(path.name)] == []


def test_every_release_note_is_short():
    """About 120 characters reads at a glance; a breaking change adds one sentence saying what to do."""
    too_long = []
    for path in _notes():
        size = len(' '.join(path.read_text(encoding='utf-8').split()))
        if size > (300 if path.name.endswith('.breaking.md') else 150):
            too_long.append((path.name, size))
    assert too_long == []


def test_the_release_build_assembles_the_waiting_notes():
    """Towncrier renders the notes as a release will, and writes nothing.

    It holds with no note waiting, which is the state a release leaves behind.
    """
    draft = subprocess.run(
        [sys.executable, '-m', 'towncrier', 'build', '--draft', '--version', '0.0.0', '--date', '2000-01-01'],
        cwd=ROOT, env={**os.environ, 'PYTHONUTF8': '1'}, capture_output=True, text=True, encoding='utf-8', check=False,
    )
    assert draft.returncode == 0, draft.stderr
    rendered = ' '.join(draft.stdout.split())
    missing = [path.name for path in _notes() if ' '.join(path.read_text(encoding='utf-8').split()) not in rendered]
    assert missing == []
