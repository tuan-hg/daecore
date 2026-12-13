"""Check every pending note, including files outside the folders Towncrier scans."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['tool']['towncrier']
NOTES = ROOT / CONFIG['directory']


def _notes() -> list[Path]:
    guide = NOTES / 'README.md'
    template = ROOT / CONFIG['template']
    return sorted(path for path in NOTES.rglob('*') if path.is_file() and path not in (guide, template))


def test_every_release_note_is_named_for_a_section_the_release_build_knows():
    areas = {NOTES / area['path'] for area in CONFIG['section']}
    types = '|'.join(re.escape(kind['directory']) for kind in CONFIG['type'])
    name = re.compile(rf'(?:\+[a-z0-9][a-z0-9-]*|\d+)\.(?:{types})\.md')
    assert [path.relative_to(NOTES) for path in _notes() if path.parent not in areas or not name.fullmatch(path.name)] == []


def test_every_release_note_is_short():
    """Allow a second sentence for the consequence or the action to take."""
    for path in _notes():
        note = path.read_text(encoding='utf-8').strip()
        assert 0 < len(' '.join(note.split())) <= 300, path
        assert len(note.splitlines()) == 1, f'Write the whole entry on one line in {path}'
        assert not re.match(r'(?:[-*+] |#)', note), path


def _build(root: Path, *, draft: bool = True) -> str:
    result = subprocess.run(
        [sys.executable, '-m', 'towncrier', 'build', '--draft' if draft else '--yes',
         '--version', '0.0.0', '--date', '2000-01-01'],
        cwd=root, env={**os.environ, 'PYTHONUTF8': '1'}, capture_output=True, text=True, encoding='utf-8', check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_the_release_build_assembles_the_waiting_notes():
    rendered = ' '.join(_build(ROOT).split())
    missing = [path.relative_to(NOTES) for path in _notes()
               if ' '.join(path.read_text(encoding='utf-8').split()) not in rendered]
    assert missing == []


def test_area_headings_depend_on_each_change_type_and_keep_issue_links(tmp_path):
    """A single area can have several notes. A second area under Fixed affects only Fixed."""
    shutil.copyfile(ROOT / 'pyproject.toml', tmp_path / 'pyproject.toml')
    notes = tmp_path / 'changelog.d'
    notes.mkdir()
    shutil.copyfile(NOTES / 'template.md', notes / 'template.md')
    assert _build(tmp_path) == '## 0.0.0 — 2000-01-01'
    for name, text in {
        'system/+options.breaking.md': 'An option was removed. Use the new name.',
        'memory/+local.security.md': 'Private files stay local.',
        'search/+rating.added.md': 'Search shows ratings.',
        'search/+order.changed.md': 'Results use a new order.',
        'search/15.changed.md': 'Matches include\n  titles.',
        'documents/+format.removed.md': 'An obsolete format was removed.',
        'integrations/+link.fixed.md': 'Apps can reconnect.',
        'memory/42.fixed.md': 'Sync resumes.',
        'memory/7.fixed.md': 'Sync resumes.',
        'installation/+setup.fixed.md': 'Setup can resume after a download stops. Run `daecore setup` again to finish the installation.',
    }.items():
        path = notes / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(text.encode())
    draft = _build(tmp_path)
    assert draft == """## 0.0.0 — 2000-01-01

### Breaking

- An option was removed. Use the new name.

### Security

- Private files stay local.

### Added

- Search shows ratings.

### Changed

- Matches include titles. ([#15](https://github.com/tuan-hg/daecore/issues/15))
- Results use a new order.

### Removed

- An obsolete format was removed.

### Fixed

#### Installation

- Setup can resume after a download stops. Run `daecore setup` again to finish the installation.

#### Memory

- Sync resumes. ([#7](https://github.com/tuan-hg/daecore/issues/7), [#42](https://github.com/tuan-hg/daecore/issues/42))

#### Integrations

- Apps can reconnect."""

    # Exercise the actual release command inside this test's own repository.
    header = '# Changelog\n\n<!-- towncrier release notes start -->\n\n'
    previous = '## Earlier release\n\n- Previous change.\n'
    history = tmp_path / 'CHANGELOG.md'
    history.write_bytes((header + previous).encode())
    subprocess.run(['git', 'init', '--quiet'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'add', 'changelog.d'], cwd=tmp_path, check=True)
    _build(tmp_path, draft=False)
    assert history.read_text(encoding='utf-8') == header + draft + '\n\n' + previous
    assert [path for path in notes.rglob('*') if path.is_file()] == [notes / 'template.md']
