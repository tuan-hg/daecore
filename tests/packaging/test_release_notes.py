"""Check every pending note, including stray files, and the finished entries in CHANGELOG.md."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tomllib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['tool']['towncrier']
NOTES = ROOT / CONFIG['directory']
# The verb tells a reader what kind of change a note describes; changelog.d/README.md explains the choice.
VERBS = {
    'new': ('Added',),
    'breaking': ('Changed', 'Removed'),
    'improved': ('Changed', 'Improved', 'Reduced', 'Removed'),
    'security': ('Fixed',),
    'fixed': ('Fixed',),
}
HEADINGS = {kind['directory']: kind['name'] for kind in CONFIG['type']}


def _notes() -> list[Path]:
    guide = NOTES / 'README.md'
    template = ROOT / CONFIG['template']
    return sorted(path for path in NOTES.rglob('*') if path.is_file() and path not in (guide, template))


def _problem(kind: str, note: str) -> str | None:
    """Allow a second sentence for the consequence or the action to take."""
    if note.split(' ', 1)[0] not in VERBS[kind]:
        return f'start a {kind} note with {" or ".join(VERBS[kind])}'
    return None if len(note) <= 300 else 'keep the note within 300 characters'


def test_every_release_note_is_named_for_a_type_the_release_build_knows():
    assert list(VERBS) == list(HEADINGS)
    name = re.compile(rf'(?:\+[a-z0-9][a-z0-9-]*|\d+)\.(?:{"|".join(VERBS)})\.md')
    assert [path.relative_to(NOTES) for path in _notes() if path.parent != NOTES or not name.fullmatch(path.name)] == []


def test_every_release_note_is_short_and_says_what_kind_of_change_it_is():
    for path in _notes():
        note = path.read_text(encoding='utf-8').strip()
        assert len(note.splitlines()) == 1, f'Write the whole entry on one line in {path}'
        assert _problem(path.name.split('.')[-2], note) is None, path


def _changelog_problems(text: str) -> list[str]:
    """Check what a person can change by hand after the build: the date, the order and the wording."""
    problems = []
    for entry in re.split(r'(?m)^## ', text)[1:]:
        title, _, body = entry.partition('\n')
        bullets = re.findall(r'(?m)^(?:### (.+)|- (?:\((breaking|security)\) )?(.+?)(?: \(\[#\d+\]\(.+\)\))?)$', body)
        if not any(note for _, _, note in bullets):
            continue  # The first public release is an announcement.
        version, _, date = title.partition(' · ')
        try:
            written = datetime.strptime(date, '%B %d, %Y')
            dated = date == f'{written:%B} {written.day}, {written.year}'
        except ValueError:
            dated = False
        if not dated:
            problems.append(f'{title}: write the date like December 16, 2026')
        headings = [heading for heading, _, _ in bullets if heading]
        if headings != [name for name in dict.fromkeys(HEADINGS.values()) if name in headings]:
            problems.append(f'{version}: unexpected headings {headings}')
        current, plain = '', False
        for heading, mark, note in bullets:
            if heading:
                current, plain = heading, False
                continue
            kind = mark or current.lower()
            if HEADINGS.get(kind) != current:
                problems.append(f'{version}: {kind or "a note"} does not belong under {current or "no heading"}')
            elif problem := _problem(kind, note):
                problems.append(f'{version}: {problem}: {note}')
            if mark and plain:
                problems.append(f'{version}: put marked notes first: {note}')
            plain = plain or not mark
    return problems


def test_the_changelog_keeps_the_release_note_style():
    assert _changelog_problems((ROOT / CONFIG['filename']).read_text(encoding='utf-8')) == []


def test_the_changelog_check_catches_mistakes_made_by_hand():
    good = '## 0.0.2 · May 1, 2026\n\n### Improved\n\n- (breaking) Removed A. Use B.\n- Reduced C.\n\n### Fixed\n\n- Fixed D. ([#7](https://x/7))\n'
    assert _changelog_problems(good) == []
    for before, after in (
        ('May 1, 2026', '2026-05-01'),
        ('May 1, 2026', 'May 01, 2026'),
        ('### Fixed', '### Bugs'),
        ('### Improved', '### New'),
        ('- Fixed D.', '- D works again.'),
        ('(breaking) Removed A', '(security) Removed A'),
        ('- (breaking) Removed A. Use B.\n- Reduced C.', '- Reduced C.\n- (breaking) Removed A. Use B.'),
        ('Reduced C.', f'Reduced {"C" * 300}.'),
    ):
        assert _changelog_problems(good.replace(before, after)), after


def _build(root: Path, *, draft: bool = True) -> str:
    result = subprocess.run(
        [sys.executable, '-m', 'towncrier', 'build', '--draft' if draft else '--yes',
         '--version', '0.0.0', '--date', 'January 1, 2000'],
        cwd=root, env={**os.environ, 'PYTHONUTF8': '1'}, capture_output=True, text=True, encoding='utf-8', check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_the_release_build_assembles_the_waiting_notes():
    rendered = ' '.join(_build(ROOT).split())
    missing = [path.relative_to(NOTES) for path in _notes()
               if ' '.join(path.read_text(encoding='utf-8').split()) not in rendered]
    assert missing == []


def test_the_release_build_groups_notes_marks_them_and_keeps_issue_links(tmp_path):
    shutil.copyfile(ROOT / 'pyproject.toml', tmp_path / 'pyproject.toml')
    notes = tmp_path / 'changelog.d'
    notes.mkdir()
    shutil.copyfile(NOTES / 'template.md', notes / 'template.md')
    assert _build(tmp_path) == '## 0.0.0 · January 1, 2000'
    for name, text in {
        '+rating.new.md': 'Added ratings to search.',
        '+order.improved.md': 'Changed the order of results.',
        '15.improved.md': 'Improved matches to include\n  titles.',
        '+options.breaking.md': 'Removed an option. Use the new name.',
        '+link.fixed.md': 'Fixed apps not reconnecting.',
        '42.fixed.md': 'Fixed sync stopping.',
        '7.fixed.md': 'Fixed sync stopping.',
        '+local.security.md': 'Fixed private files being shared.',
    }.items():
        (notes / name).write_bytes(text.encode())
    draft = _build(tmp_path)
    assert draft == """## 0.0.0 · January 1, 2000

### New

- Added ratings to search.

### Improved

- (breaking) Removed an option. Use the new name.
- Improved matches to include titles. ([#15](https://github.com/tuan-hg/daecore/issues/15))
- Changed the order of results.

### Fixed

- (security) Fixed private files being shared.
- Fixed sync stopping. ([#7](https://github.com/tuan-hg/daecore/issues/7), [#42](https://github.com/tuan-hg/daecore/issues/42))
- Fixed apps not reconnecting."""
    assert _changelog_problems(draft) == []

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
