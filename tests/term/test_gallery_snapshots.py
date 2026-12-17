"""Text snapshots of every gallery screen, so a visual change is a reviewable diff.

Each screen renders through the real presentation code twice: as a colour
terminal shows it once finished (live rows replayed by ``terminal_screen``)
and as the captured output agents and logs receive. Elapsed times are masked,
and the restore screen's integrity formats are named rather than numbered.
After an intended change, regenerate with ``DAECORE_UPDATE_SNAPSHOTS=1`` and
review the snapshot diff like any other change.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore import time_utils
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY, Utf8Pipe

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS = Path(__file__).with_name('snapshots')
# Screens that name the running release read ``daecore.__version__``. Snapshots
# keep this display version so a release bump does not rewrite the fixtures.
_SNAPSHOT_VERSION = '0.3.0'
_ELAPSED = re.compile(r'\b\d+m \d\ds\b|\b\d+(?:\.\d+)?s\b')
# A stored date or timestamp, which only --json shows.
_RAW_DATE = re.compile(r'\b\d{4}-\d{2}-\d{2}\b')


def _load_gallery():
    spec = importlib.util.spec_from_file_location('cli_gallery', ROOT / 'tools' / 'cli_gallery.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GALLERY = _load_gallery()
# Dated evidence stays stale and its year stable as the real clock advances.
_SCREEN_TIME = datetime(2026, 10, 24, 14, tzinfo=UTC)
_REAL_NOW = time_utils.utc_now
_PINNED: list[datetime] = []


def _gallery_now() -> datetime:
    # A screen can be the first to import a module, which then keeps this function for the rest of the
    # process; once the screen is done it reads the real clock, so later tests see the real date.
    return _PINNED[0] if _PINNED else _REAL_NOW()


@pytest.fixture(autouse=True)
def _gallery_clock(monkeypatch):
    from daecore import resources
    from daecore.resources import artifacts

    _PINNED.append(_SCREEN_TIME)
    for module in (time_utils, resources, artifacts):
        monkeypatch.setattr(module, 'utc_now', _gallery_now)
    yield
    _PINNED.clear()


def _named_formats(text: str) -> str:
    """Name the integrity formats the restore screen compares instead of numbering them.

    Each store change raises the current format, and the gallery's incompatible backup moves with it, so
    the numbers would rewrite the snapshots. Only the exact pair the screen should print is replaced, so a
    wrong number still fails.
    """
    from daecore.schema_versions import ENCRYPTED_META_SCHEMA_VERSION
    from tests._helpers.recovery_gallery import OLDER_META_FORMAT

    return text.replace(f'format {OLDER_META_FORMAT}, this version reads {ENCRYPTED_META_SCHEMA_VERSION}',
                        'format <older>, this version reads <current>')


def _render(name: str, stream) -> str:
    # One destination keeps errors and screens in order, as in a terminal.
    with redirect_stdout(stream), redirect_stderr(stream):
        GALLERY.SCREENS[name]()
    # Normalize only this fixture's drive/separators; retain every path component.
    return re.sub(r'(?:C:|/_)[\\/](?:state[\\/]daecore|work[\\/]repo)(?:[\\/][\w.-]+)*',
                  lambda match: match[0].replace('\\', '/')[2:], stream.getvalue())


@pytest.mark.parametrize('form', ['tty', 'captured'])
@pytest.mark.parametrize('name', sorted(GALLERY.SCREENS))
def test_gallery_screen_matches_its_snapshot(name, form, monkeypatch):
    import daecore

    monkeypatch.setattr(daecore, '__version__', _SNAPSHOT_VERSION)
    monkeypatch.setenv('COLUMNS', '80')
    if form == 'tty':
        monkeypatch.setenv('FORCE_COLOR', '1')
        monkeypatch.delenv('NO_COLOR', raising=False)
        lines = terminal_screen(_render(name, ColorTTY()), blank_rows=True)
    else:
        monkeypatch.setenv('NO_COLOR', '1')
        monkeypatch.delenv('FORCE_COLOR', raising=False)
        lines = strip_ansi(_render(name, Utf8Pipe())).splitlines()
    text = _named_formats(_ELAPSED.sub('<t>', '\n'.join(line.rstrip() for line in lines)).strip('\n') + '\n')
    path = SNAPSHOTS / f'{name}.{form}.txt'
    if os.environ.get('DAECORE_UPDATE_SNAPSHOTS') == '1':
        SNAPSHOTS.mkdir(exist_ok=True)
        path.write_bytes(text.encode('utf-8'))
    assert path.exists(), f'missing snapshot {path.name}: run with DAECORE_UPDATE_SNAPSHOTS=1'
    expected = path.read_text(encoding='utf-8')
    if sys.platform != 'win32':
        # The snapshots hold the Windows wording, and the status screen names Task Manager only there.
        expected = expected.replace('Private memory, as Task Manager shows it', 'Private memory')
    assert text == expected, f'{path.name} changed: review the diff, then regenerate'


def test_a_clock_a_screen_leaves_behind_reads_the_real_time_once_the_screen_is_done():
    """A module a screen imports first keeps the clock function it imported. Pinned for good, it would date
    everything later tests in this process do weeks in the past, and a transfer refuses such memory."""
    kept = time_utils.utc_now
    assert kept() == _SCREEN_TIME
    _PINNED.clear()
    assert abs((kept() - datetime.now(UTC)).total_seconds()) < 60


def test_screens_show_dates_as_people_read_them_and_close_each_problem_with_one_fix():
    """No screen prints a stored date or timestamp, and no problem ends with two fix lines."""
    for path in sorted(SNAPSHOTS.glob('*.txt')):
        lines = path.read_text(encoding='utf-8').splitlines()
        for line in lines:
            if path.name.split('.')[0] in {'export', 'export-saved', 'export-duplicates', 'export-forget'}:
                # The dated filename must be shown verbatim so the operator can find it.
                line = re.sub(r'daecore-memories-\d{4}-\d{2}-\d{2}(?:-\d+)?\.daecore\b', '<export file>', line)
            assert not _RAW_DATE.search(line), (path.name, line)
        fixes = [line.lstrip().startswith('fix:') for line in lines]
        assert not any(first and second for first, second in zip(fixes, fixes[1:], strict=False)), path.name


def test_recovery_gallery_keeps_distinct_runtimes_and_unusable_backups_in_view():
    from tests._helpers.recovery_gallery import recovery_gallery

    recovery = recovery_gallery()
    items = recovery.resources['artifacts']['items']
    runtimes = [item for item in items if item['owner'] == 'runtimes']
    assert len(runtimes) == 2 and len({item['identity'] for item in runtimes}) == 2
    assert {item['version'] for item in runtimes} == {'0.3.0'}
    assert sum('Active process use is unknown; automatic cleanup is blocked.' in item['blockers']
               for item in runtimes) == 1
    checkpoints = {Path(item['path']).name: item for item in items if item['owner'] == 'checkpoints'}
    assert {name: item['compatibility'] for name, item in checkpoints.items()} == {
        'cp-recent-periodic': 'supported', 'cp-incompatible': 'incompatible', 'cp-unsupported': 'unsupported',
    }
    assert checkpoints['cp-unsupported']['cleanup'] == 'protected'
    assert checkpoints['cp-incompatible']['blockers']
    models = [item for item in items if item['owner'] == 'models']
    assert len(models) == 3
    assert any('No pinned download source' in reason for item in models for reason in item['blockers'])
    assert any(item['role'] == 'cache' and 'Repair may need network' in item['next_action'] for item in models)
    indexes = [item for item in items if item['owner'] == 'indexes']
    assert len(indexes) == 2
    assert any('Complete a verified index rebuild' in item['next_action'] for item in indexes)
    assert any('protection for a detected clock anomaly' in item['retention_reason'] and item['eligible_after'] for item in indexes)
    relocation, = [item for item in items if item['owner'] == 'relocation']
    assert Path(relocation['path']).name == 'daecore-previous'
    assert relocation['cleanup'] == 'deferred' and relocation['blockers']
    assert 'Relocation copies' in recovery.resources['disk']['categories']
    assert all(item['verification']['state'] != 'verified' for item in items)
    # The picker may offer the authenticated manifest, never these cached declarations.
    entries = {str(entry.path) for entry in recovery.census.entries}
    assert {Path(item.path).name for item in recovery.census.artifacts
            if item.path in entries and item.compatibility == 'supported'} == {'cp-recent-periodic'}


def test_gallery_keeps_control_storage_inside_its_disposable_fixture(tmp_path, monkeypatch):
    from tests._helpers.recovery_gallery import recovery_gallery

    outside = tmp_path / 'untouched-user-control'
    monkeypatch.setenv('LOCALAPPDATA', str(outside))
    monkeypatch.setenv('XDG_STATE_HOME', str(outside))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(outside))
    recovery_gallery()
    assert not outside.exists()
