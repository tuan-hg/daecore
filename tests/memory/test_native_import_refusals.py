"""Agent memory sync skips a file whose own content it refuses until the file changes, and never retries it on a timer.

Reading such a file again gives the same answer, so the daily scan waits for its regular time, the rest of the source
records its finished sync, and ``daecore sync`` names the file instead of suggesting itself. A failure of the moment,
such as a file that cannot be opened, is still retried.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import file_read
from daecore.documents import import_markdown
from daecore.input_budget import DocumentLimitExceeded, TimeLimitExceeded
from daecore.memory.consent import consent_state
from daecore.memory.native_import import refresh_consented_native_memory_sources
from daecore.server import native_sync
from daecore.server.change_queue import QueueOutcome
from daecore.server.native_sync import NativeSync
from daecore.sync import catchup, discovery
from tests._helpers.native_import import _config, _wire_home
from tests.cli.test_sync_reattach import _connect, _memory_folder

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'offline_passage_geometry')

DAY = 86400.0
OUTSIDE_LINK = 'a link that leads outside the memory folder, which Daecore does not follow'
NOT_UTF8 = ('feedback_style.md', 'not saved as UTF-8 text (byte 0x97 on line 2); save it as UTF-8')
STYLE = 'Keep notes short.\nUse a dash \u2014 here.'


class _Stop:
    """The service's stop signal: it records every wait and stops the loop at the wait numbered ``stop_at``."""

    def __init__(self, stop_at: int) -> None:
        self.waits: list[float] = []
        self._stop_at = stop_at

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        return len(self.waits) >= self._stop_at

    def is_set(self) -> bool:
        return False


def _service(cfg, stop=None) -> NativeSync:
    serving = SimpleNamespace(
        config=lambda: SimpleNamespace(**vars(cfg), live_reindex=SimpleNamespace(quiet_window_ms=0)),
        memory_store=lambda: None,
        run_background=lambda _name, run, **_kwargs: run(),
    )
    return NativeSync(serving, stop or _Stop(stop_at=1))


def _daily_loop(monkeypatch, cfg, *, stop_at: int) -> tuple[NativeSync, list[float]]:
    """Run the service's daily loop until its wait numbered ``stop_at``. The first scan is due at once and every
    later one a day on."""
    due = iter([0.0])
    monkeypatch.setattr(discovery, 'seconds_until_native_discovery', lambda: next(due, DAY))
    stop = _Stop(stop_at)
    sync = _service(cfg, stop)
    sync.start(cfg)
    return sync, stop.waits


def _bad_note(folder: Path) -> Path:
    note = folder / 'feedback_style.md'
    # An em dash saved in Windows-1252 is byte 0x97, which is not UTF-8.
    note.write_bytes(STYLE.encode('cp1252'))
    return note


def _named(items) -> list[tuple[str, str]]:
    """Each refusal as its file's name and the reason, whatever folder the platform's temporary path names."""
    return [(Path(path).name, reason) for path, reason in (item.removeprefix('skipped ').split(': ', 1)
                                                           for item in items)]


def _lifecycles() -> set[str]:
    return {entry['lifecycle'] for entry in consent_state().values()}


def _link_folder(link: Path, target: Path) -> None:
    if sys.platform == 'win32':
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.parametrize('when', ['before connecting', 'after connecting'])
def test_a_note_that_is_not_utf8_waits_for_its_next_change(tmp_path, monkeypatch, when):
    home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(home)
    (folder / 'feedback_rules.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    note = _bad_note(folder) if when == 'before connecting' else None
    _connect(home)
    note = note or _bad_note(folder)

    sync, waits = _daily_loop(monkeypatch, cfg, stop_at=2)

    # One full scan, then the next daily scan: never the retry five minutes later.
    assert waits == [0.0, DAY]
    assert sync.sync_failures() == ([], 0)
    assert _named(sync.skipped_items()) == [NOT_UTF8]
    assert _lifecycles() == {'current'}
    [lane] = [lane for lane in catchup._catch_up_native() if lane.family == 'native' and lane.applicable]
    assert (lane.ok, lane.repair) == (True, None)
    assert _named(lane.warnings) == [NOT_UTF8]
    # A change event that leaves the bytes as they are is settled too, never queued to retry.
    assert sync.apply_event(note, refresh_consented_native_memory_sources()) is QueueOutcome.APPLIED
    assert _named(sync.skipped_items()) == [NOT_UTF8]

    note.write_text(STYLE, encoding='utf-8')
    assert sync.apply_event(note, refresh_consented_native_memory_sources()) is QueueOutcome.APPLIED
    assert sync.skipped_items() == []


def test_a_folder_link_out_of_the_memory_folder_is_skipped(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(home)
    (folder / 'feedback_rules.md').write_text('A stable rule.', encoding='utf-8')
    elsewhere = tmp_path / 'dotfiles'
    elsewhere.mkdir()
    (elsewhere / 'feedback_shared.md').write_text('A rule kept in a dotfiles folder.', encoding='utf-8')
    _link_folder(folder / 'shared', elsewhere)
    cfg = _config(tmp_path)
    _connect(home)

    sync, waits = _daily_loop(monkeypatch, cfg, stop_at=2)

    assert waits == [0.0, DAY]
    assert all(source.scan_complete for source in refresh_consented_native_memory_sources())
    assert sync.sync_failures() == ([], 0)
    assert _named(sync.skipped_items()) == [('shared', OUTSIDE_LINK)]
    assert _lifecycles() == {'current'}
    [lane] = [lane for lane in catchup._catch_up_native() if lane.family == 'native' and lane.applicable]
    assert (lane.ok, lane.repair) == (True, None)
    assert _named(lane.warnings) == [('shared', OUTSIDE_LINK)]


def test_a_linked_note_out_of_the_memory_folder_is_skipped(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(home)
    (folder / 'feedback_rules.md').write_text('A stable rule.', encoding='utf-8')
    elsewhere = tmp_path / 'elsewhere.md'
    elsewhere.write_text('A rule kept elsewhere.', encoding='utf-8')
    try:
        os.symlink(elsewhere, folder / 'feedback_linked.md')
    except OSError as exc:
        pytest.skip(f'file links need a privilege here: {exc}')
    cfg = _config(tmp_path)
    _connect(home)
    sync = _service(cfg)

    assert sync.sync_sources(cfg, refresh_consented_native_memory_sources()) is True
    assert sync.sync_failures() == ([], 0)
    assert _named(sync.skipped_items()) == [('feedback_linked.md', OUTSIDE_LINK)]
    assert _lifecycles() == {'current'}


@pytest.mark.parametrize(('limit', 'skipped'), [(DocumentLimitExceeded, True), (TimeLimitExceeded, False)],
                         ids=['a limit of the file', 'a time limit'])
def test_a_reading_limit_is_judged_by_its_cause(tmp_path, monkeypatch, limit, skipped):
    home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(home)
    (folder / 'feedback_rules.md').write_text('A stable rule.', encoding='utf-8')
    cfg = _config(tmp_path)
    _connect(home)

    def refuse(_raw, path):
        raise limit(path, 'parser limit reached')

    monkeypatch.setattr(import_markdown, 'read_import_markdown', refuse)
    sync = _service(cfg)

    # A limit of the file holds until it changes; a time limit proves nothing about the file, so it is retried.
    assert sync.sync_sources(cfg, refresh_consented_native_memory_sources()) is skipped
    assert _named(sync.skipped_items()) == ([('feedback_rules.md', 'parser limit reached')] if skipped else [])
    assert sync.sync_failures()[1] == (0 if skipped else 1)


def test_a_note_that_cannot_be_opened_is_still_retried(tmp_path, monkeypatch):
    home = _wire_home(monkeypatch, tmp_path)
    folder = _memory_folder(home)
    (folder / 'feedback_rules.md').write_text('A stable rule.', encoding='utf-8')
    locked = folder / 'feedback_locked.md'
    locked.write_text('A rule another program holds open.', encoding='utf-8')
    cfg = _config(tmp_path)
    _connect(home)
    opened = file_read.open_checked_regular

    def refuse_locked(path, *args, **kwargs):
        if Path(path).name == locked.name:
            raise PermissionError(13, 'the file is locked', str(path))
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(file_read, 'open_checked_regular', refuse_locked)

    sync, waits = _daily_loop(monkeypatch, cfg, stop_at=2)

    assert waits == [0.0, native_sync.NATIVE_DISCOVERY_RETRY_SECONDS]
    failures, count = sync.sync_failures()
    assert count == 1 and 'feedback_locked.md' in failures[0]
    assert sync.skipped_items() == []
