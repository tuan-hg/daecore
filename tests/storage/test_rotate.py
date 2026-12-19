"""Item 7 — FIFO log rotation helper."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests._helpers.broken_stream import BrokenStream

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.observability.rotate import (  # noqa: E402
    append_with_rotation,
    rotated_log_paths,
)


@pytest.mark.parametrize('entry', ['live', 'lock', 'roll'])
def test_telemetry_refuses_preplaced_hardlinks(tmp_path, entry):
    log = tmp_path / 'events.jsonl'
    protected = tmp_path / 'private'
    protected.write_bytes(b'protected original')
    chosen = {'live': log, 'lock': tmp_path / '.events.jsonl.lock', 'roll': log.with_suffix('.jsonl.1')}[entry]
    chosen.hardlink_to(protected)
    if entry == 'roll':
        log.write_text('full\n', encoding='utf-8')
    with pytest.raises(OSError):
        append_with_rotation(log, 'new\n', max_bytes=1, max_rolls=1)
    assert protected.read_bytes() == b'protected original'


def test_telemetry_refuses_a_redirected_parent(tmp_path):
    from tests.core.test_rooted_file_read import _alias

    directory = tmp_path / 'private'
    directory.mkdir()
    protected = directory / 'events.jsonl'
    protected.write_bytes(b'protected original')
    _alias(tmp_path / 'logs', directory)
    with pytest.raises(OSError):
        append_with_rotation(tmp_path / 'logs' / protected.name, 'new\n')
    assert protected.read_bytes() == b'protected original'


class RotateOnSizeTests:
    def test_rotate_on_size_creates_roll_file(self, tmp_path):
        log = tmp_path / 'events.jsonl'
        # Fill file so next write crosses threshold.
        log.write_text('x' * 10, encoding='utf-8')
        append_with_rotation(log, 'newline\n', max_bytes=10, max_rolls=3)
        roll = log.with_suffix(log.suffix + '.1')
        assert roll.exists(), '.1 roll must exist after rotation'
        assert log.read_text(encoding='utf-8') == 'newline\n'

    def test_no_rotation_when_below_threshold(self, tmp_path):
        log = tmp_path / 'events.jsonl'
        log.write_text('tiny\n', encoding='utf-8')
        append_with_rotation(log, 'more\n', max_bytes=1024, max_rolls=3)
        assert not log.with_suffix(log.suffix + '.1').exists()
        assert log.read_text(encoding='utf-8') == 'tiny\nmore\n'


class FifoOrderTests:
    def test_fifo_roll_order_newest_is_one(self, tmp_path):
        log = tmp_path / 'events.jsonl'
        # Three successive rotations with DISTINCT pre-rotation content
        # per generation, so .1/.2/.3 carry generation tags.
        for i in range(3):
            log.write_text(f'gen-{i}\ngen-{i}\n', encoding='utf-8')
            append_with_rotation(log, f'new-{i}\n', max_bytes=5, max_rolls=3)

        roll1 = log.with_suffix(log.suffix + '.1')
        roll2 = log.with_suffix(log.suffix + '.2')
        roll3 = log.with_suffix(log.suffix + '.3')
        assert roll1.exists() and roll2.exists() and roll3.exists()
        content1 = roll1.read_text(encoding='utf-8')
        content2 = roll2.read_text(encoding='utf-8')
        content3 = roll3.read_text(encoding='utf-8')
        # FIFO: .1 = newest rotated (gen-2 was live just before final rotation),
        # .2 = previous (gen-1), .3 = oldest (gen-0).
        assert 'gen-2' in content1, f'.1 must hold newest gen: {content1!r}'
        assert 'gen-1' in content2, f'.2 must hold previous gen: {content2!r}'
        assert 'gen-0' in content3, f'.3 must hold oldest gen: {content3!r}'

    def test_oldest_roll_dropped_at_max_rolls(self, tmp_path):
        log = tmp_path / 'events.jsonl'
        max_rolls = 2
        # Fill and rotate enough times to push past max_rolls.
        for i in range(max_rolls + 2):
            log.write_text(f'data-{i}\n' * 3, encoding='utf-8')
            append_with_rotation(log, f'line-{i}\n', max_bytes=5, max_rolls=max_rolls)

        oldest = log.with_suffix(log.suffix + f'.{max_rolls + 1}')
        assert not oldest.exists(), f'.{max_rolls + 1} must not exist (oldest dropped by FIFO)'


class AppendAfterRotateTests:
    def test_new_line_survives_rotation(self, tmp_path):
        log = tmp_path / 'events.jsonl'
        log.write_text('A' * 20, encoding='utf-8')
        sentinel = '{"id":42}\n'
        append_with_rotation(log, sentinel, max_bytes=10, max_rolls=3)
        assert log.read_text(encoding='utf-8') == sentinel

    def test_append_to_fresh_file_no_rotation(self, tmp_path):
        log = tmp_path / 'fresh.jsonl'
        append_with_rotation(log, 'first\n', max_bytes=1024, max_rolls=3)
        assert log.read_text(encoding='utf-8') == 'first\n'
        assert not log.with_suffix(log.suffix + '.1').exists()


@pytest.mark.parametrize('stream_state', ['open', 'closed', 'broken-pipe'])
def test_failed_archival_keeps_the_old_roll_and_still_appends(
    tmp_path, monkeypatch, capsys, stream_state,
):
    log = tmp_path / 'events.jsonl'
    log.write_text('active\n', encoding='utf-8')
    oldest = log.with_suffix('.jsonl.1')
    oldest.write_text('history\n', encoding='utf-8')
    attempted = []

    def unavailable(path):
        attempted.append(path)
        raise OSError('archive unavailable')

    with monkeypatch.context() as patch:
        if stream_state != 'open':
            error = ValueError('closed') if stream_state == 'closed' else BrokenPipeError('gone')
            patch.setattr(sys, 'stderr', BrokenStream(error))
        append_with_rotation(log, 'new\n', max_bytes=5, max_rolls=1, on_evict=unavailable)
    assert attempted == [oldest]
    assert oldest.read_text(encoding='utf-8') == 'history\n'
    assert log.read_text(encoding='utf-8') == 'active\nnew\n'
    captured = capsys.readouterr()
    assert captured.out == ''
    if stream_state == 'open':
        assert 'kept events.jsonl unrotated (archival failed: archive unavailable)' in captured.err


def test_rotated_log_paths_are_oldest_to_active(tmp_path):
    log = tmp_path / 'events.jsonl'
    log.write_text('active\n', encoding='utf-8')
    log.with_suffix('.jsonl.1').write_text('newer\n', encoding='utf-8')
    log.with_suffix('.jsonl.3').write_text('oldest\n', encoding='utf-8')

    assert rotated_log_paths(log) == (
        log.with_suffix('.jsonl.3'),
        log.with_suffix('.jsonl.1'),
        log,
    )


def test_a_reader_keeps_the_pinned_prefixes_while_a_writer_fills_and_rotates_the_ring(tmp_path):
    from daecore.observability.rotate import log_snapshot, read_rotated_lines

    log = tmp_path / 'events.jsonl'
    for number in range(4):
        append_with_rotation(log, f'{number} é\n', max_bytes=5)
    original = read_rotated_lines(log)
    assert [text for _, _, text in original] == ['0 é', '1 é', '2 é', '3 é']

    # No lock wait is necessary even when all four generations are still open.
    with log_snapshot(log) as snapshot, ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(append_with_rotation, log, 'new\n', lock_timeout_seconds=0).result()
        pool.submit(append_with_rotation, log, 'next\n', max_bytes=5, lock_timeout_seconds=0).result()
        assert list(snapshot.lines()) == original
        assert [text for _, _, text in read_rotated_lines(log)] == ['1 é', '2 é', '3 é', 'new', 'next']


@pytest.mark.parametrize('continual', [False, True])
def test_a_rotation_during_snapshot_capture_restarts_the_view_or_reports_it_unavailable(
    tmp_path, monkeypatch, continual,
):
    from daecore.observability import rotate
    from daecore.observability.semconv import verify_event_logs

    log = tmp_path / 'daemon_events.jsonl'
    append_with_rotation(log, 'first\n')
    opened = rotate.control_descriptor
    changes = []

    @contextmanager
    def racing(path, **options):
        with opened(path, **options) as fd:
            if path == log and not options.get('append') and (continual or not changes):
                changes.append(path)
                assert len(changes) <= 3
                append_with_rotation(log, 'next\n', max_bytes=6)
            yield fd

    monkeypatch.setattr(rotate, 'control_descriptor', racing)
    if continual:
        report = verify_event_logs(tmp_path)
        assert report.records_checked == 0
        assert [issue.code for issue in report.issues] == ['read_error']
        assert len(changes) > 1
    else:
        assert rotate.read_rotated_lines(log) == [(log.with_suffix('.jsonl.1'), 1, 'first'), (log, 1, 'next')]


def test_a_new_alias_between_the_checked_open_and_the_snapshot_is_refused(tmp_path, monkeypatch):
    from daecore.observability import rotate

    log = tmp_path / 'events.jsonl'
    log.write_bytes(b'owned\n')
    opened = rotate.control_descriptor

    @contextmanager
    def aliased(path, **options):
        with opened(path, **options) as fd:
            (tmp_path / 'other').hardlink_to(path)
            yield fd

    monkeypatch.setattr(rotate, 'control_descriptor', aliased)
    with pytest.raises(OSError, match='regular file'):
        rotate.read_rotated_lines(log)


def test_rotated_reads_keep_strict_decoding_logical_tail_and_empty_home(tmp_path):
    from daecore.observability.rotate import read_rotated_lines

    log = tmp_path / 'absent' / 'events.jsonl'
    assert read_rotated_lines(log) == [] and not log.parent.exists()
    log.parent.mkdir()
    roll = log.with_suffix('.jsonl.2')
    roll.write_bytes(b'first\r\nsecond\rthird\n')
    log.write_bytes(b'tail\xff')
    with pytest.raises(UnicodeDecodeError):
        read_rotated_lines(log)
    assert read_rotated_lines(log, errors='replace', tail=2) == [(roll, 3, 'third'), (log, 1, 'tail\ufffd')]


def test_a_truncated_pinned_log_cannot_pass_as_a_shorter_snapshot(tmp_path):
    from daecore.observability.rotate import log_snapshot

    log = tmp_path / 'events.jsonl'
    log.write_bytes(b'one\ntwo\n')
    with log_snapshot(log) as snapshot:
        log.write_bytes(b'one\n')
        with pytest.raises(OSError, match='truncated'):
            list(snapshot.lines())


def test_a_new_lock_file_that_another_writer_already_holds_is_waited_for(tmp_path, monkeypatch):
    """Two writers can create the lock file together, so one finds it empty and already held."""
    from daecore import path_lock

    log = tmp_path / 'events.jsonl'
    other = os.open(path_lock.lock_path_for(log), os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
    waits = []

    def hold(fd, *, held):
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK if held else msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB if held else fcntl.LOCK_UN)

    def release(_seconds):
        waits.append(log.exists())
        hold(other, held=False)

    try:
        hold(other, held=True)
        monkeypatch.setattr(path_lock.time, 'sleep', release)
        append_with_rotation(log, 'line\n')
    finally:
        os.close(other)
    assert waits == [False] and log.read_bytes() == b'line\n'


def test_cross_process_rotation_preserves_whole_json_lines(tmp_path):
    """Rotation plus append is one cross-process critical section."""
    log = tmp_path / 'events.jsonl'
    worker = (
        "import json,sys;"
        "from pathlib import Path;"
        "from daecore.observability.rotate import append_with_rotation;"
        "p=Path(sys.argv[1]);start=int(sys.argv[2]);"
        "[(append_with_rotation("
        "p,json.dumps({'n':start+i},separators=(',',':'))+'\\n',"
        "max_bytes=256,max_rolls=80)) for i in range(40)]"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, '-c', worker, str(log), str(worker_id * 1000)],
            cwd=ROOT,
        )
        for worker_id in range(4)
    ]
    assert [proc.wait(timeout=30) for proc in processes] == [0, 0, 0, 0]

    rows = []
    for path in rotated_log_paths(log, max_rolls=80):
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        )
    assert len(rows) == 160
    assert len({row['n'] for row in rows}) == 160
