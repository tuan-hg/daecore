"""Profile logs stay bounded and recover without retaining filesystem handles."""
import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.observability import profile_io


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / 'profile.log'
    monkeypatch.setenv('DAECORE_PROFILE_LOG_PATH', str(path))
    monkeypatch.delenv('DAECORE_DISABLE_PROFILE_FILE', raising=False)
    yield path


def test_profile_write_preserves_markers_and_utc_timestamps(log):
    profile_io.profile_write('daecore recall profile: boundary_marker')
    content = log.read_text(encoding='utf-8')
    assert re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z daecore recall profile: boundary_marker\n', content)


def test_profile_log_rotates_even_after_the_first_write(log):
    profile_io.profile_write('first')
    # Grow the already-open log, as a long-lived serving process does.
    with log.open('a', encoding='utf-8') as handle:
        handle.write('x' * (10 * 1024 * 1024 + 1))
    profile_io.profile_write('after rotation')
    assert log.stat().st_size < 1024
    assert log.with_name(log.name + '.1').exists()


def test_failed_path_does_not_poison_a_repaired_destination(log, tmp_path, monkeypatch):
    parent = tmp_path / 'blocked'
    parent.write_text('not a directory', encoding='utf-8')
    monkeypatch.setenv('DAECORE_PROFILE_LOG_PATH', str(parent / 'profile.log'))
    profile_io.profile_write('cannot write here')
    monkeypatch.setenv('DAECORE_PROFILE_LOG_PATH', str(log))
    profile_io.profile_write('recovered destination')
    assert 'recovered destination' in log.read_text(encoding='utf-8')


def test_completed_append_does_not_leave_an_open_handle(log):
    profile_io.profile_write('complete')
    # Windows refuses this replacement when the old implementation retains its
    # ordinary file handle, stranding a retired home until process exit.
    moved = log.with_name('moved.log')
    log.rename(moved)
    assert 'complete' in moved.read_text(encoding='utf-8')


def test_disabling_the_file_sink_creates_nothing(log, monkeypatch):
    monkeypatch.setenv('DAECORE_DISABLE_PROFILE_FILE', '1')
    profile_io.profile_write('disabled')
    assert not log.exists()


def test_missing_login_home_cannot_break_the_profiled_operation(monkeypatch):
    monkeypatch.delenv('DAECORE_PROFILE_LOG_PATH', raising=False)
    monkeypatch.delenv('DAECORE_DISABLE_PROFILE_FILE', raising=False)

    def missing_home():
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(profile_io, 'home', missing_home)
    profile_io.profile_write('operation still completes')


def test_transient_failure_retries_the_same_path_after_a_short_backoff(log, monkeypatch):
    from daecore.observability import rotate

    clock = [0.0]
    calls = []
    def append(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise PermissionError('temporarily unavailable')
        rotate.append_with_rotation(*args, **kwargs)
    monkeypatch.setattr(profile_io, 'append_with_rotation', append)
    monkeypatch.setattr(profile_io.time, 'monotonic', lambda: clock[0])
    profile_io.profile_write('failed')
    profile_io.profile_write('backoff')
    assert len(calls) == 1
    clock[0] = 2.0
    profile_io.profile_write('retry succeeded')
    assert len(calls) == 2
    assert 'retry succeeded' in log.read_text(encoding='utf-8')


def test_busy_log_cannot_hold_the_request_thread(log):
    from daecore.path_lock import serialized_path

    with ThreadPoolExecutor(1) as pool:
        with serialized_path(log):
            pool.submit(profile_io.profile_write, 'busy').result(1)
            assert not log.exists()


@pytest.mark.parametrize('raw', ['', 'tru', 'false\nprivate'])
def test_invalid_profile_file_choice_refuses_without_writing(log, monkeypatch, capsys, raw):
    from daecore import envconf

    monkeypatch.setenv('DAECORE_DISABLE_PROFILE_FILE', raw)
    with pytest.raises(envconf.EnvironmentValueError, match='DAECORE_DISABLE_PROFILE_FILE must be'):
        profile_io.profile_write('must not be written')
    assert not log.exists()
    out, err = capsys.readouterr()
    assert out == err == ''
