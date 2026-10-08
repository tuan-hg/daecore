from __future__ import annotations

import io
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

from daecore.cli import data


@pytest.fixture(autouse=True)
def publication_owner(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))


def _cross_process_publish_worker(destination, payload, start, collision, results):
    from daecore.cli import data as worker_data

    real_replace = worker_data.os.replace

    def _collision_sensitive_replace(source, target):
        if Path(target) != Path(destination):
            return real_replace(source, target)
        if not collision.acquire(block=False):
            raise PermissionError("simulated Windows replace collision")
        try:
            time.sleep(0.3)
            real_replace(source, target)
        finally:
            collision.release()

    worker_data.os.replace = _collision_sensitive_replace
    start.wait(timeout=10)
    try:
        worker_data.write_text_atomic(destination, payload)
    except BaseException as exc:  # noqa: BLE001 untriaged - process result must preserve failure type
        results.put(("error", type(exc).__name__, str(exc)))
    else:
        results.put(("ok", payload[0], len(payload)))


def _cross_process_exclusive_worker(destination, payload, start, results):
    from daecore.cli import data as worker_data

    start.wait(timeout=10)
    try:
        worker_data.write_text_atomic(destination, payload, overwrite=False)
    except BaseException as exc:  # noqa: BLE001 untriaged - process result must preserve failure type
        results.put(("error", type(exc).__name__, str(exc)))
    else:
        results.put(("ok", payload[0], len(payload)))


def test_emit_writes_plain_text_with_print_compatible_controls():
    stream = io.StringIO()
    data.emit("record", stream=stream, end="")
    assert stream.getvalue() == "record"


def test_emit_defaults_to_stdout(capsys):
    data.emit("record")
    captured = capsys.readouterr()
    assert captured.out == "record\n"
    assert captured.err == ""


def test_emit_json_uses_stable_pretty_shape(capsys):
    data.emit_json({"z": 1, "a": 2})
    assert json.loads(capsys.readouterr().out) == {"a": 2, "z": 1}


def _atomic_temps(path: Path) -> list[Path]:
    return list(path.parent.glob('work/atomic-file-*.tmp'))


def test_write_text_atomic_concurrent_same_path_leaves_one_complete_payload(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "report.json"
    payloads = ["A" * 200_000, "B" * 200_000]
    barrier = threading.Barrier(2)
    real_fsync = os.fsync
    real_replace = os.replace
    temp_paths: list[Path] = []
    temp_lock = threading.Lock()

    def _fsync(fd):
        real_fsync(fd)
        if os.fstat(fd).st_size == len(payloads[0]):
            barrier.wait(timeout=5)

    def _replace(source, target):
        if Path(target) == destination:
            with temp_lock:
                temp_paths.append(Path(source))
        real_replace(source, target)

    monkeypatch.setattr(os, "fsync", _fsync)
    monkeypatch.setattr(os, "replace", _replace)
    monkeypatch.setattr(data, "_cross_process_publish_guard", lambda _path: nullcontext())

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda text: data.write_text_atomic(destination, text), payloads))

    assert results == [destination, destination]
    assert len(temp_paths) == 2
    assert temp_paths[0] != temp_paths[1]
    assert destination.read_text(encoding="utf-8") in payloads
    assert _atomic_temps(destination) == []


class _FailingWrite:
    def __init__(self, handle, exc):
        self._handle = handle
        self._exc = exc

    def __enter__(self):
        self._handle.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._handle.__exit__(exc_type, exc, tb)

    def write(self, _text):
        raise self._exc

    def __getattr__(self, name):
        return getattr(self._handle, name)


@pytest.mark.parametrize("stage", ["write", "replace"])
def test_write_text_atomic_failure_preserves_prior_destination_and_cleans_temp(
    monkeypatch, tmp_path, stage,
):
    destination = tmp_path / "report.json"
    destination.write_text("prior", encoding="utf-8")

    if stage == "write":
        real_fdopen = os.fdopen

        def _fdopen(*args, **kwargs):
            handle = real_fdopen(*args, **kwargs)
            return _FailingWrite(handle, OSError('disk full')) if args[1] == 'r+b' else handle

        monkeypatch.setattr(os, "fdopen", _fdopen)
    else:
        real_replace = os.replace

        def refuse(source, target):
            if Path(target) == destination:
                raise OSError('replace denied')
            return real_replace(source, target)

        monkeypatch.setattr(os, 'replace', refuse)

    with pytest.raises(OSError):
        data.write_text_atomic(destination, "replacement")

    assert destination.read_text(encoding="utf-8") == "prior"
    assert _atomic_temps(destination) == []


def test_write_text_atomic_keyboard_interrupt_preserves_prior_and_cleans_temp(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "report.json"
    destination.write_text("prior", encoding="utf-8")
    real_fdopen = os.fdopen

    def _fdopen(*args, **kwargs):
        handle = real_fdopen(*args, **kwargs)
        return _FailingWrite(handle, KeyboardInterrupt()) if args[1] == 'r+b' else handle

    monkeypatch.setattr(os, "fdopen", _fdopen)

    with pytest.raises(data.AtomicWriteInterrupted) as caught:
        data.write_text_atomic(destination, "replacement")

    assert caught.value.publication_state == "not_published"
    assert caught.value.phase == "payload_write"
    assert caught.value.cleanup_complete is True
    assert destination.read_text(encoding="utf-8") == "prior"
    assert _atomic_temps(destination) == []


@pytest.mark.parametrize("overwrite", [True, False])
def test_write_text_atomic_interrupt_during_publication_reports_unknown_state(
    monkeypatch, tmp_path, overwrite,
):
    destination = tmp_path / "report.json"
    if overwrite:
        destination.write_text("prior", encoding="utf-8")
        real_publish = os.replace

        def _publish_then_interrupt(source, target):
            real_publish(source, target)
            if Path(target) == destination:
                raise KeyboardInterrupt()

        monkeypatch.setattr(os, "replace", _publish_then_interrupt)
    else:
        method = 'rename' if os.name == 'nt' else 'link'
        real_publish = getattr(os, method)

        def _publish_then_interrupt(source, target):
            real_publish(source, target)
            raise KeyboardInterrupt()

        monkeypatch.setattr(os, method, _publish_then_interrupt)

    with pytest.raises(data.AtomicWriteInterrupted) as caught:
        data.write_text_atomic(destination, "published", overwrite=overwrite)

    assert caught.value.publication_state == "unknown"
    assert caught.value.phase == "publication"
    assert destination.read_text(encoding="utf-8") == "published"
    assert _atomic_temps(destination) == []


@pytest.mark.parametrize("overwrite", [True, False])
def test_write_text_atomic_interrupt_during_directory_sync_reports_published_state(
    monkeypatch, tmp_path, overwrite,
):
    destination = tmp_path / "report.json"
    if overwrite:
        destination.write_text("prior", encoding="utf-8")
    monkeypatch.setattr(
        data,
        "_fsync_parent_directory",
        lambda _path: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    with pytest.raises(data.AtomicWriteInterrupted) as caught:
        data.write_text_atomic(destination, "published", overwrite=overwrite)

    assert caught.value.publication_state == "published"
    assert caught.value.phase == "directory_sync"
    assert caught.value.cleanup_complete is True
    assert destination.read_text(encoding="utf-8") == "published"
    assert _atomic_temps(destination) == []


@pytest.mark.skipif(os.name == 'nt', reason='Windows no-replace rename leaves no temporary link')
def test_write_text_atomic_interrupt_during_exclusive_cleanup_reports_published_temp(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "golden.jsonl"
    monkeypatch.setattr(
        data,
        "_remove_temp_file",
        lambda _path: (_ for _ in ()).throw(KeyboardInterrupt()),
        raising=False,
    )

    with pytest.raises(data.AtomicWriteInterrupted) as caught:
        data.write_text_atomic(destination, "published", overwrite=False)

    assert caught.value.publication_state == "published"
    assert caught.value.phase == "temp_cleanup"
    assert caught.value.cleanup_complete is False
    assert destination.read_text(encoding="utf-8") == "published"
    assert len(_atomic_temps(destination)) == 1


@pytest.mark.skipif(os.name == 'nt', reason='Windows no-replace rename leaves no temporary link')
def test_write_text_atomic_exclusive_cleanup_permission_error_is_post_publish(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "golden.jsonl"
    sync_calls = []
    monkeypatch.setattr(
        data,
        "_remove_temp_file",
        lambda _path: (_ for _ in ()).throw(PermissionError("temp unlink denied")),
        raising=False,
    )
    monkeypatch.setattr(data, "_fsync_parent_directory", sync_calls.append)

    with pytest.raises(data.AtomicPublishCleanupError, match="temp unlink denied"):
        data.write_text_atomic(destination, "published", overwrite=False)

    assert destination.read_text(encoding="utf-8") == "published"
    assert len(_atomic_temps(destination)) == 1
    assert sync_calls == [destination]


@pytest.mark.skipif(os.name == 'nt', reason='Windows no-replace rename leaves no temporary link')
def test_write_text_atomic_exclusive_cleanup_precedes_durability_sync(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "golden.jsonl"
    order = []
    real_link = os.link
    real_remove = Path.unlink

    def _link(source, target):
        real_link(source, target)
        order.append("publish")

    def _remove(path):
        real_remove(path)
        order.append("cleanup")

    monkeypatch.setattr(os, "link", _link)
    monkeypatch.setattr(data, "_remove_temp_file", _remove, raising=False)
    monkeypatch.setattr(
        data,
        "_fsync_parent_directory",
        lambda _path: order.append("directory_sync"),
    )

    data.write_text_atomic(destination, "published", overwrite=False)

    assert order == ["publish", "cleanup", "directory_sync"]
    assert destination.read_text(encoding="utf-8") == "published"
    assert _atomic_temps(destination) == []


def test_write_text_atomic_busy_is_prepublication_and_cleans_temp(monkeypatch, tmp_path):
    destination = tmp_path / "report.json"
    destination.write_text("prior", encoding="utf-8")

    @contextmanager
    def _busy(_path):
        raise data.AtomicPublishBusyError("publisher busy")
        yield

    monkeypatch.setattr(data, "_cross_process_publish_guard", _busy)

    with pytest.raises(data.AtomicPublishBusyError, match="publisher busy"):
        data.write_text_atomic(destination, "replacement")

    assert destination.read_text(encoding="utf-8") == "prior"
    assert _atomic_temps(destination) == []


@pytest.mark.parametrize('after_publish', [False, True])
def test_process_death_keeps_the_complete_target_and_released_work_is_collectable(tmp_path, after_publish):
    from daecore.work import WorkArea

    destination = tmp_path / 'result.txt'
    destination.write_text('previous', encoding='utf-8')
    code = '''
import os, sys
from pathlib import Path
from daecore.cli.data import write_text_atomic
destination = Path(sys.argv[1])
replace = os.replace
def stop(source, target):
    if Path(target) == destination:
        if sys.argv[2] == 'True':
            replace(source, target)
        os._exit(83)
    return replace(source, target)
os.replace = stop
write_text_atomic(destination, 'published')
'''
    child = subprocess.run([sys.executable, '-c', code, str(destination), str(after_publish)],
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == 83, child.stdout + child.stderr
    assert destination.read_text(encoding='utf-8') == ('published' if after_publish else 'previous')
    assert len(_atomic_temps(destination)) == (0 if after_publish else 1)
    outcomes = WorkArea(tmp_path).collect()
    assert [item.status for item in outcomes] == ([] if after_publish else ['removed'])
    assert not _atomic_temps(destination)
    assert destination.read_text(encoding='utf-8') == ('published' if after_publish else 'previous')


def test_exclusive_publication_does_not_require_hard_links_on_windows(tmp_path, monkeypatch):
    if os.name != 'nt':
        pytest.skip('Windows no-replace publication')
    monkeypatch.setattr(os, 'link', lambda *_a, **_kw: pytest.fail('hard links are not available'))
    destination = tmp_path / 'result.txt'
    assert data.write_text_atomic(destination, 'first', overwrite=False) == destination
    with pytest.raises(FileExistsError):
        data.write_text_atomic(destination, 'second', overwrite=False)
    assert destination.read_text(encoding='utf-8') == 'first'
    assert not _atomic_temps(destination)


def test_parent_directory_fsync_uses_directory_descriptor_on_posix(
    monkeypatch, tmp_path,
):
    opened = []
    fsynced = []
    closed = []
    monkeypatch.setattr(data.os, "name", "posix")
    # Windows has no O_DIRECTORY; a nonzero stand-in keeps the flag check meaningful.
    monkeypatch.setattr(data.os, "O_DIRECTORY", 0x10000, raising=False)
    monkeypatch.setattr(
        data.os,
        "open",
        lambda path, flags: opened.append((Path(path), flags)) or 91,
    )
    monkeypatch.setattr(data.os, "fsync", lambda fd: fsynced.append(fd))
    monkeypatch.setattr(data.os, "close", lambda fd: closed.append(fd))

    data._fsync_parent_directory(tmp_path / "report.json")

    assert str(opened[0][0]).replace("\\", "/") == str(tmp_path).replace("\\", "/")
    flags = opened[0][1]
    assert flags & (data.os.O_WRONLY | data.os.O_RDWR) == 0, 'the directory is opened read-only'
    assert flags & data.os.O_DIRECTORY, 'the directory is opened as a directory'
    assert fsynced == [91]
    assert closed == [91]


def test_parent_directory_fsync_is_not_attempted_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(data.os, "name", "nt")
    monkeypatch.setattr(
        data.os,
        "open",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unexpected directory open")),
    )

    data._fsync_parent_directory(tmp_path / "report.json")


def test_post_publish_directory_fsync_failure_reports_new_destination_state(
    monkeypatch, tmp_path,
):
    destination = tmp_path / "report.json"
    destination.write_text("prior", encoding="utf-8")
    monkeypatch.setattr(
        data,
        "_fsync_parent_directory",
        lambda _path: (_ for _ in ()).throw(OSError("directory fsync failed")),
        raising=False,
    )

    with pytest.raises(data.DirectorySyncError, match="directory fsync failed"):
        data.write_text_atomic(destination, "published")

    assert destination.read_text(encoding="utf-8") == "published"
    assert _atomic_temps(destination) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows cross-process publication contract")
def test_write_text_atomic_windows_cross_process_same_target_is_serialized(tmp_path):
    context = multiprocessing.get_context("spawn")
    destination = tmp_path / "report.json"
    payloads = ["A" * 500_000, "B" * 500_000]
    start = context.Event()
    collision = context.Lock()
    results = context.Queue()
    processes = [
        context.Process(
            target=_cross_process_publish_worker,
            args=(destination, payload, start, collision, results),
        )
        for payload in payloads
    ]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=15) for _process in processes]
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    assert [outcome[0] for outcome in outcomes] == ["ok", "ok"]
    assert destination.read_text(encoding="utf-8") in payloads
    assert _atomic_temps(destination) == []


@pytest.mark.skipif(os.name != "nt", reason="Windows cross-process publication contract")
def test_write_text_atomic_windows_cross_process_exclusive_create_has_one_winner(
    tmp_path,
):
    context = multiprocessing.get_context("spawn")
    destination = tmp_path / "golden.jsonl"
    payloads = ["A" * 500_000, "B" * 500_000]
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(
            target=_cross_process_exclusive_worker,
            args=(destination, payload, start, results),
        )
        for payload in payloads
    ]
    for process in processes:
        process.start()
    start.set()
    outcomes = [results.get(timeout=15) for _process in processes]
    for process in processes:
        process.join(timeout=15)
        assert process.exitcode == 0

    assert sorted(outcome[0] for outcome in outcomes) == ["error", "ok"]
    error = next(outcome for outcome in outcomes if outcome[0] == "error")
    assert error[1] == "FileExistsError"
    assert destination.read_text(encoding="utf-8") in payloads
    assert _atomic_temps(destination) == []


def test_cli_publication_does_not_wait_for_operation_allocation(tmp_path):
    from daecore.work import WorkArea

    area = WorkArea(tmp_path)
    area.publish_bytes(tmp_path / 'seed', b'initial')
    target = tmp_path / 'output.txt'
    with area._guard():
        started = time.monotonic()
        assert data.write_text_atomic(target, 'complete') == target
        elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert target.read_text() == 'complete'
    assert not _atomic_temps(target)


@pytest.mark.skipif(os.name != 'nt', reason='Windows independent publication ranges')
def test_a_busy_destination_does_not_block_another_destination(tmp_path):
    blocked = tmp_path / 'blocked.txt'
    child = subprocess.Popen([sys.executable, '-u', '-c', '''
import sys
from pathlib import Path
from daecore.cli.data import _cross_process_publish_guard
with _cross_process_publish_guard(Path(sys.argv[1])):
    print('held', flush=True)
    sys.stdin.readline()
''', str(blocked)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'held'
        started = time.monotonic()
        for number in range(8):
            data.write_text_atomic(tmp_path / f'other-{number}.txt', 'complete')
        assert time.monotonic() - started < 1.0
        assert child.poll() is None
        assert (tmp_path / '.cli-publication.lock').stat().st_size == 0
        child.communicate('done\n', timeout=10)
        assert child.returncode == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
