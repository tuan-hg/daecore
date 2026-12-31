"""The process-wide reader becomes usable only after its installation is ready."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from daecore.document_extraction import binding, decode, extract_document, level, session
from daecore.file_hash import sha256_file
from daecore.file_read import ReadFailed
from daecore.reader_sandbox import activation
from tests._helpers.decoder_program import Program, runtime, supply_program


@pytest.mark.parametrize('daemon', [False, True])
def test_reads_wait_through_activation_and_stop_at_teardown(tmp_path, monkeypatch, daemon):
    store, root = runtime(tmp_path / 'home', 'selected')
    monkeypatch.setenv('DAECORE_HOME', str(store.home))
    (root.parent / 'current').write_text(str(root))
    program = Program(store)
    store.check(program.measure)
    entered, release, bound, done = (Event() for _ in range(4))

    def prepare(selected, first, repair):
        assert selected == root
        if sys.platform == 'win32':
            assert repair == daemon and first
        entered.set()
        assert release.wait(15)
        return program

    supply_program(monkeypatch, prepare)
    path = tmp_path / 'guide.html'
    path.write_bytes(b'<p>Switch-over text</p>')
    opts = dict(suffix='.html', sha256=sha256_file(path))

    def activate():
        with activation.activate_selected(daemon=daemon, first=not daemon) as note:
            assert note is None
            bound.set()
            assert done.wait(25)

    with ThreadPoolExecutor(1) as thread:
        active = thread.submit(activate)
        try:
            assert entered.wait(10)
            for read in (decode, extract_document):
                with pytest.raises(ReadFailed, match='decoder_level'):
                    read(path, **opts)
            assert program.starts == 0
            release.set()
            assert bound.wait(10)
            for read in (decode, extract_document):
                assert 'Switch-over text' in read(path, **opts).document['text']
            assert program.starts == 2
        finally:
            done.set()
            release.set()
        active.result()
    with pytest.raises(ReadFailed, match='decoder_level'):
        decode(path, **opts)


def test_failed_enrollment_pauses_prior_receipt_and_daemon_survey_can_repair(tmp_path, monkeypatch):
    store, root = runtime(tmp_path / 'home', 'selected')
    monkeypatch.setenv('DAECORE_HOME', str(store.home))
    (root.parent / 'current').write_text(str(root))
    program = Program(store)
    store.check(program.measure)
    calls = []

    def prepare(selected, first, repair):
        calls.append((first, repair))
        if len(calls) < 3:
            raise OSError('scratch reader tree unavailable')
        return program

    supply_program(monkeypatch, prepare)
    with activation.activate_selected(daemon=False, first=True) as note:
        assert 'scratch reader tree unavailable' in note and binding.reading_paused()
    assert binding.installation_observation(store.home, root) == level.Observation(
        'moment', stopped='scratch reader tree unavailable')
    with activation.activate_selected(daemon=True):
        assert binding.reading_paused()
        binding.check_daemon_sweep()
        assert not binding.reading_paused()
        binding.check_daemon_sweep()
    assert len(calls) == 3
    if sys.platform == 'win32':
        assert calls == [(True, False), (True, True), (True, True)]
    assert program.checks == 2


def test_daemon_retries_a_missing_runtime_selection(tmp_path, monkeypatch):
    store, root = runtime(tmp_path / 'home', 'late')
    monkeypatch.setenv('DAECORE_HOME', str(store.home))
    program = Program(store)
    supply_program(monkeypatch, lambda *_: program)
    with activation.activate_selected(daemon=True):
        assert binding.reading_paused()
        (root.parent / 'current').write_text(str(root))
        binding.check_daemon_sweep()
        assert not binding.reading_paused()
        assert program.checks == 1


@pytest.mark.parametrize('arguments', [[], ['--probe-control'], ['--parent-job']])
def test_production_reader_refuses_to_start_as_a_plain_program(arguments):
    import sysconfig

    entry = Path(session.__file__).with_name('entry.py')
    result = subprocess.run([sys._base_executable, '-I', '-B', '-S', entry, *arguments, sysconfig.get_path('purelib')],
                            capture_output=True, input=b'', timeout=10)
    assert result.returncode and not result.stdout and b'requires its platform launcher' in result.stderr


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows document entry')
@pytest.mark.parametrize('missing', ['job', 'container', 'job query', 'token open', 'token query'])
def test_document_service_requires_two_successful_windows_queries(monkeypatch, missing):
    import ctypes
    from ctypes import wintypes

    from daecore.document_extraction import entry, worker

    def job(process, enclosing, result):
        ctypes.cast(result, ctypes.POINTER(wintypes.BOOL))[0] = missing != 'job'
        return missing != 'job query'
    def token(handle, kind, container, size, returned):
        ctypes.cast(container, ctypes.POINTER(wintypes.DWORD))[0] = missing != 'container'
        ctypes.cast(returned, ctypes.POINTER(wintypes.DWORD))[0] = size
        return missing != 'token query'
    monkeypatch.setattr(ctypes.windll.kernel32, 'IsProcessInJob', job)
    monkeypatch.setattr(ctypes.windll.advapi32, 'OpenProcessToken', lambda *_: missing != 'token open')
    monkeypatch.setattr(ctypes.windll.advapi32, 'GetTokenInformation', token)
    monkeypatch.setattr(ctypes.windll.kernel32, 'CloseHandle', lambda _: True)
    monkeypatch.setattr(sys, 'argv', ['entry.py', '--parent-job'])
    monkeypatch.setattr(worker, 'main', lambda **_: pytest.fail('document service started'))
    with pytest.raises(SystemExit, match='requires its platform launcher'):
        entry.main()


@pytest.mark.parametrize('admitted', [1, 2], ids=['before the decoder starts', 'before the document is sent'])
def test_a_pause_published_after_admission_stops_the_read(tmp_path, monkeypatch, admitted):
    """Another process can pause reading after a read was admitted; the file then waits and no decoder gets it."""
    from tests._helpers.decoder_program import launch, open_session

    path = tmp_path / 'guide.html'
    path.write_bytes(b'<p>Paused text</p>')
    with open_session(tmp_path, launch) as decoder:
        program = binding.installed_decoder().program
        answers = iter([False] * admitted)
        monkeypatch.setattr(binding, 'reading_paused', lambda: next(answers, True))
        with pytest.raises(ReadFailed, match='decoder_level'):
            decoder.extract(path, suffix='.html', sha256=sha256_file(path))
        assert program.starts == admitted - 1
