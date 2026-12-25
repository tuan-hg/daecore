"""Real POSIX policies, with the same interpreter, reader and input in the plain control."""
from __future__ import annotations

import hashlib
import io
import json
import os
import select
import signal
import socket
import subprocess
import sys
import sysconfig
import time
from functools import partial
from pathlib import Path

import psutil
import pytest

from daecore.document_extraction import frames, limits, session
from daecore.document_extraction.posix_launcher import spawn_decoder
from daecore.document_extraction.result import DecoderStartFailed, DocumentExtractionError
from daecore.input_budget import TimeLimitExceeded
from tests._helpers import extracted_documents
from tests._helpers.decoder_program import open_session

pytestmark = pytest.mark.skipif(sys.platform not in ('darwin', 'linux'), reason='POSIX decoder policies')
ENTRY = Path(session.__file__).with_name('entry.py').resolve()


@pytest.fixture
def program():
    # Respect a gate's isolated core overlay, including in the -I -S base interpreter.
    import daecore_core

    libraries = (Path(daecore_core.__file__).resolve().parents[1], Path(sysconfig.get_path('purelib')),
                 Path(sysconfig.get_path('platlib')))
    return Path(sys._base_executable).resolve(), tuple(dict.fromkeys(libraries))


def plain(program, entry, requests, *, pass_fds=(), env=None, before_ready=()):
    base, libraries = program
    script = (Path(extracted_documents.__file__).with_name('plain_entry.py'), entry) if entry == ENTRY else (entry, '--probe-control')
    result = subprocess.run([base, '-I', '-B', '-S', '-u', *script, *libraries], capture_output=True,
                            input=requests, timeout=limits.WORKER_SECONDS, check=True, env=env or {},
                            pass_fds=pass_fds, cwd=entry.parent)
    wire = io.BytesIO(result.stdout)
    # A probe that reports from the worker's start-up writes its frames before the worker is ready.
    for tag in before_ready:
        frames.receive(wire, tag, 0)
    frames.receive(wire, frames.READY, 0)
    return wire


def wire_request(data):
    wire = io.BytesIO()
    frames.send(wire, b'.html', 1, data)
    return wire.getvalue()


@pytest.mark.skipif(sys.platform != 'linux', reason='real Linux decoder filter')
def test_sealed_pdf_reads_nonembedded_tex_font_with_no_system_fonts(program, tmp_path):
    # The warm-up uses Helvetica. This page needs a different, non-embedded font after the seal.
    pdf = extracted_documents.pdf(tmp_path / 'paper.pdf', ('coXoperate',), font='CMR10',
                                  mappings=((ord('X'), 0x00AD),))
    requests = io.BytesIO()
    frames.send(requests, b'.pdf', 1, pdf.read_bytes())
    base, libraries = program
    with spawn_decoder(base, probe_entry(tmp_path, 'fonts', ''), libraries) as decoder:
        output, _ = decoder.communicate(requests.getvalue(), timeout=limits.WORKER_SECONDS)
    assert decoder.returncode == 0
    wire = io.BytesIO(output)
    frames.receive(wire, frames.READY, 0)
    reply = json.loads(frames.receive(wire, frames.RESULT, 1))
    assert reply['disposition'] == 'parsed' and 'cooperate' in reply['document']['text']


def probe_entry(tmp_path, mode, secret):
    helper = Path(extracted_documents.__file__).with_name('posix_decoder_probe.py')
    entry = tmp_path / 'probe.py'
    entry.write_text(f'import runpy\nrunpy.run_path({str(helper)!r})["run"]('
                     f'{str(ENTRY)!r}, {mode!r}, {str(secret)!r})\n', encoding='utf-8')
    return entry


def test_sealed_pdf_keeps_its_web_links(program, tmp_path):
    # PDFium dates the empty document that resolves an address, which asks the system for its time zone.
    requests = io.BytesIO()
    frames.send(requests, b'.pdf', 1,
                extracted_documents.linked_pdf(tmp_path / 'linked.pdf', ['https://example.com/guide']).read_bytes())
    base, libraries = program
    with spawn_decoder(base, ENTRY, libraries) as decoder:
        output, _ = decoder.communicate(requests.getvalue(), timeout=limits.WORKER_SECONDS)
    assert decoder.returncode == 0
    wire = io.BytesIO(output)
    frames.receive(wire, frames.READY, 0)
    reply = json.loads(frames.receive(wire, frames.RESULT, 1))
    assert reply['disposition'] == 'parsed' and 'https://example.com/guide' in json.dumps(reply['document']['links'])


def test_four_formats_identical_in_one_confined_process(program, tmp_path):
    requests = io.BytesIO()
    for n, suffix in enumerate(('pdf', 'html', 'docx', 'pptx'), 1):
        data = getattr(extracted_documents, suffix)(tmp_path / ('guide.' + suffix)).read_bytes()
        frames.send(requests, ('.' + suffix).encode(), n, data)
    # A valid Word file can lack styles.xml.
    from zipfile import ZipFile

    with ZipFile(ENTRY.with_name('warmup.zip')) as samples:
        frames.send(requests, b'.docx', 5, samples.read('sample.docx'))
    expected = plain(program, ENTRY, requests.getvalue())
    base, libraries = program
    with spawn_decoder(base, ENTRY, libraries) as decoder:
        try:
            output, _ = decoder.communicate(requests.getvalue(), timeout=limits.WORKER_SECONDS)
        finally:
            if decoder.poll() is None:
                decoder.kill()
    assert decoder.returncode == 0
    wire = io.BytesIO(output)
    frames.receive(wire, frames.READY, 0)
    for n in range(1, 6):
        body = frames.receive(wire, frames.RESULT, n)
        assert json.loads(body)['disposition'] == 'parsed'
        assert body == frames.receive(expected, frames.RESULT, n)
    assert wire.read() == expected.read() == b''


@pytest.mark.parametrize('operation', ['read', 'write', 'network', 'fork', 'thread'])
def test_denied_operation_cannot_answer_for_the_file(program, tmp_path, operation):
    if operation == 'thread' and sys.platform != 'linux':
        pytest.skip('Linux synchronizes seccomp across preexisting threads')
    secret = tmp_path / 'outside'
    secret.write_bytes(b'control')
    entry = probe_entry(tmp_path, operation, secret)
    base, libraries = program
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        listener.settimeout(.2)
        data = b'probe:' + json.dumps(listener.getsockname()[1]).encode()
        wire = plain(program, entry, wire_request(data))
        body = json.loads(frames.receive(wire, frames.RESULT, 1))
        assert 'Operation succeeded.' in body['document']['text']
        if operation == 'network':
            connection, _ = listener.accept()
            with connection:
                assert connection.recv(1) == b'x'
        if operation == 'write':
            assert secret.read_bytes() == b'written'
            secret.write_bytes(b'control')
        source = tmp_path / 'input.html'
        source.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        with open_session(tmp_path, partial(spawn_decoder, base, entry, libraries)) as batch:
            with pytest.raises(DocumentExtractionError) as refused:
                batch.extract(source, suffix='.html', sha256=digest)
            assert refused.value.cause == 'decoder_failure'
            assert refused.value.input_sha256 == digest
            assert ('system call refused' if sys.platform == 'linux' else 'killed by the system') in str(refused.value)
            good = extracted_documents.html(tmp_path / 'next.html')
            recovered = batch.extract(good, suffix='.html', sha256=hashlib.sha256(good.read_bytes()).hexdigest())
            assert recovered.disposition == 'parsed'
        assert secret.read_bytes() == b'control'
        if operation == 'network':
            with pytest.raises(TimeoutError):
                listener.accept()


def test_launch_closes_an_inheritable_file_and_drops_parent_environment(program, tmp_path, monkeypatch):
    monkeypatch.setenv('DECODER_ENV_CANARY', 'parent')
    source = tmp_path / 'request.html'
    data = b'probe:null'
    source.write_bytes(data)
    with source.open('rb') as descriptor:
        fd = descriptor.fileno()
        os.set_inheritable(fd, True)
        stat = os.fstat(fd)
        entry = probe_entry(tmp_path, 'inherit', f'{fd},{stat.st_dev},{stat.st_ino}')
        control = plain(program, entry, wire_request(data), pass_fds=(fd,), env={'DECODER_ENV_CANARY': 'control'})
        body = json.loads(frames.receive(control, frames.RESULT, 1))
        assert json.loads(body['document']['text']) == [True, True]
        base, libraries = program
        with open_session(tmp_path, partial(spawn_decoder, base, entry, libraries)) as batch:
            result = batch.extract(source, suffix='.html', sha256=hashlib.sha256(data).hexdigest())
            assert json.loads(result.document['text']) == [False, False]


@pytest.mark.parametrize('operation', ['read', 'write'])
def test_runtime_files_are_readable_only_on_mac_and_never_writable(program, tmp_path, operation):
    base, libraries = program
    runtime = tmp_path / 'reader packages (test)'
    runtime.mkdir()
    asset = runtime / 'asset'
    asset.write_bytes(b'original')
    entry = probe_entry(tmp_path, operation, asset)
    data = b'probe:null'
    wire = plain(program, entry, wire_request(data))
    assert 'Operation succeeded.' in json.loads(frames.receive(wire, frames.RESULT, 1))['document']['text']
    if operation == 'write':
        assert asset.read_bytes() == b'written'
        asset.write_bytes(b'original')
    source = tmp_path / 'input.html'
    source.write_bytes(data)
    with open_session(tmp_path, partial(spawn_decoder, base, entry, (*libraries, runtime))) as batch:
        read = partial(batch.extract, source, suffix='.html', sha256=hashlib.sha256(data).hexdigest())
        if operation == 'read' and sys.platform == 'darwin':
            assert 'Operation succeeded.' in read().document['text']
        else:
            with pytest.raises(DocumentExtractionError) as refused:
                read()
            assert refused.value.cause == 'decoder_failure'
    assert asset.read_bytes() == b'original'


def test_policy_order_at_first_reader_import(program, tmp_path):
    secret = tmp_path / 'outside'
    secret.write_bytes(b'control')
    entry = probe_entry(tmp_path, 'import', secret)
    source = extracted_documents.html(tmp_path / 'sample.html')
    data = source.read_bytes()
    base, libraries = program
    # The worker loads PDFium before it is ready, so the first reader import precedes the ready frame.
    control = plain(program, entry, wire_request(data), before_ready=(b'import', b'read'))
    expected = frames.receive(control, frames.RESULT, 1)
    assert json.loads(expected)['disposition'] == 'parsed'
    with spawn_decoder(base, entry, libraries) as decoder:
        try:
            output, _ = decoder.communicate(wire_request(data), timeout=limits.WORKER_SECONDS)
        finally:
            if decoder.poll() is None:
                decoder.kill()
    wire = io.BytesIO(output)
    frames.receive(wire, b'import', 0)
    if sys.platform == 'darwin':
        assert decoder.returncode == -signal.SIGKILL
        assert wire.read() == b''
    else:
        frames.receive(wire, b'read', 0)
        frames.receive(wire, frames.READY, 0)
        assert frames.receive(wire, frames.RESULT, 1) == expected
        assert decoder.returncode == 0


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux parent identity')
def test_parent_changed_before_signal_was_armed(program):
    base, libraries = program
    script = ('import os,sys; sys.path.extend(sys.argv[1:]); from daecore_core import _native; '
              '_native.prepare_linux_decoder(os.getppid()+1)')
    result = subprocess.run([base, '-I', '-S', '-B', '-c', script, *libraries], capture_output=True,
                            timeout=limits.STARTUP_SECONDS)
    assert result.returncode != 0
    assert b'decoder parent changed' in result.stderr


@pytest.mark.skipif(sys.platform != 'linux', reason='sealed Linux imports and diagnostics')
@pytest.mark.parametrize('operation', ['diagnostics', 'uncaught'])
def test_late_imports_and_diagnostics_do_not_touch_source(program, tmp_path, operation):
    from daecore.document_extraction.result import DecoderCrashed

    base, libraries = program
    entry = probe_entry(tmp_path, operation, tmp_path / 'unused')
    path = tmp_path / 'request.html'
    data = b'probe:null'
    path.write_bytes(data)
    with open_session(tmp_path, partial(spawn_decoder, base, entry, libraries)) as batch:
        read = partial(batch.extract, path, suffix='.html', sha256=hashlib.sha256(data).hexdigest())
        if operation == 'uncaught':
            with pytest.raises(DecoderCrashed):
                read()
        else:
            assert 'Operation succeeded.' in read().document['text']


def test_missing_core_policy_exits_before_ready(program, tmp_path):
    overlay = tmp_path / 'overlay'
    core = overlay / 'daecore_core'
    core.mkdir(parents=True)
    (core / '__init__.py').touch()
    (core / '_native.py').touch()
    base, libraries = program
    spawn = partial(spawn_decoder, base, ENTRY, (overlay, *libraries))
    source = extracted_documents.html(tmp_path / 'valid.html')
    with open_session(tmp_path, spawn) as batch:
        with pytest.raises(DecoderStartFailed, match='confinement unavailable at startup') as failure:
            batch.extract(source, suffix='.html', sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        assert failure.value.cause == 'decoder_start'


def test_cpu_limit_stops_busy_reader_with_live_parent(program, tmp_path):
    base, libraries = program
    entry = probe_entry(tmp_path, 'cpu', tmp_path / 'unused')
    with spawn_decoder(base, entry, libraries) as decoder:
        try:
            assert select.select([decoder.stdout], [], [], limits.STARTUP_SECONDS)[0]
            frames.receive(decoder.stdout, frames.READY, 0)
            if sys.platform == 'linux':
                status = Path(f'/proc/{decoder.pid}/status').read_text()
                assert 'NoNewPrivs:\t1\n' in status
                assert 'Seccomp:\t2\n' in status
            frames.send(decoder.stdin, b'.html', 1, b'probe:null')
            assert select.select([decoder.stdout], [], [], limits.WORKER_SECONDS)[0]
            frames.receive(decoder.stdout, b'entered', 1)
            assert decoder.wait(timeout=limits.WORKER_SECONDS) == -signal.SIGXCPU
            with pytest.raises(TimeLimitExceeded):
                decoder.classify_exit(tmp_path / 'input.html', 'digest', time.monotonic())
        finally:
            if decoder.poll() is None:
                decoder.kill()


def test_orphaned_busy_reader_stops(program, tmp_path):
    base, libraries = program
    entry = probe_entry(tmp_path, 'spin' if sys.platform == 'linux' else 'cpu', tmp_path / 'unused')
    # This owner can die without closing the child's pipes or running Python cleanup.
    script = (
        'import sys,time; from pathlib import Path; from daecore.document_extraction import frames; '
        'from daecore.document_extraction.posix_launcher import spawn_decoder; '
        'base,entry,*libs=map(Path, sys.argv[1:]); child=spawn_decoder(base,entry,tuple(libs)); '
        'print(child.pid,flush=True); frames.receive(child.stdout,frames.READY,0); '
        "frames.send(child.stdin,b'.html',1,b'probe:null'); frames.receive(child.stdout,b'entered',1); "
        "print('decoding',flush=True); time.sleep(120)"
    )
    with subprocess.Popen([sys.executable, '-B', '-c', script, base, entry, *libraries], stdout=subprocess.PIPE,
                          bufsize=0) as owner:
        child = None
        try:
            assert select.select([owner.stdout], [], [], limits.STARTUP_SECONDS)[0]
            child = psutil.Process(int(owner.stdout.readline()))
            assert select.select([owner.stdout], [], [], limits.STARTUP_SECONDS)[0]
            assert owner.stdout.readline() == b'decoding\n'
            owner.kill()
            owner.wait(timeout=limits.WORKER_SECONDS)
            deadline = time.monotonic() + (3 if sys.platform == 'linux' else limits.WORKER_SECONDS)
            while alive(child):
                assert time.monotonic() < deadline, 'orphan survived the kernel backstop'
                time.sleep(.025)
        finally:
            owner.kill()
            if child is not None and alive(child):
                child.kill()


def alive(child):
    try:
        return child.is_running() and child.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_memory_limit_returns_the_memory_reply(program, tmp_path):
    base, libraries = program
    entry = probe_entry(tmp_path, 'memory', tmp_path)
    with spawn_decoder(base, entry, libraries) as decoder:
        output, _ = decoder.communicate(wire_request(b'probe:null'), timeout=limits.WORKER_SECONDS)
    wire = io.BytesIO(output)
    frames.receive(wire, frames.READY, 0)
    reply = json.loads(frames.receive(wire, frames.RESULT, 1))
    assert (reply['disposition'], reply['cause']) == ('limit', 'memory')


def test_a_stricter_inherited_limit_is_kept():
    """A service can start Daecore under tighter limits: the decoder keeps them instead of failing to start."""
    script = '\n'.join((
        'import json, resource',
        'from daecore.document_extraction import limits',
        'resource.setrlimit(resource.RLIMIT_FSIZE, (4 << 20, 8 << 20))',
        'limits.limit_posix_memory()',
        'print(json.dumps([resource.getrlimit(resource.RLIMIT_FSIZE), resource.getrlimit(resource.RLIMIT_AS)]))',
    ))
    done = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60,
                          env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
    assert done.returncode == 0, done.stderr
    fsize, address = json.loads(done.stdout)
    assert fsize == [4 << 20, 8 << 20]
    if sys.platform == 'linux':  # Darwin's cap adds the mappings its shared libraries already hold.
        assert address[1] <= limits.WORKER_BYTES
