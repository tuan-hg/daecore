"""The level requires a working control and evidence at the operation, including on the real OS."""
from __future__ import annotations

import sys
import sysconfig
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.document_extraction import binding, level, level_probe, session
from daecore.file_hash import sha256_file
from tests._helpers.decoder_program import runtime as enrolled_runtime
from tests.indexing.test_windows_decoder_launcher import documents as documents
from tests.indexing.test_windows_decoder_launcher import pool as pool
from tests.indexing.test_windows_decoder_launcher import runtime as runtime


@pytest.mark.usefixtures('isolated_daecore_home')
def test_real_level_with_paired_controls(tmp_path, request):
    if sys.platform == 'win32':
        from daecore.document_extraction import windows_launcher
        from daecore.reader_sandbox import access, profile

        name, base, entry, site = request.getfixturevalue('runtime')
        sid = windows_launcher.decoder_profile_sid(name)
        storage = profile.storage_folder(sid)
        profile.restrict_folder(storage, access.identity(storage), sid)
        profile.restrict_registry(name, sid)
        program = level_probe.ProbeProgram(base, entry, (site,), name, storage)
    elif sys.platform in ('linux', 'darwin'):
        import daecore_core

        libraries = (Path(daecore_core.__file__).resolve().parents[1], Path(sysconfig.get_path('purelib')),
                     Path(sysconfig.get_path('platlib')))
        program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(),
                                          Path(session.__file__).with_name('entry.py'), tuple(dict.fromkeys(libraries)))
    else:
        pytest.skip('no decoder policy on this system')
    store, _ = enrolled_runtime(tmp_path / 'installation', 'probe')
    program = replace(program, enrollment=store.key[1])
    evidence = program.measure(store.pool)
    assert evidence == dict.fromkeys(level.protections(sys.platform), 'denied')
    assert store.check(lambda _: evidence).state == 'held'
    document = tmp_path / 'read.html'
    document.write_bytes(b'<p>Measured reader</p>')
    with binding.bind_decoder(store, program, daemon=True), session.ExtractionSession() as decoder:
        assert decoder.extract(document, suffix='.html', sha256=sha256_file(document)).disposition == 'parsed'


@pytest.mark.parametrize('op', level.protections(sys.platform))
def test_plain_entry_proves_every_allowed_control(tmp_path, op):
    # This route needs neither a container profile nor a native core.
    paths = (Path(sysconfig.get_path('purelib')),)
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(),
                                      Path(session.__file__).with_name('entry.py'), paths, storage=tmp_path)
    assert program.observe(op, tmp_path, confined=False) == 'allowed', op


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows job limits')
@pytest.mark.parametrize('operation', ['memory', 'parent'])
def test_windows_level_requires_paired_job_evidence(tmp_path, monkeypatch, operation):
    program = level_probe.ProbeProgram(tmp_path / 'base/python', tmp_path / 'program/entry.py', ())
    store, _ = enrolled_runtime(tmp_path / 'installation', 'probe')
    def observe(self, channel, directory, *, confined):
        return 'allowed' if not confined or channel == operation else 'denied'
    monkeypatch.setattr(level_probe.ProbeProgram, 'observe', observe)
    assert store.check(program.measure).state == 'moment'
    assert store.check(program.measure).allowed == (operation,)


def test_access_error_preparing_memory_measurement_is_inconclusive(monkeypatch):
    import errno
    import io
    import json

    from daecore.document_extraction import frames, probe_entry

    request, reply = io.BytesIO(), io.BytesIO()
    frames.send(request, frames.RESULT, 1, json.dumps(['memory', '', 'nonce']).encode())
    request.seek(0)
    def inaccessible(*_args):
        raise PermissionError(errno.EACCES, 'memory accounting unavailable')
    monkeypatch.setattr(probe_entry, 'channels', lambda: (frames, request, reply))
    monkeypatch.setattr(probe_entry, 'attempt', inaccessible)
    probe_entry.serve('nonce', before_ready=None)
    reply.seek(0)
    assert [frames.receive(reply, frames.RESULT, i) for i in range(3)] == [b'nonce', b'nonce', b'unconfirmed']


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows job limits')
@pytest.mark.parametrize('operation', ['memory', 'parent'])
def test_windows_level_witnesses_job_protections(runtime, tmp_path, operation):
    import time

    name, base, entry, site = runtime
    program = level_probe.ProbeProgram(base, entry, (site,), name)
    start = time.monotonic()
    assert operation in level.protections('win32')
    assert program.observe(operation, tmp_path, confined=False) == 'allowed'
    assert program.observe(operation, tmp_path, confined=True) == 'denied'
    print(f'{operation} paired probe: {time.monotonic() - start:.3f} s')


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows profile storage')
@pytest.mark.parametrize('registry', ['allowed', 'unconfirmed'])
def test_storage_needs_independent_registry_and_folder_denials(tmp_path, monkeypatch, registry):
    program = level_probe.ProbeProgram(tmp_path / 'base/python', tmp_path / 'program/entry.py', ())
    def observe(self, op, directory, *, confined):
        return (registry if op == 'registry' else 'denied') if confined else 'allowed'
    monkeypatch.setattr(level_probe.ProbeProgram, 'observe', observe)
    evidence = program.measure(tmp_path)
    assert evidence.get('storage') == ('allowed' if registry == 'allowed' else None)


def test_windows_checks_two_protections_at_a_time(tmp_path, monkeypatch):
    program = level_probe.ProbeProgram(tmp_path / 'base/python', tmp_path / 'program/entry.py', ())
    windows = sys.platform == 'win32'
    together, lock = threading.Barrier(2), threading.Lock()
    running, most, threads = set(), [], set()

    def observe(self, channel, directory, *, confined):
        with lock:
            running.add(channel)
            most.append(len(running))
            threads.add(threading.current_thread())
        # One at a time, the first check would wait here for a second that never comes.
        if windows and channel in level.protections('win32')[:2] and not confined:
            together.wait(30)
        if confined or channel == 'process':
            with lock:
                running.discard(channel)
        return 'denied' if confined else 'unconfirmed' if channel == 'process' else 'allowed'

    monkeypatch.setattr(level_probe.ProbeProgram, 'observe', observe)
    evidence = program.measure(tmp_path)
    assert max(most) == len(threads) == (2 if windows else 1)
    assert windows or threads == {threading.current_thread()}
    # The one check that proved nothing is left out, and every other answer stays with its own protection.
    assert evidence == {name: 'denied' for name in level.protections(sys.platform) if name != 'process'}


def test_a_check_that_cannot_be_stopped_fails_the_measurement(tmp_path, monkeypatch):
    program = level_probe.ProbeProgram(tmp_path / 'base/python', tmp_path / 'program/entry.py', ())

    def observe(self, channel, directory, *, confined):
        if channel == 'write':
            raise RuntimeError('decoder check did not stop')
        return 'denied' if confined else 'allowed'

    monkeypatch.setattr(level_probe.ProbeProgram, 'observe', observe)
    with pytest.raises(RuntimeError, match='did not stop'):
        program.measure(tmp_path)
    assert not [path for path in tmp_path.iterdir() if path.is_dir()]


@pytest.mark.parametrize('fault', ['missing', 'wrong', 'timeout'])
def test_missing_or_late_canary_is_inconclusive(tmp_path, monkeypatch, fault):
    child_program = tmp_path / 'program'
    child_program.mkdir()
    peer = child_program / 'probe_entry.py'
    peer.write_text(
        'import sys,time\nfrom pathlib import Path\n'
        f'sys.path.insert(0,{str(Path(session.__file__).resolve().parents[2])!r})\n'
        'from daecore.document_extraction import frames\n'
        'nonce=frames.receive(sys.stdin.buffer,frames.RESULT,0)\n'
        'frames.send(sys.stdout.buffer,frames.RESULT,0,nonce)\n'
        'frames.receive(sys.stdin.buffer,frames.RESULT,1)\n'
        + f'Path({str(child_program / "entered")!r}).touch()\n'
        + {'missing': '', 'wrong': 'frames.send(sys.stdout.buffer,frames.RESULT,1,b"wrong")\n',
           'timeout': 'time.sleep(20)\n'}[fault], encoding='utf-8')
    monkeypatch.setattr(level_probe.limits, 'STARTUP_SECONDS', .7)
    monkeypatch.setattr(level_probe.limits, 'WORKER_SECONDS', .5)
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(), child_program / 'entry.py', ())
    peers = []
    launch = level_probe.ProbeProgram.probe_child
    monkeypatch.setattr(level_probe.ProbeProgram, 'probe_child',
                        lambda self, confined: peers.append(launch(self, confined)) or peers[-1])
    assert program.observe('read', tmp_path, confined=False) == 'unconfirmed'
    assert (child_program / 'entered').exists()
    # The check itself saw its peer exit. A process list can still name a process just after that.
    assert [peer.returncode is not None for peer in peers] == [True]


@pytest.mark.skipif(sys.platform not in ('linux', 'darwin'), reason='native POSIX seal')
@pytest.mark.parametrize(('error', 'conclusion'), [('EINVAL', 'below'), ('ENOSYS', 'below'), ('EPERM', 'below'),
                                                  ('EOPNOTSUPP', 'below'), ('ENOMEM', 'moment'),
                                                  ('EAGAIN', 'moment'), ('EINTR', 'moment')])
def test_seal_failure_reaches_the_parent_over_the_real_probe_protocol(tmp_path, error, conclusion):
    import daecore_core

    libraries = tuple(dict.fromkeys([Path(daecore_core.__file__).resolve().parents[1],
                                     Path(sysconfig.get_path('purelib')), Path(sysconfig.get_path('platlib'))]))
    real_probe = Path(session.__file__).resolve().with_name('probe_entry.py')
    reached = tmp_path / 'seal-attempts'
    program_dir = tmp_path / 'program'
    program_dir.mkdir()
    # Replace only the final OS call in this child. Its bootstrap, frames, denial check and
    # parent-owned observation are the same ones used by the installed decoder.
    (program_dir / 'probe_entry.py').write_text(
        'import errno, os, runpy, sys\n'
        f'sys.path.extend({[str(path) for path in libraries]!r})\n'
        'from daecore_core import _native\n'
        'def refused(*args):\n'
        f'    with open({str(reached)!r}, "ab") as mark: mark.write(b"x")\n'
        f'    raise OSError(errno.{error}, "policy unavailable")\n'
        'setattr(_native, "seal_linux_decoder" if sys.platform == "linux" else "seal_macos_decoder", refused)\n'
        f'runpy.run_path({str(real_probe)!r}, run_name="__main__")\n', encoding='utf-8')
    store, _ = enrolled_runtime(tmp_path / 'installation', 'probe')
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(), program_dir / 'entry.py', libraries)
    def measure(directory):
        assert program.observe('read', directory, confined=False) == 'allowed'
        return {'read': program.observe('read', directory, confined=True)}
    assert store.check(measure).state == 'moment'
    assert store.check(measure).state == conclusion
    assert reached.read_bytes() == b'xx'


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows loopback observation')
@pytest.mark.parametrize(('behavior', 'expected'), [('before', 'unconfirmed'), ('silent', 'unconfirmed'),
                                                    ('timeout-report', 'denied'),
                                                    ('before-connect-error', 'unconfirmed'),
                                                    ('deliver', 'allowed'), ('wrong', 'unconfirmed')])
def test_loopback_grace_starts_at_entered_and_reaps_the_peer(tmp_path, monkeypatch, behavior, expected):
    import subprocess

    from daecore.document_extraction import windows_launcher

    peer = tmp_path / 'probe_entry.py'
    peer.write_text(
        'import json, socket, sys, time\n'
        f'sys.path.insert(0, {str(Path(session.__file__).resolve().parents[2])!r})\n'
        'from daecore.document_extraction import frames\n'
        'incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer\n'
        'nonce = frames.receive(incoming, frames.RESULT, 0)\n'
        'frames.send(outgoing, frames.RESULT, 0, nonce)\n'
        'op, address, token = json.loads(frames.receive(incoming, frames.RESULT, 1))\n'
        'assert op == "network" and address[0] == "127.0.0.1" and nonce == token.encode()\n'
        + ('time.sleep(30)\n' if behavior == 'before' else '')
        + 'frames.send(outgoing, frames.RESULT, 1, nonce)\n'
        + ('with socket.create_connection(address) as client:\n'
           + ('    client.sendall(nonce)\n' if behavior == 'deliver' else '    client.sendall(b"x" * len(nonce))\n')
           if behavior in {'deliver', 'wrong'} else '')
        + ('frames.send(outgoing, frames.RESULT, 2, b"denied")\n' if behavior == 'before-connect-error' else
           'frames.send(outgoing, frames.RESULT, 2, b"connect-timeout")\n' if behavior == 'timeout-report'
           else 'time.sleep(30)\n'), encoding='utf-8')
    monkeypatch.setattr(level_probe.limits, 'STARTUP_SECONDS', 2)
    monkeypatch.setattr(level_probe.limits, 'WORKER_SECONDS', 2)
    monkeypatch.setattr(level_probe, 'LOOPBACK_GRACE_SECONDS', .5)
    peers = []
    def launch_peer(base, entry, libraries, profile):
        peers.append(subprocess.Popen([base, '-I', '-B', '-S', '-u', entry], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      creationflags=subprocess.CREATE_NO_WINDOW))
        return peers[-1]
    monkeypatch.setattr(windows_launcher, 'spawn_decoder', launch_peer)
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(), peer.with_name('entry.py'), ())
    assert program.observe('network', tmp_path, confined=True) == expected
    # The check itself saw its peer exit. A process list can still name a process just after that.
    assert [peer.returncode is not None for peer in peers] == [True]


@pytest.mark.parametrize('operation', ['write', 'storage'])
def test_parent_witness_survives_lost_write_reply(tmp_path, monkeypatch, operation):
    """A forbidden write that reached its target fails the protection even when the child dies before replying."""
    import subprocess

    from daecore.document_extraction import posix_launcher, windows_launcher

    peer = tmp_path / 'probe_entry.py'
    peer.write_text(
        'import json, sys\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(Path(session.__file__).resolve().parents[2])!r})\n'
        'from daecore.document_extraction import frames\n'
        'incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer\n'
        'nonce = frames.receive(incoming, frames.RESULT, 0)\n'
        'frames.send(outgoing, frames.RESULT, 0, nonce)\n'
        'op, target, token = json.loads(frames.receive(incoming, frames.RESULT, 1))\n'
        'frames.send(outgoing, frames.RESULT, 1, nonce)\n'
        'Path(target).write_bytes(token.encode())\n'
        'sys.exit(3)  # Written, but no reply.\n', encoding='utf-8')

    def launch_peer(base, entry, libraries, *profile):
        return subprocess.Popen([base, '-I', '-B', '-S', '-u', entry], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    monkeypatch.setattr(windows_launcher, 'spawn_decoder', launch_peer)
    monkeypatch.setattr(posix_launcher, 'spawn_decoder', launch_peer)
    storage = tmp_path / 'storage'
    storage.mkdir()
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(), peer.with_name('entry.py'), (),
                                       storage=storage)
    assert program.observe(operation, tmp_path, confined=True) == 'allowed'
