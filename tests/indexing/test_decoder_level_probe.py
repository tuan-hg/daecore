"""The level requires a working control and evidence at the operation, including on the real OS."""
from __future__ import annotations

import sys
import sysconfig
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.document_extraction import level, level_probe, session
from daecore.file_hash import sha256_file
from tests.indexing.test_decoder_level import runtime as enrolled_runtime
from tests.indexing.test_windows_decoder_launcher import documents as documents
from tests.indexing.test_windows_decoder_launcher import pool as pool
from tests.indexing.test_windows_decoder_launcher import runtime as runtime


@pytest.mark.usefixtures('isolated_daecore_home')
def test_real_level_with_paired_controls(tmp_path, request):
    if sys.platform == 'win32':
        from daecore.document_extraction import windows_access, windows_launcher

        name, base, entry, site = request.getfixturevalue('runtime')
        sid = windows_launcher.decoder_profile_sid(name)
        storage = windows_access.storage_folder(sid)
        windows_access.restrict_storage(storage, windows_access.identity(storage), sid)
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
    with store.activate(program, daemon=True), session.ExtractionSession() as decoder:
        assert decoder.extract(document, suffix='.html', sha256=sha256_file(document)).disposition == 'parsed'


@pytest.mark.parametrize('op', level.protections(sys.platform))
def test_plain_entry_proves_every_allowed_control(tmp_path, op):
    # This route needs neither a container profile nor a native core.
    paths = (Path(sysconfig.get_path('purelib')),)
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(),
                                      Path(session.__file__).with_name('entry.py'), paths, storage=tmp_path)
    assert program.observe(op, tmp_path, confined=False) == 'allowed', op


@pytest.mark.parametrize('fault', ['missing', 'wrong', 'timeout'])
def test_missing_or_late_canary_is_inconclusive(tmp_path, monkeypatch, fault):
    import psutil

    child_program = tmp_path / 'program'
    child_program.mkdir()
    peer = child_program / 'probe_entry.py'
    pid = child_program / 'pid'
    peer.write_text(
        f'import os,sys,time\nfrom pathlib import Path\nPath({str(pid)!r}).write_text(str(os.getpid()))\n'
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
    assert program.observe('read', tmp_path, confined=False) == 'unconfirmed'
    assert (child_program / 'entered').exists()
    assert not psutil.pid_exists(int(pid.read_text()))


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
    # Replace only the final OS call in this child. Its bootstrap, frames, denial classifier and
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
@pytest.mark.parametrize(('behavior', 'expected'), [('before', 'unconfirmed'), ('silent', 'denied'),
                                                    ('deliver', 'allowed'), ('wrong', 'unconfirmed')])
def test_loopback_grace_starts_at_entered_and_reaps_the_peer(tmp_path, monkeypatch, behavior, expected):
    import subprocess

    import psutil

    from daecore.document_extraction import windows_launcher

    peer = tmp_path / 'probe_entry.py'
    pid = tmp_path / 'pid'
    peer.write_text(
        'import json, os, socket, sys, time\nfrom pathlib import Path\n'
        f'sys.path.insert(0, {str(Path(session.__file__).resolve().parents[2])!r})\n'
        'from daecore.document_extraction import frames\n'
        f'Path({str(pid)!r}).write_text(str(os.getpid()))\n'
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
        + 'time.sleep(30)\n', encoding='utf-8')
    monkeypatch.setattr(level_probe.limits, 'STARTUP_SECONDS', 2)
    monkeypatch.setattr(level_probe.limits, 'WORKER_SECONDS', 2)
    monkeypatch.setattr(level_probe, 'LOOPBACK_GRACE_SECONDS', .5)
    def launch_peer(base, entry, libraries, profile):
        return subprocess.Popen([base, '-I', '-B', '-S', '-u', entry], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    monkeypatch.setattr(windows_launcher, 'spawn_decoder', launch_peer)
    program = level_probe.ProbeProgram(Path(sys._base_executable).resolve(), peer.with_name('entry.py'), ())
    assert program.observe('network', tmp_path, confined=True) == expected
    assert not psutil.pid_exists(int(pid.read_text()))
