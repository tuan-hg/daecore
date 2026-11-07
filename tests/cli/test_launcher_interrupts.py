"""What Ctrl+C does while the launcher or a handover waits for the stage it started.

The interrupt reaches every process on the terminal, so the stage that owns the work must be the
one that answers it. These tests send a real interrupt to a real process chain: a waiter that gives
up early kills the stage mid-cleanup on POSIX, and on Windows prints a traceback and loses the
stage's exit code.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import _daecore_entry as entry

SRC = Path(entry.__file__).resolve().parent

# The stage that owns the work: it takes longer to clean up than a waiter's patience would last.
_STAGE = '''
import sys, time
from pathlib import Path
try:
    Path(sys.argv[1]).with_name('ready').touch()
    time.sleep(60)
except KeyboardInterrupt:
    time.sleep(1.0)
    print('the stage finished its own cleanup', flush=True)
    sys.exit(3)
'''

_WAITER = '''
import importlib.util, os, sys
from pathlib import Path
which, src, stage, request = sys.argv[1:5]
sys.path.insert(0, src)
if which == 'launcher':
    import _daecore_entry
    code = _daecore_entry._run_handover(Path(stage), {}, Path(request).parent, dict(os.environ))
else:
    spec = importlib.util.spec_from_file_location('handover', Path(src, 'daecore', '_handover.py'))
    handover = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(handover)
    code = handover._wait_for_child([sys.executable, stage, request])
print(f'the waiter saw {code}', flush=True)
sys.exit(code)
'''

# Runs in a terminal of its own, so the interrupt it sends reaches the chain and nothing else.
_TERMINAL = '''
import json, os, signal, subprocess, sys, time
from pathlib import Path
work, command = Path(sys.argv[1]), sys.argv[2:]
if os.name == 'nt':
    import ctypes
    ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
else:
    signal.signal(signal.SIGINT, signal.default_int_handler)
with open(work / 'out.txt', 'w') as out, open(work / 'err.txt', 'w') as err:
    chain = subprocess.Popen(command, stdout=out, stderr=err)
    code = None
    try:
        try:
            deadline = time.monotonic() + 30
            while not (work / 'ready').exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            if os.name == 'nt':
                ctypes.windll.kernel32.GenerateConsoleCtrlEvent(0, 0)
            else:
                os.killpg(os.getpgrp(), signal.SIGINT)
            code = chain.wait(timeout=30)
        except KeyboardInterrupt:
            code = chain.wait(timeout=30)
    finally:
        if chain.poll() is None:
            chain.kill()
(work / 'result.json').write_text(json.dumps({'code': code}), encoding='utf-8')
'''


def _own_terminal() -> dict:
    if sys.platform != 'win32':
        return {'start_new_session': True}
    hidden = subprocess.STARTUPINFO()
    hidden.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    hidden.wShowWindow = subprocess.SW_HIDE
    return {'creationflags': subprocess.CREATE_NEW_CONSOLE, 'startupinfo': hidden}


@pytest.mark.parametrize('waiter', ['launcher', 'handover'])
def test_an_interrupt_is_left_to_the_stage_that_owns_the_work(tmp_path, waiter):
    for name, text in (('stage.py', _STAGE), ('waiter.py', _WAITER), ('terminal.py', _TERMINAL)):
        (tmp_path / name).write_text(text, encoding='utf-8')
    work = tmp_path / 'work'
    work.mkdir()

    subprocess.run(
        [sys.executable, str(tmp_path / 'terminal.py'), str(work), sys.executable, str(tmp_path / 'waiter.py'),
         waiter, str(SRC), str(tmp_path / 'stage.py'), str(work / 'request.json')],
        check=True, timeout=120, **_own_terminal(),
    )

    out = (work / 'out.txt').read_text(encoding='utf-8')
    err = (work / 'err.txt').read_text(encoding='utf-8')
    assert json.loads((work / 'result.json').read_text(encoding='utf-8')) == {'code': 3}, out + err
    assert out.splitlines() == ['the stage finished its own cleanup', 'the waiter saw 3']
    assert 'Traceback' not in err


def test_an_interrupt_while_fetching_a_release_ends_quietly(monkeypatch, capsys):
    def interrupted(*_arguments):
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, 'argv', ['daecore', 'update'])
    monkeypatch.setattr(entry, 'hand_over', interrupted)
    with pytest.raises(SystemExit) as stopped:
        entry.main()
    assert stopped.value.code == 130
    assert capsys.readouterr().err == ''
