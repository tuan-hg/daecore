"""What a later release can do for itself through the launcher that stays behind.

A launcher never changes after it ships, so every later need has to fit what it already does: fetch the
newest release and run that release's handover. These tests use real wheels on a local package index and
the real launcher, with fake releases that hold only a handover.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from installation_verifier import local_index

import _daecore_entry as entry
from tests._helpers.wheels import minimal_wheel

NEWEST = {'kind': 'index', 'version': None}

_RECORDS_ITSELF = '''
import json, pathlib, sys
request = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
with pathlib.Path(request['home'], 'ran.txt').open('a', encoding='utf-8') as log:
    log.write('@VERSION@\\n')
'''

# What a release that raises the floor would ship: an older install goes through the stopping point first.
_RAISES_THE_FLOOR = _RECORDS_ITSELF + '''
import subprocess
home, staging = pathlib.Path(request['home']), pathlib.Path(request['staging'])
if not (home / 'above-the-floor').exists():
    settings = staging / 'bridge-settings'
    settings.mkdir()
    (settings / 'uv.toml').write_text('', encoding='utf-8')
    subprocess.run(
        [request['uv'], 'pip', 'install', '--python', request['launcher_python'], '--no-deps',
         '--only-binary', 'daecore', '--target', str(staging / 'bridge'), 'daecore==1.5.0'],
        cwd=settings, check=True,
    )
    inner = staging / 'bridge-request.json'
    inner.write_text(json.dumps({**request, 'staging': str(staging)}), encoding='utf-8')
    handed = subprocess.run([request['launcher_python'], '-I', str(staging / 'bridge/daecore/_handover.py'), str(inner)])
    if handed.returncode:
        sys.exit(handed.returncode)
with pathlib.Path(request['home'], 'ran.txt').open('a', encoding='utf-8') as log:
    log.write('finished\\n')
'''


def _release(folder: Path, version: str, handover: str) -> Path:
    return minimal_wheel(folder, 'daecore', version, files={'daecore/_handover.py': handover})


@pytest.fixture
def index(tmp_path, monkeypatch):
    """Three fake releases on a local index, with nothing else reachable."""
    wheels = tmp_path / 'wheels'
    releases = [
        _release(wheels, '1.0.0', _RECORDS_ITSELF.replace('@VERSION@', '1.0.0')),
        _release(wheels, '1.5.0', _RECORDS_ITSELF.replace('@VERSION@', '1.5.0')),
        _release(wheels, '2.0.0', _RAISES_THE_FLOOR.replace('@VERSION@', '2.0.0')),
    ]
    empty = tmp_path / 'nothing-else'
    local_index.write_index(empty, [minimal_wheel(tmp_path / 'other', 'unrelated', '1.0.0')])
    monkeypatch.setenv('UV_INDEX', local_index.write_index(tmp_path / 'index', releases))
    monkeypatch.setenv('UV_DEFAULT_INDEX', empty.as_uri())
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('SystemRoot', os.environ.get('SystemRoot', ''))


def test_a_raised_floor_stops_at_the_bridge_by_itself(tmp_path, index, capfd):
    home = tmp_path / 'home'
    home.mkdir()

    assert entry.hand_over(home, ['update'], 'update', NEWEST) == 0, capfd.readouterr().err

    assert (home / 'ran.txt').read_text(encoding='utf-8').splitlines() == ['2.0.0', '1.5.0', 'finished']


def test_an_install_above_the_floor_takes_no_bridge(tmp_path, index, capfd):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'above-the-floor').touch()

    assert entry.hand_over(home, ['update'], 'update', NEWEST) == 0, capfd.readouterr().err

    assert (home / 'ran.txt').read_text(encoding='utf-8').splitlines() == ['2.0.0', 'finished']


def test_a_bridge_that_fails_stops_the_update_and_says_so(tmp_path, monkeypatch, capfd):
    wheels = tmp_path / 'wheels'
    releases = [
        _release(wheels, '1.5.0', 'import sys\nprint("the bridge refused", file=sys.stderr)\nsys.exit(1)\n'),
        _release(wheels, '2.0.0', _RAISES_THE_FLOOR.replace('@VERSION@', '2.0.0')),
    ]
    empty = tmp_path / 'nothing-else'
    local_index.write_index(empty, [minimal_wheel(tmp_path / 'other', 'unrelated', '1.0.0')])
    monkeypatch.setenv('UV_INDEX', local_index.write_index(tmp_path / 'index', releases))
    monkeypatch.setenv('UV_DEFAULT_INDEX', empty.as_uri())
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))
    home = tmp_path / 'home'
    home.mkdir()

    assert entry.hand_over(home, ['update'], 'update', NEWEST) == 1

    assert 'the bridge refused' in capfd.readouterr().err
    assert (home / 'ran.txt').read_text(encoding='utf-8').splitlines() == ['2.0.0']


def test_a_later_release_keeps_the_values_a_shipped_launcher_compares():
    """The first launcher holds these values for good, so no later release may change one.

    Each is written out here as that launcher shipped it. A test that read a value from its
    constant would still pass after a rename, while every launcher already on a machine stopped
    understanding the release.
    """
    from daecore import runtime_use
    from daecore.relay_support import environment, protocol, uninstall_record

    # A finished uninstall asks the launcher waiting outside the runtime to remove it.
    assert (environment.REMOVE_RUNTIME_EXIT, environment.REMOVE_HOME_EXIT) == (0x44414543, 0x44414544)
    # A launcher that offers to end the uninstall's screen too is asked for that by statuses of their own.
    assert (environment.END_UNINSTALL_EXIT, environment.END_PURGE_EXIT) == (0x44414546, 0x44414547)
    assert 'DAECORE_LAUNCHER_ENDS_SCREEN' in environment.HANDOFF_ENV_VARS
    assert 'DAECORE_LAUNCHER_WAITING' in environment.HANDOFF_ENV_VARS
    assert entry.UNINSTALL_RUNTIME_NAME == 'uninstall-runtime'
    # The launcher reads this journal to tell an unfinished uninstall from a finished one.
    assert uninstall_record.UNINSTALL_JOURNAL_NAME == 'uninstall-transaction.json'
    # The launcher refuses to start a runtime whose use record it cannot read.
    assert (runtime_use.RUNTIME_USE_PROTOCOL, runtime_use.RUNTIME_USE_RECORD) == (1, '.daecore-runtime.json')
    # A runtime inside the home asks the launcher that offered it to rename the home, by this note,
    # and learns the outcome when that launcher starts it again; the rename holds recovery's lock.
    from daecore.relay_support import home_rename

    assert environment.RENAME_HOME_EXIT == 0x44414545
    assert {'DAECORE_LAUNCHER_RENAMES', 'DAECORE_RENAME_OUTCOME'} <= environment.HANDOFF_ENV_VARS
    # A launcher that will have its installer remove the `daecore` command after an uninstall says so by this name.
    assert 'DAECORE_LAUNCHER_REMOVES_COMMAND' in environment.HANDOFF_ENV_VARS
    assert (home_rename.RENAME_NOTE_NAME, home_rename.RENAME_NOTE_VERSION) == ('home-rename.json', 1)
    assert home_rename.staged_pointer_path('a' * 32).name == f'home-rename-{"a" * 32}.json'
    assert (protocol.LIFECYCLE_LOCK_NAME, protocol.LIFECYCLE_LOCK_BYTE) == ('lifecycle.lock', 1 << 29)
