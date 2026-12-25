"""A build that a person starts goes before Daecore's own, for as long as its process works."""
from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest

from daecore import lock_wait
from daecore._exclusive_lock import acquire_lease, exclusive_lock_held
from daecore.storage.index.generations.build_priority import (
    build_priority_path,
    manual_build_priority,
    manual_build_priority_requested_by_other,
)
from daecore.storage.index.generations.lease import GenerationLeaseHeldError

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'generation_publication_authority')


def test_the_command_that_has_priority_does_not_stop_its_own_build():
    assert not manual_build_priority_requested_by_other()
    with manual_build_priority():
        assert exclusive_lock_held(build_priority_path())
        assert not manual_build_priority_requested_by_other()
    assert not exclusive_lock_held(build_priority_path())


def test_priority_ends_with_the_process_that_has_it():
    """The other process is killed, so it cleans nothing up. Its number may soon belong to a program that runs for days."""
    program = ('import os, sys\n'
               'from daecore.storage.index.generations.build_priority import manual_build_priority\n'
               "with manual_build_priority('manual refresh'):\n"
               '    print(os.getpid(), flush=True)\n'
               '    sys.stdin.read()\n')
    other = subprocess.Popen([sys.executable, '-c', program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    with other:
        holder = int(other.stdout.readline())
        assert manual_build_priority_requested_by_other()
        with pytest.raises(GenerationLeaseHeldError, match=f'manual refresh in process {holder} since .* has build priority'):
            with manual_build_priority():
                pytest.fail('two commands had priority at once')
        os.kill(holder, signal.SIGTERM)
    assert not manual_build_priority_requested_by_other()
    with manual_build_priority():
        pass


def test_a_check_at_the_same_moment_does_not_refuse_the_command(monkeypatch):
    with manual_build_priority():
        pass
    check = acquire_lease(build_priority_path(), exclusive=False, create=False)
    check.__enter__()
    monkeypatch.setattr(lock_wait.time, 'sleep', lambda _seconds: check.__exit__(None, None, None))
    with manual_build_priority():
        assert exclusive_lock_held(build_priority_path())
