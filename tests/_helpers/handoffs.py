"""Establish a fresh process entry for receiver tests that call below main."""
import os
import subprocess
from types import SimpleNamespace

from daecore.relay_support import environment


def capture_handoffs(monkeypatch, owner=environment):
    monkeypatch.setattr(owner, '_CAPTURED_HANDOFFS', None)
    owner.capture_handoffs()


def register_current_receiver(owner, monkeypatch, env):
    with monkeypatch.context() as launch:
        launch.setattr(subprocess, 'Popen', lambda *_a, **_k: SimpleNamespace(pid=os.getpid(), poll=lambda: None))
        owner.tracked_daemon_popen(['synthetic-daemon'], env=env)
