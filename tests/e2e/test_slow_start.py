"""Test that `daecore disable` and `daecore restart` can stop a real service that hangs while it opens its memory."""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import result, run_driver

pytestmark = pytest.mark.e2e

_DRIVER = r'''
import json, os, subprocess, sys, threading, time
from pathlib import Path

import psutil
from daecore.relay_support import spawn_launch, startup

home, command, wait = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
(home / "memory").mkdir(parents=True)
(home / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
opening = home.parent / "opening"
slow = home.parent / "slow_service.py"
slow.write_text(f"""
import os, runpy, sys, time
from daecore.server.lifecycle import ServingContext
def never_opens(*_args, **_options):
    with open({str(opening)!r}, "w") as file:
        file.write(str(os.getpid()))
    time.sleep(300)
ServingContext.memory_store = never_opens
sys.argv[0] = "daecore"
runpy.run_module("daecore.cli", run_name="__main__", alter_sys=False)
""", encoding="utf-8")
spawn_launch._daecore_serve_commands = lambda _selection: [[sys.executable, str(slow)]]
port = int(os.environ["DAECORE_DAEMON_PORT"])
out = {}
relay = threading.Thread(target=lambda: out.update(ready=startup.maybe_spawn_daemon("127.0.0.1", port, wait)))
relay.start()
deadline = time.monotonic() + 60
while not (opening.exists() and opening.read_text()):
    assert time.monotonic() < deadline, "the service never began to open memory"
    time.sleep(.1)
service = psutil.Process(int(opening.read_text()))
if wait < 60:
    relay.join()
try:
    out["goes_on"] = service.is_running()
    done = subprocess.run([sys.executable, "-m", "daecore.cli", command], capture_output=True, text=True, timeout=200)
    out["command"] = [done.returncode, done.stdout[-900:], done.stderr[-900:]]
    out["still_there"] = service.is_running()
finally:
    if service.is_running():
        service.kill()
relay.join()
print("RESULT " + json.dumps(out))
'''


@pytest.mark.parametrize(('command', 'wait'), [('disable', '5'), ('disable', '120'), ('restart', '5')])
def test_a_start_that_hangs_can_be_ended(tmp_path, command, wait):
    """With a wait of 5 seconds, the relay has already stopped waiting for the service. With 120, it is still waiting."""
    ended = result(run_driver(_DRIVER, tmp_path / 'home', command, wait, starts_service=True))
    assert not ended['ready'] and ended['goes_on'], ended
    assert ended['command'][0] == 0 and not ended['still_there'], ended
