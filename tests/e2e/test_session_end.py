"""What a killed service and the end of the user's session each leave for the next start, on a real service."""
from __future__ import annotations

import pytest

from tests.e2e._drill_harness import SERVICE_CALLS, result, run_driver

pytestmark = pytest.mark.e2e

_DRIVER = SERVICE_CALLS + r'''
import os, signal, subprocess, sys, threading
from contextlib import closing
from pathlib import Path

import psutil
from daecore.config import load_daemon_config
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.relay_support.identity import acquire_ticket_detail
from daecore.relay_support.protocol import ticket_header

home = Path(sys.argv[1])
(home / "memory").mkdir(parents=True, exist_ok=True)
(home / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
pidfile = home / "daemon.pid"
marker = home / "projects" / "default" / ".store.stopped.json"
started_as = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
              else {"start_new_session": True})
running = []


def auth():
    ticket = acquire_ticket_detail("127.0.0.1", port, running[-1][1]["attach_token"], timeout=5.0)[0]
    assert ticket is not None, "the service did not answer the credential challenge"
    return ticket_header(ticket)


def start():
    """Start the service as its launcher does, and return the steps in which it opened memory."""
    with open(home / "service.log", "a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "daecore.cli", "serve", "--host", "127.0.0.1", "--port", str(port)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log, **started_as)
    old = [record["pid"] for _process, record in running]
    # A killed service leaves its record behind.
    assert wait_until(lambda: read_record()["pid"] not in old, 60), "the new service published no record"
    running.append((process, read_record()))
    status, body, _ = http("/attach/ready", {"wait_sec": 55}, headers=auth())
    assert status == 200, (status, body)
    assert wait_until(lambda: "memory_store_validate" in opening(), 30), opening()
    return opening()


def events(kind):
    rows = [json.loads(line) for line in (home / "daemon_events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row["kind"] == kind]


def opening():
    pid = running[-1][1]["pid"]
    return [row["stage"] for row in events("lifecycle.boot_stage")
            if row["pid"] == pid and row["stage"].startswith("memory_store")]


def call(name, **arguments):
    _frames, session = mcp_post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "session-drill", "version": "0"}}})
    mcp_post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session)
    frames, session = mcp_post({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": name, "arguments": arguments}}, session)
    reply = next(frame for frame in frames if frame.get("id") == 2)["result"]
    assert not reply.get("isError"), reply
    return json.loads(reply["content"][0]["text"]), session


def use(note):
    """Leave the service as a connected agent app does: a lease, an open stream and a change that only its write log holds."""
    status, _lease, _ = http("/attach", {"kind": "conversation", "holder": "session-drill"}, headers=auth())
    assert status == 200, status
    call("annotate_memory", id=memory, content=note, memory_revision=call("inspect", id=memory)[0]["memory_revision"], model=None)
    session = call("browse")[1]
    request = urllib.request.Request(f"https://127.0.0.1:{port}/mcp", method="GET", headers={
        "Accept": "text/event-stream", "Mcp-Session-Id": session, **auth()})
    opened = threading.Event()

    def hold():
        try:
            with urlopen(request, timeout=120) as response:
                opened.set()
                while response.read(1):
                    pass
        except OSError:
            pass  # The service went away, as this drill makes it do.

    threading.Thread(target=hold, daemon=True).start()
    assert opened.wait(15), "the stream did not open"
    assert (marker.parent / "store.enc-wal").stat().st_size and not marker.exists()


def left(process):
    return {"exit_code": process.wait(30), "marker": marker.exists(), "record": pidfile.exists(),
            "reasons": [row["reason"] for row in events("lifecycle.stopped")]}


def kill():
    process, _record = running[-1]
    family = [psutil.Process(process.pid), *psutil.Process(process.pid).children(recursive=True)]
    for member in family:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(family, timeout=15)
    return process


def end_the_session():
    """Send what the system sends, to this one service. The user's own session goes on."""
    process, record = running[-1]
    if os.name == "nt":
        restart_manager_closes(record["pid"])
    else:
        # systemd sends both to the processes of a login session.
        os.kill(record["pid"], signal.SIGTERM)
        os.kill(record["pid"], signal.SIGHUP)
    return process


def restart_manager_closes(pid):
    """Windows' own Restart Manager sends the messages of a session's end to the windows of one process."""
    import ctypes
    from ctypes import wintypes

    class UniqueProcess(ctypes.Structure):
        _fields_ = [("pid", wintypes.DWORD), ("started", wintypes.FILETIME)]

    manager, kernel = ctypes.WinDLL("rstrtmgr"), ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = wintypes.HANDLE(kernel.OpenProcess(0x1000, False, pid))
    times = [wintypes.FILETIME() for _ in range(4)]
    assert kernel.GetProcessTimes(handle, *map(ctypes.byref, times))
    kernel.CloseHandle(handle)
    session, key = wintypes.DWORD(), ctypes.create_unicode_buffer(33)
    assert manager.RmStartSession(ctypes.byref(session), 0, key) == 0
    try:
        only = UniqueProcess(pid, times[0])
        assert manager.RmRegisterResources(session, 0, None, 1, ctypes.byref(only), 0, None) == 0
        needed, count, reasons = wintypes.UINT(), wintypes.UINT(0), wintypes.DWORD()
        manager.RmGetList(session, ctypes.byref(needed), ctypes.byref(count), None, ctypes.byref(reasons))
        refused = manager.RmShutdown(session, 0, None)
        assert not refused, f"the service did not close when Windows asked it to ({refused})"
    finally:
        manager.RmEndSession(session)


out = {}
try:
    # Saving a memory needs the embedding model, which this home lacks, so it exists before the service does.
    with operation_scope(INTERNAL_OPERATION_TYPES["canonical-store-mutation"], initiator=Initiator.INTERNAL):
        with closing(MemoryStore(load_daemon_config())) as store:
            store.remember("The parser owns escapes.")
            memory = store.list_records()[0].id
    start()
    use("Written before the service was killed.")
    out["killed"] = left(kill())
    out["start_after_kill"] = start()
    use("Written before the session ended.")
    out["session_ended"] = left(end_the_session())
    out["start_after_session_end"] = start()
    out["notes"] = sorted(note["content"] for note in call("inspect", id=memory)[0]["notes"])
finally:
    if running and running[-1][0].poll() is None:
        kill()
    for line in (home / "service.log").read_text(encoding="utf-8", errors="replace").splitlines()[-30:]:
        print(line, file=sys.stderr)
print("RESULT " + json.dumps(out))
'''


@pytest.fixture(scope='module')
def drill(tmp_path_factory):
    return result(run_driver(_DRIVER, tmp_path_factory.mktemp('session') / 'home', starts_service=True))


def test_a_killed_service_leaves_no_word_and_the_next_start_checks_memory_first(drill):
    assert not drill['killed']['marker'] and drill['killed']['reasons'] == []
    assert drill['start_after_kill'] == ['memory_store_admission', 'memory_store_open', 'memory_store_validate']


def test_the_end_of_the_session_lets_the_next_start_read_memory_at_once(drill):
    assert drill['session_ended'] == {'exit_code': 0, 'marker': True, 'record': False, 'reasons': ['session end']}
    # Only a start that serves reads before its own check has that check as a separate step.
    assert drill['start_after_session_end'] == [
        'memory_store_admission', 'memory_store_open', 'memory_store_check', 'memory_store_validate']
    assert drill['notes'] == ['Written before the service was killed.', 'Written before the session ended.']
