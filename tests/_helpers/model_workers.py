"""Model worker stand-ins that a spawned child can import cheaply.

A spawned worker imports the module defining its target. Keeping stand-ins
here, away from test modules that import the MCP server stack, keeps child
startup within the worker's ordinary readiness budget on slow hosts.
"""
from __future__ import annotations

import time


def stalled_after_ready(connection) -> None:
    connection.send({'kind': 'ready'})
    connection.recv()
    time.sleep(60)


def hang_after_ready(connection, *, started=None) -> None:
    connection.send({"kind": "ready"})
    connection.recv()
    if started is not None:
        started.set()
    time.sleep(60.0)


def echo_after_ready(connection) -> None:
    connection.send({"kind": "ready"})
    while True:
        message = connection.recv()
        if message.get("operation") == "shutdown":
            return
        connection.send({
            "request_id": message["request_id"],
            "ok": True,
            "admission_wait": 0.,
            "hold_seconds": 0., "admission_seconds": 0.,
            "result": message["operation"],
        })


def delayed_after_ready(connection, *, hold=None):
    connection.send({'kind': 'ready'})
    operations = []
    while True:
        message = connection.recv()
        operations.append(message['operation'])
        if hold is not None and message['operation'] in {'run_session', 'create_session'}:
            # Bounded, so a caller that waits for this operation fails instead of hanging.
            hold.wait(10)
        time.sleep(message.get('delay', .25 if message['operation'] == 'session_memory' else 0))
        connection.send({'request_id': message['request_id'],
                         'ok': True, 'result': list(operations), 'admission_wait': 0., 'hold_seconds': 0., 'admission_seconds': 0.})


def leaves_freed_memory(connection) -> None:
    from daecore.inference.sessions import worker_process

    def frees_all_but_the_last(_message, *, sessions):
        blocks = [bytes(1000) for _ in range(100_000)]
        sessions['held'] = blocks[-1]  # the C library can shrink a heap only behind its last block

    worker_process.handle_request = frees_all_but_the_last
    worker_process.serve(connection)
