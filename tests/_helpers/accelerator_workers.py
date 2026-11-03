"""Accelerator worker stand-ins that a spawned child can import cheaply.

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
