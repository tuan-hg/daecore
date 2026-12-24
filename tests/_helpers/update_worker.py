"""A stand-in for the process an update hands its work to."""
from __future__ import annotations

import subprocess
from collections.abc import Callable


class EndedWorker:
    """A worker that has done its work by the time it is started."""

    def __init__(self, returncode: int = 0) -> None:
        self.returncode = returncode

    def __enter__(self) -> EndedWorker:
        return self

    def __exit__(self, *_failure) -> None:
        pass

    def poll(self) -> int:
        return self.returncode

    wait = poll


def run_worker_as(monkeypatch, work: Callable[..., None]) -> list[dict]:
    """Do ``work(command, **options)`` where the update starts its worker. Returns the options of each start."""
    starts: list[dict] = []

    def start(command, **options):
        starts.append(options)
        work(command, **options)
        return EndedWorker()

    monkeypatch.setattr(subprocess, 'Popen', start)
    return starts
