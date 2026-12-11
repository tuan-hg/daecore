"""Own native probe processes through success, cancellation and confirmed exit."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from textwrap import indent

from daecore import runtime_use
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs, python_command

PROBE_TIMEOUT_SECONDS = 120.0
_OUTPUT_LIMIT = 64 * 1024
_TERMINAL_ESCAPE = re.compile(r'\x1b\[[0-9;?]*[ -/]*[@-~]')
_UTF16_RUN = re.compile(rb'(?:[^\x00]\x00){2,}')


def _readable(raw: bytes) -> str:
    """A probe stream as plain text.

    On Windows ONNX Runtime writes its log as UTF-16LE in terminal colours, between Python's own UTF-8
    lines: each run of NUL-interleaved bytes reads as UTF-16LE, the rest as UTF-8, and colour codes go.
    """
    parts, end = [], 0
    for run in _UTF16_RUN.finditer(raw):
        parts += [raw[end:run.start()].decode('utf-8', errors='replace'),
                  run.group().decode('utf-16-le', errors='replace')]
        end = run.end()
    parts.append(raw[end:].decode('utf-8', errors='replace'))
    return _TERMINAL_ESCAPE.sub('', ''.join(parts).replace('\x00', ''))


def run_python_probe(script: str, *, arguments=(), python: str | None = None,
                     timeout: float | None = None):
    """Bound execution and output readback; retain custody until confirmed exit.

    Cleanup retries OS termination failures rather than returning a live child.

    A Windows venv redirector is not the native process. Bypass it while
    preserving its environment so kill and wait address the actual owner.
    """
    executable = Path(python or sys.executable)
    env = child_environment()
    env.pop('__PYVENV_LAUNCHER__', None)
    env['PYTHONIOENCODING'] = 'utf-8'  # matches the diagnostic decoder below
    if os.name == 'nt':
        from daecore.relay_support.runtime_selection import venv_base_python

        base = venv_base_python(executable.parent.parent)
        if base is not None:
            env['__PYVENV_LAUNCHER__'] = str(executable)
            executable = base
        elif executable.parent.name.casefold() == 'scripts':
            raise OSError('probe interpreter has no verified venv base')
    from daecore.inference.memory_budget import gpu_reserve_mb

    wrapped = (
        'import json\n'
        'from daecore.inference.memory_budget import pin_gpu_reserve_mb\n'
        f'pin_gpu_reserve_mb({gpu_reserve_mb()!r})\n'
        'from daecore._exclusive_lock import ExecutionQueueLockError\n'
        'from daecore.inference.failures import AcceleratorError\n'
        'try:\n' + indent(script, '    ') + '\n'
        'except AcceleratorError as exc:\n'
        '    print(json.dumps({"accelerator_error": exc.to_payload()}))\n'
        '    raise SystemExit(1) from None\n'
        'except ExecutionQueueLockError as exc:\n'
        '    print(json.dumps({"queue_fault": exc.to_payload()}))\n'
        '    raise SystemExit(1) from None\n'
    )
    command = [*python_command(wrapped, python=python), *arguments]
    command[0] = str(executable)  # Windows base bypass retains the selected venv.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        process = runtime_use.runtime_popen(command, stdin=subprocess.DEVNULL, stdout=stdout,
                                   stderr=stderr, env=env, **no_window_kwargs())
        try:
            process.wait(timeout=PROBE_TIMEOUT_SECONDS if timeout is None else timeout)
        except BaseException as failure:
            cleanup_fault = None
            cancellation = failure if isinstance(failure, KeyboardInterrupt | SystemExit) else None
            notified = False
            while True:
                try:
                    if cleanup_fault is not None:
                        if not notified:
                            notified = True
                            try:
                                print('Waiting for the native probe to stop.', file=sys.stderr, flush=True)
                            except OSError:
                                pass  # A broken display cannot release a live child.
                        time.sleep(0.05)
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=5.0)
                    break
                except BaseException as cleanup:  # noqa: BLE001 - keep custody until exit, including repeated Ctrl-C
                    if cleanup_fault is None:
                        cleanup_fault = cleanup
                    if isinstance(cleanup, KeyboardInterrupt | SystemExit):
                        cancellation = cleanup
            if cancellation is not None and cancellation is not failure:
                raise cancellation from failure
            raise failure from cleanup_fault
        output = []
        for stream in (stdout, stderr):
            size = stream.seek(0, os.SEEK_END)
            if size > _OUTPUT_LIMIT and stream is stdout:
                raise RuntimeError('native probe output exceeded its diagnostic limit')
            # A long log keeps its end, where a failure names its cause.
            stream.seek(max(0, size - _OUTPUT_LIMIT))
            output.append(_readable(stream.read(_OUTPUT_LIMIT)))
        if process.returncode == 1:
            try:
                payload = json.loads(output[0])
            except ValueError:
                payload = None
            if isinstance(payload, dict) and set(payload) == {'accelerator_error'}:
                from daecore.inference.failures import AcceleratorError

                try:
                    fault = AcceleratorError.from_payload(payload['accelerator_error'])
                except ValueError:
                    raise RuntimeError('native probe returned an unknown accelerator error or invalid evidence') from None
                raise fault
            if isinstance(payload, dict) and set(payload) == {'queue_fault'}:
                from daecore._exclusive_lock import ExecutionQueueLockError

                try:
                    fault = ExecutionQueueLockError.from_payload(payload['queue_fault'])
                except ValueError:
                    raise RuntimeError('native probe returned an invalid queue fault') from None
                raise fault
        return subprocess.CompletedProcess(command, process.returncode, *output)
