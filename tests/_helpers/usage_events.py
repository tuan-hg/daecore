"""Run the model worker and record the usage events ONNX Runtime writes meanwhile. Windows only.

A program of its own, because a process loads the library once and the recording has to begin before Python starts it.
The recording hears this process alone and needs no administrator rights.
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from xml.etree import ElementTree

CPU = 'CPUExecutionProvider'
PROVIDER = 'Microsoft.ML.ONNXRuntime'
_PROVIDER_ID = uuid.UUID('3a26b1ff-7484-7484-7484-15261f42614d').bytes_le
# EVENT_TRACE_PROPERTIES: the size of all, the provider, its clock and a flag, four buffer limits, the mode, and where
# the names of the file and the session begin behind it.
_PROPERTIES = struct.Struct('<I20x16s2I4II44x2I')
_NAME_BYTES = 1024
_PRIVATE_IN_PROCESS = 0x800 | 0x20000


class Recording:
    """A trace session of this process, written to ``file``."""

    def __init__(self, file: Path):
        self._file, self._session = file, ctypes.c_uint64()
        self._call('StartTraceW', ctypes.byref(self._session), 'daecore-test', self._properties())

    def listen(self) -> None:
        """Ask for the events. The library then turns them on, as it does for a trace session of Windows itself."""
        everything = ctypes.c_uint64(0)
        self._call('EnableTraceEx2', self._session, _PROVIDER_ID, 1, 5, everything, everything, 0, None)

    def stop(self) -> list[str]:
        """End the recording: the names of its events, in order."""
        self._call('ControlTraceW', self._session, None, self._properties(), 1)
        readable = self._file.with_suffix('.xml')
        subprocess.run(['tracerpt', str(self._file), '-o', str(readable), '-of', 'XML', '-y'],
                       check=True, capture_output=True, timeout=60)
        return [event.findtext('{*}RenderingInfo/{*}Task') for event in ElementTree.parse(readable).getroot()
                if event.find('{*}System/{*}Provider').get('Name') == PROVIDER]

    def _properties(self):
        size, file_at = _PROPERTIES.size + 2 * _NAME_BYTES, _PROPERTIES.size + _NAME_BYTES
        header = _PROPERTIES.pack(size, _PROVIDER_ID, 1, 0x20000, 64, 4, 16, 16, _PRIVATE_IN_PROCESS,
                                  file_at, _PROPERTIES.size)
        return ctypes.create_string_buffer(header.ljust(file_at, b'\0') + str(self._file).encode('utf-16-le'), size)

    @staticmethod
    def _call(function: str, *arguments) -> None:
        if code := getattr(ctypes.windll.advapi32, function)(*arguments):
            raise ctypes.WinError(code)


class _Service:
    """The service's end of the worker's connection. A trace session starts to listen before every message."""

    def __init__(self, recording: Recording, requests: list[dict]):
        self._recording, self._requests, self._turn = recording, requests, None

    def poll(self, _seconds) -> bool:
        return True

    def recv(self) -> dict:
        from daecore.inference.execution import MODEL_SCHEDULER

        self._recording.listen()
        if not self._requests:
            raise EOFError
        request = self._requests.pop(0)
        self._turn = MODEL_SCHEDULER.dispatch(provider=CPU, operation=request['operation'])
        return {'request_id': 1, 'session_id': 's', 'execution_provider': CPU, 'admission': None,
                'ticket': self._turn.__enter__().identity, **request}

    def send(self, answer: dict) -> None:
        if self._turn is not None:
            self._turn.__exit__(None, None, None)
        if not answer.get('ok', True):
            raise RuntimeError(answer)

    def close(self) -> None:
        """Nothing to close: both ends are in this process."""


def _worker_events(file: Path, model: str, feeds: dict) -> list[str]:
    """What the library records while the worker opens a model, runs it twice and ends with the model still open."""
    from daecore.inference.sessions import worker_process

    recording = Recording(file)
    run = {'operation': 'run_session', 'output_names': None, 'feeds': feeds, 'final_batch': True}
    worker_process.serve(_Service(recording, [
        {'operation': 'create_session', 'model_path': model, 'providers': [CPU],
         'options': {'disable_cpu_fallback': False, 'intra_op_threads': 1}, 'geometry': None},
        dict(run), dict(run),
    ]))
    return recording.stop()


def _untouched_events(file: Path, model: str, feeds: dict) -> list[str]:
    """What it records for the same work when nothing turns the events off."""
    import onnxruntime

    recording = Recording(file)
    recording.listen()
    session = onnxruntime.InferenceSession(model, providers=[CPU])
    session.run(None, feeds)
    del session
    return recording.stop()


def main(model: str, folder: str) -> None:
    import numpy as np

    # The library announces its events when its file is loaded, and records the first ones when Python then starts it.
    package = Path(importlib.util.find_spec('onnxruntime').origin).parent
    ctypes.WinDLL(str(package / 'capi' / 'onnxruntime_pybind11_state.pyd'))
    feeds = {'input': np.ones(1, dtype=np.float32)}
    print(json.dumps({
        'worker': _worker_events(Path(folder, 'worker.etl'), model, feeds),
        'untouched': _untouched_events(Path(folder, 'untouched.etl'), model, feeds),
    }))


if __name__ == '__main__':
    main(*sys.argv[1:])
