"""The packaged stand-ins for cuFFT and cuRAND are the reviewed builds, and they refuse every call."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import build_cuda_stand_ins as stand_ins
import pytest

from daecore.inference import search_graph
from daecore.subprocesses import no_window_kwargs

# The names the CUDA provider asks the system for, and the packaged files.
ASKED_FOR = {
    'win32': {'cufft64_11.dll': 'cufft64_11.dll'},
    'linux': {'libcufft.so.11': 'libcufft.so', 'libcurand.so.10': 'libcurand.so'},
}
SCRIPT = """
import ctypes, json, sys
wanted = json.loads(sys.argv[1])
held = [ctypes.CDLL(path) for path in wanted.values()]
cufft, *_others = [ctypes.CDLL(name) for name in wanted]
print(json.dumps([getattr(cufft, name)() for name in sys.argv[2:]]))
"""


def test_the_packaged_libraries_are_the_reviewed_builds():
    packaged = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in stand_ins.PACKAGE.iterdir()}
    assert packaged == {**stand_ins.DIGESTS, search_graph.GRAPH.name: search_graph.GRAPH_SHA256}


@pytest.mark.skipif(sys.platform not in ASKED_FOR, reason='no CUDA on this platform')
def test_a_loaded_stand_in_is_found_by_name_and_only_refuses():
    wanted = {name: str(stand_ins.PACKAGE / file) for name, file in ASKED_FOR[sys.platform].items()}
    done = subprocess.run([sys.executable, '-c', SCRIPT, json.dumps(wanted), *stand_ins.FUNCTIONS], check=True,
                          capture_output=True, text=True, timeout=60, **no_window_kwargs())
    assert json.loads(done.stdout) == [stand_ins.NOT_IMPLEMENTED] * 5
