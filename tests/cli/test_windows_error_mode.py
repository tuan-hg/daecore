"""Windows startup policy precedes native work and is inherited by children."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != 'nt', reason='Windows error-mode inheritance')
@pytest.mark.parametrize('entry', ['package', 'relay', 'stub'])
def test_entry_sets_error_mode_before_starting_children(entry):
    source = Path(__file__).resolve().parents[2] / 'src'
    probe = "import ctypes; k=ctypes.WinDLL('kernel32'); print(k.GetErrorMode())"
    bootstrap = f'''
import ctypes, importlib.util, subprocess, sys
sys.path.insert(0, {str(source)!r})
kernel = ctypes.WinDLL('kernel32')
kernel.SetErrorMode(0)
if {entry!r} == 'package':
    import daecore
else:
    file = {str(source)!r} + ('/daecore/relay.py' if {entry!r} == 'relay' else '/_daecore_entry.py')
    spec = importlib.util.spec_from_file_location('standalone', file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
print(kernel.GetErrorMode())
child = subprocess.run([sys.executable, '-I', '-c', {probe!r}], capture_output=True, text=True,
                       check=True, creationflags=subprocess.CREATE_NO_WINDOW)
print(child.stdout.strip())
'''
    result = subprocess.run(
        [sys.executable, '-I', '-c', bootstrap], capture_output=True, text=True, timeout=15,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 2
    assert all(int(value) & 0x8003 == 0x8003 for value in result.stdout.splitlines())
