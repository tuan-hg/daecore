"""The forget watermark stays reachable without opening the store.

Daemon boot and MCP entry consult the watermark before opening the canonical
store, so reaching the gate must stay cheap: importing the forget module loads
neither the store nor NumPy, and the module opens the store only when work is
due.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'src'

# The store is the module that must stay unloaded; NumPy is what it drags in.
WATCHED = ('daecore.memory.store', 'numpy')

_PROBE = """
import sys
import {module}
print('LOADED=' + ','.join(sorted(
    name for name in {watched!r} if name in sys.modules)))
print('SENTINEL_OK=' + str(hasattr({module}, {attribute!r})))
"""


def _import_in_fresh_interpreter(module: str, attribute: str) -> tuple[str, str]:
    """Import `module` cold and report which watched modules it pulled.

    A subprocess, not an in-process assertion: pytest has already imported the
    store by the time this file runs, so only a fresh interpreter can answer
    the question. ``attribute`` is read back as proof the import really
    happened rather than failing in a way that loads nothing.
    """
    probe = subprocess.run(
        [
            sys.executable,
            '-c',
            _PROBE.format(module=module, watched=WATCHED, attribute=attribute),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, 'PYTHONPATH': str(SRC)},
        timeout=180,
    )
    assert probe.returncode == 0, f'probe failed:\n{probe.stderr}'
    lines = dict(
        line.split('=', 1) for line in probe.stdout.splitlines() if '=' in line
    )
    return lines.get('LOADED', '<missing>'), lines.get('SENTINEL_OK', '<missing>')


def test_importing_forget_does_not_open_the_store_stack():
    loaded, sentinel = _import_in_fresh_interpreter('daecore.memory.forget', 'forget_watermark')
    assert sentinel == 'True', 'the forget module did not expose forget_watermark'
    # Empty means the probe reported `LOADED=` with nothing after it. The
    # `<missing>` default fails here rather than passing, so a probe that
    # never printed the line cannot be read as "loaded nothing".
    assert loaded == '', f'importing the forget module pulled the store stack: {loaded}'


def test_the_gate_answers_without_opening_the_store(tmp_path, monkeypatch):
    """`forget_watermark` on an empty home: False, and no store was opened."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    from daecore.memory import forget

    opened = []
    monkeypatch.setattr(
        'daecore.memory.store.MemoryStore', lambda config: opened.append(config),
    )
    assert forget.forget_watermark(object()) is False
    assert forget.maybe_sweep_due(object()) == []
    assert opened == [], 'the gate opened the store to report no work'
