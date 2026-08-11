"""The forget gate must stay reachable without opening the store.

``_maybe_autonomous_forget_sweep`` runs on EVERY CLI dispatch, and its whole
design is that a tiny journal read answers "is anything due?" before anything
expensive happens. That only holds if reaching the gate is cheap too: while
``daecore.memory.__init__`` used to re-export ``MemoryStore`` and
``daecore.memory.forget`` imported it at module level. Consulting the gate
therefore imported the SQLCipher backend, sqlite-vec and NumPy before it could
report that no work was due.

The store is no longer part of the package facade, and the forget module opens
it only when work is actually due. These tests pin the import boundary.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

# Watched because each is a distinct symptom: the store is the module that was
# imported, and the other two are what it drags in.
WATCHED = ('daecore.memory.store', 'sqlite_vec', 'numpy')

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
        timeout=180,
    )
    assert probe.returncode == 0, f'probe failed:\n{probe.stderr}'
    lines = dict(
        line.split('=', 1) for line in probe.stdout.splitlines() if '=' in line
    )
    return lines.get('LOADED', '<missing>'), lines.get('SENTINEL_OK', '<missing>')


@pytest.mark.parametrize(
    ('module', 'attribute'),
    [
        ('daecore.memory.forget', 'forget_watermark'),
        ('daecore.memory.schema', 'MemoryRecord'),
    ],
)
def test_module_import_does_not_open_the_store_stack(module, attribute):
    loaded, sentinel = _import_in_fresh_interpreter(module, attribute)
    assert sentinel == 'True', f'{module} did not expose {attribute}'
    # Empty means the probe reported `LOADED=` with nothing after it. The
    # `<missing>` default fails here rather than passing, so a probe that
    # never printed the line cannot be read as "loaded nothing".
    assert loaded == '', f'importing {module} pulled the store stack: {loaded}'


def test_the_gate_answers_without_opening_the_store(tmp_path, monkeypatch):
    """`forget_watermark` on an empty home: False, and no store was opened."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    from daecore.memory import forget

    opened = []
    monkeypatch.setattr(
        forget, '_open_store', lambda config: opened.append(config),
    )
    assert forget.forget_watermark(object()) is False
    assert forget.maybe_sweep_due(object()) == []
    assert opened == [], 'the gate opened the store to report no work'
