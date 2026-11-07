"""Check the installed launcher on this Python, with nothing set up.

The launcher is the one part of Daecore that runs on whichever Python a person has, so CI runs this on each
one it supports. Run it with the Python the wheel is installed under.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_IMPORT_ALONE = (
    "import sys, _daecore_entry\n"
    "assert not [name for name in sys.modules if name == 'daecore' or name.startswith('daecore.')]"
)


def _run(*command: str, home: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, timeout=120, check=False,
                          env={**os.environ, 'DAECORE_HOME': str(home)})


def main() -> int:
    version = importlib.metadata.version('daecore')
    requires = importlib.metadata.requires('daecore') or []
    assert [line.split(';')[0].strip() for line in requires if 'extra ==' not in line] == ['uv>=0.5'], requires
    done = subprocess.run([sys.executable, '-I', '-c', _IMPORT_ALONE], capture_output=True, text=True, check=False)
    assert done.returncode == 0, f'the launcher imported Daecore: {done.stderr}'

    entry = importlib.util.find_spec('_daecore_entry').origin
    handover = Path(entry).parent / 'daecore' / '_handover.py'
    for path in (Path(entry), handover):
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')

    command = Path(sys.executable).with_name('daecore.exe' if os.name == 'nt' else 'daecore')
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder) / 'home'
        answered = _run(str(command), '--version', home=home)
        assert answered.returncode == 0 and version in answered.stdout, answered
        refused = _run(str(command), 'status', home=home)
        assert refused.returncode == 1 and 'not set up' in refused.stderr, refused
        assert not home.exists(), 'a launcher with nothing set up created a home'
    print(f'launcher {version} works on Python {sys.version.split()[0]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
