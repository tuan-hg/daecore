"""Child isolation preserves explicit code and interpreter selection."""
import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from daecore.subprocesses import python_command, python_module_command


def test_current_child_uses_loaded_package_with_ambient_search_removed(tmp_path, monkeypatch):
    import daecore

    marker = tmp_path / 'imported'
    (tmp_path / 'sitecustomize.py').write_text(f'open({str(marker)!r}, "w").close()\n')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    monkeypatch.setenv('PYTHONHOME', str(tmp_path / 'invalid-python-home'))
    script = ('import daecore, json, sys; '
              'print(json.dumps([daecore.__file__, sys.prefix, sys.argv[1:]]))')
    result = subprocess.run([*python_command(script), 'space and café', '--option'], cwd=tmp_path,
                            capture_output=True, text=True, check=True, timeout=15)
    package, prefix, arguments = json.loads(result.stdout)
    assert Path(package) == Path(daecore.__file__)
    assert prefix == sys.prefix
    assert arguments == ['space and café', '--option']
    assert not marker.exists()


def test_importing_the_package_caps_numpy_threads_before_numpy_loads(tmp_path, monkeypatch):
    script = ('import os, sys, daecore; '
              'print(os.environ["OPENBLAS_NUM_THREADS"], "numpy" in sys.modules)')

    def child():
        return subprocess.run(python_command(script), cwd=tmp_path, capture_output=True, text=True,
                              check=True, timeout=15).stdout.split()

    monkeypatch.delenv('OPENBLAS_NUM_THREADS', raising=False)
    assert child() == ['1', 'False']
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '6')
    assert child() == ['6', 'False']


@pytest.mark.parametrize('chosen', [None, '0'])
def test_the_package_turns_off_onnx_runtimes_usage_reports_for_every_process_it_starts(tmp_path, monkeypatch, chosen):
    # The privacy page says that they are off, so a value from the user's own environment does not count.
    monkeypatch.delenv('ORT_DISABLE_TELEMETRY', raising=False)
    if chosen is not None:
        monkeypatch.setenv('ORT_DISABLE_TELEMETRY', chosen)
    script = ('import os, subprocess, sys, daecore; from daecore.relay_support.environment import child_environment; '
              'subprocess.run([sys.executable, "-I", "-c", "import os; print(os.environ[\'ORT_DISABLE_TELEMETRY\'])"], '
              'env=child_environment(), check=True)')
    result = subprocess.run(python_command(script), cwd=tmp_path, capture_output=True, text=True, check=True, timeout=15)
    assert result.stdout.split() == ['1']


def test_different_venv_uses_its_own_package_even_when_the_base_is_shared(tmp_path):
    root = tmp_path / 'runtime'
    venv.EnvBuilder(with_pip=False).create(root)
    python = str(root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    result = subprocess.run([python, '-I', '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
                            capture_output=True, text=True, check=True, timeout=15)
    package = Path(result.stdout.strip()) / 'daecore'
    package.mkdir()
    (package / '__init__.py').touch()
    (package / '__main__.py').write_text('import sys; print("selected runtime"); print(sys.argv[1])\n')
    result = subprocess.run(python_module_command('daecore', 'argument', python=python), cwd=tmp_path,
                            capture_output=True, text=True, check=True, timeout=15)
    assert result.stdout.splitlines() == ['selected runtime', 'argument']
