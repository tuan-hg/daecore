"""Host commands must survive retirement of any one app environment."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from tests._helpers.handoffs import capture_handoffs
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import runtime  # noqa: E402
from daecore.setup import render as render_mod  # noqa: E402
from tests.setup._rendering import interpreter_layout  # noqa: E402


class RendererEmitsStablePathTests:
    """The renderer must never bake a versioned-runtime path into host configs."""

    def test_connection_uses_the_permanent_path(self, relay_renderer):
        params = render_mod.build_render_params(daecore_version='test')
        assert (params.mcp_command, *json.loads(params.mcp_json_args)) == runtime.native_relay_command()
        assert 'runtime' not in Path(params.mcp_command).parts
        assert Path(params.mcp_command) != relay_renderer

    def test_daecore_cli_prefers_seed_venv_under_a_versioned_runtime(self, monkeypatch, tmp_path):
        """`DAECORE_CLI` must not bake the versioned runtime's own console
        script either -- it too dangles once that runtime is GC'd. When the
        pipx entry stub's re-exec has set `DAECORE_SEED_VENV`, its metadata
        and console wrapper must prove the seed -- see
        `_daecore_entry.py`), the seed's own script -- which re-resolves
        `runtime/current` on every future invocation -- must win over the
        plain venv-relative lookup."""
        interpreter = interpreter_layout(monkeypatch, tmp_path)
        home = tmp_path / 'home'
        monkeypatch.setenv('DAECORE_HOME', str(home))
        managed = make_runtime_target(home)
        seed_venv = tmp_path / 'pipx' / 'venvs' / 'daecore'
        seed_scripts = seed_venv / ('Scripts' if os.name == 'nt' else 'bin')
        seed_scripts.mkdir(parents=True)
        name = 'daecore.exe' if os.name == 'nt' else 'daecore'
        seed_daecore = seed_scripts / name
        seed_daecore.write_bytes(f'#!{seed_scripts / "python"}\nfrom _daecore_entry import main\n'.encode())
        (seed_venv / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        executable = managed / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        monkeypatch.setattr(sys, 'executable', str(executable))
        interpreter.executable = str(executable)
        interpreter.prefix = str(managed)
        monkeypatch.setenv('DAECORE_SEED_VENV', str(seed_venv))
        capture_handoffs(monkeypatch)
        versioned = executable.with_name(name)
        assert versioned.is_file() and versioned != seed_daecore

        command = render_mod.build_render_params(daecore_version='test').daecore_command

        assert command == str(seed_daecore)
        assert 'runtime' not in Path(command).parts

    def test_daecore_cli_falls_back_without_seed_venv(self, monkeypatch, tmp_path, relay_renderer):
        """No `DAECORE_SEED_VENV` (before first managed update; dev/editable
        runs) -- the existing venv-relative behavior is unchanged."""
        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        monkeypatch.setattr(render_mod, 'find_executable', lambda _name: None)
        name = 'daecore.exe' if render_mod.sys.platform == 'win32' else 'daecore'
        fallback = Path(render_mod.sys.executable).with_name(name)
        fallback.touch()

        assert render_mod.build_render_params(daecore_version='test').daecore_command == str(fallback)


class AtomicCopyTests:
    """The copy primitive custody publishes through never leaves a partial
    file: a failed copy preserves the destination and its descriptor and
    temp file are cleaned up."""

    def test_atomic_copy_allocation_failure_returns_false_and_preserves_dest(
        self, monkeypatch, tmp_path,
    ):
        from daecore._atomic_file import atomic_copy_file

        source = tmp_path / 'source.py'
        dest = tmp_path / 'relay.py'
        source.write_bytes(b'new bytes')
        dest.write_bytes(b'known bytes')

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.operation_files import publication
        create = publication.open_private

        def fail_allocation(path, *args, **kwargs):
            if path.name.startswith('atomic-file-'):
                raise OSError('quota exhausted')
            return create(path, *args, **kwargs)

        monkeypatch.setattr(publication, 'open_private', fail_allocation)

        assert atomic_copy_file(source, dest) is False
        assert dest.read_bytes() == b'known bytes'

    def test_atomic_copy_fdopen_failure_closes_fd_and_removes_temp(
        self, monkeypatch, tmp_path,
    ):
        from daecore._atomic_file import atomic_copy_file

        source = tmp_path / 'source.py'
        dest = tmp_path / 'relay.py'
        source.write_bytes(b'new bytes')
        dest.write_bytes(b'known bytes')
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.operation_files import publication
        real_open = publication.open_private
        real_fdopen = os.fdopen
        real_close = os.close
        captured = {}
        closed = []

        def capture_open(path, *args, **kwargs):
            fd = real_open(path, *args, **kwargs)
            if Path(path).name.startswith('atomic-file-'):
                captured.update(fd=fd, name=path, active=True)
            return fd

        def fail_fdopen(fd, *args, **kwargs):
            if captured.get('active') and fd == captured['fd']:
                raise OSError('fdopen failed')
            return real_fdopen(fd, *args, **kwargs)

        def _track_close(fd):
            if captured.get('active') and fd == captured['fd']:
                closed.append(fd)
                captured['active'] = False
            real_close(fd)

        monkeypatch.setattr(publication, 'open_private', capture_open)
        monkeypatch.setattr(os, 'fdopen', fail_fdopen)
        monkeypatch.setattr(os, 'close', _track_close)

        assert atomic_copy_file(source, dest) is False
        assert closed == [captured['fd']]
        with pytest.raises(OSError):
            os.fstat(captured['fd'])

        assert dest.read_bytes() == b'known bytes'
        assert not Path(captured['name']).exists()
