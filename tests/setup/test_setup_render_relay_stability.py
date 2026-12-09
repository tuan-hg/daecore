"""Stable relay-path coverage — the MCP relay script must survive runtime GC.

Host MCP configs (Codex/Claude/Cursor) used to render the relay-script arg
INTO the versioned side-by-side runtime dir (e.g.
``runtime/daecore-0.1.0+src82df21a3/.../daecore/relay.py``). The
side-by-side updater keeps only 2 runtimes (current + rollback) and GCs older
ones, so after two version flips a host wired against a since-swept runtime
dangles ("cannot connect to Daecore MCP server"). The fix: host configs point
at the STABLE, version-independent ``daecore.paths.relay_script_path()``
(``<home>/relay/mcp_relay.py``), which runtime custody publishes for
``daecore setup`` and before every runtime flip.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from tests._helpers.handoffs import capture_handoffs
from tests._helpers.runtime_targets import make_runtime_target
from tests._helpers.setup import run_host_setup

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import runtime  # noqa: E402
from daecore.paths import relay_script_path  # noqa: E402
from daecore.setup import render as render_mod  # noqa: E402
from tests.setup._rendering import interpreter_layout  # noqa: E402


class RendererEmitsStablePathTests:
    """The renderer must never bake a versioned-runtime path into host configs."""

    def test_mcp_invocation_arg_is_the_stable_relay_path(self, monkeypatch, tmp_path, relay_renderer):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        # Mirrors the exact shape reported live: a versioned, keep-2-GC-able
        # runtime dir with a `+src<hash>` local-tree disambiguator.
        versioned_relay = str(
            tmp_path / 'runtime' / 'daecore-0.1.0+src82df21a3' / 'Lib'
            / 'site-packages' / 'daecore' / 'relay.py'
        )
        monkeypatch.setattr(runtime, 'selected_relay_source', lambda: Path(versioned_relay))

        params = render_mod.build_render_params(daecore_version='test')
        args = json.loads(params.mcp_json_args)

        assert args == [str(relay_script_path())]
        rendered_arg = args[0].replace('\\', '/')
        assert 'runtime/daecore-' not in rendered_arg
        assert '+src' not in rendered_arg

    @pytest.mark.ci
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


class SetupCliProvisionsStableRelayEndToEndTests:
    """A real `daecore setup` run provisions the stable relay copy."""

    def _wire_fake_home(self, monkeypatch, tmp_path):
        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        dhome = tmp_path / 'dhome'
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(dhome))
        monkeypatch.chdir(tmp_path)

    def test_setup_run_leaves_the_stable_relay_copy_on_disk(self, monkeypatch, tmp_path):
        from daecore.relay_support import spawn_broker

        self._wire_fake_home(monkeypatch, tmp_path)

        rc = run_host_setup(['--host', 'codex', '--yes'])

        assert rc == 0
        stable = relay_script_path()
        assert stable.is_file(), 'daecore setup must provision the stable relay copy'
        assert stable.read_bytes() == spawn_broker.relay_artifact_path().read_bytes()

    def test_check_does_not_provision_the_stable_relay_copy(self, monkeypatch, tmp_path):

        self._wire_fake_home(monkeypatch, tmp_path)

        rc = run_host_setup(['--host', 'codex', '--check'])

        assert rc == 1
        assert not relay_script_path().exists()


class SetupCliFailsWhenRelayProvisioningFailsTests:
    """A failed relay provisioning must not let a relay-referencing MCP host's
    config land on disk pointing at a file that isn't there -- the run must
    fail rather than warn-and-continue (the prior behavior this guards)."""

    def _wire_fake_home(self, monkeypatch, tmp_path) -> Path:
        fake_home = tmp_path / '_home'
        fake_home.mkdir()
        codex_home = fake_home / '.codex'
        codex_home.mkdir()
        dhome = tmp_path / 'dhome'
        monkeypatch.setenv('CODEX_HOME', str(codex_home))
        monkeypatch.setenv('COPILOT_HOME', str(fake_home / '.copilot'))
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(dhome))
        monkeypatch.chdir(tmp_path)
        return codex_home

    def test_provision_failure_with_codex_enabled_fails_the_run(self, monkeypatch, tmp_path, capsys):

        codex_home = self._wire_fake_home(monkeypatch, tmp_path)
        interpreter_layout(monkeypatch, tmp_path)
        from daecore.daemon import runtime

        def _refuse(**_kw):
            raise runtime.RuntimeCustodyError('publication refused for the test')

        monkeypatch.setattr(runtime, 'publish_selected_relay', _refuse)

        rc = run_host_setup(['--host', 'codex', '--yes'])

        assert rc != 0
        codex_config = codex_home / 'config.toml'
        assert not codex_config.exists(), (
            'a codex config that would reference a missing relay must never be written'
        )
        captured = capsys.readouterr()
        assert not (codex_home / 'hooks.json').exists()
        assert '3 files not written' in captured.out  # MCP registration and both rendered connection references.
        for root in ('.agents', '.claude'):
            assert not (Path.home() / root / 'skills/daecore-management/references/connect-any-host.md').exists()

    def test_provision_success_with_codex_enabled_still_writes(self, monkeypatch, tmp_path):
        """Control case: with provisioning left to succeed for real, the same
        host writes normally -- proves the failure above comes from the relay
        guard, not from some other side effect of forcing the relay branch."""

        codex_home = self._wire_fake_home(monkeypatch, tmp_path)
        interpreter_layout(monkeypatch, tmp_path)

        rc = run_host_setup(['--host', 'codex', '--yes'])

        assert rc == 0
        assert (codex_home / 'config.toml').exists()
        assert relay_script_path().is_file()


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
        from daecore import operation_files
        create = operation_files.open_private

        def fail_allocation(path, *args, **kwargs):
            if path.name.startswith('atomic-file-'):
                raise OSError('quota exhausted')
            return create(path, *args, **kwargs)

        monkeypatch.setattr(operation_files, 'open_private', fail_allocation)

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
        from daecore import operation_files
        real_open = operation_files.open_private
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

        monkeypatch.setattr(operation_files, 'open_private', capture_open)
        monkeypatch.setattr(os, 'fdopen', fail_fdopen)
        monkeypatch.setattr(os, 'close', _track_close)

        assert atomic_copy_file(source, dest) is False
        assert closed == [captured['fd']]
        with pytest.raises(OSError):
            os.fstat(captured['fd'])

        assert dest.read_bytes() == b'known bytes'
        assert not Path(captured['name']).exists()
