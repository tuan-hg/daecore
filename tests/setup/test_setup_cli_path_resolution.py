"""Stable CLI executable resolution across pipx and managed runtimes."""

import json
import os

import pytest

from daecore.setup import render as render_mod
from tests.setup._rendering import interpreter_layout

pytestmark = pytest.mark.usefixtures('host_configuration_authority', 'relay_renderer')


class DaecoreCliPathResolutionTests:
    @pytest.mark.skipif(os.name != 'nt', reason='the Windows pipx layout: the command path of a seed follows the running system')
    def test_daecore_cli_canonicalises_a_path_shim_to_the_seed_script(
        self, monkeypatch, tmp_path,
    ):
        """Contexts the stub never launched (the daemon, source checkouts)
        lack `DAECORE_SEED_VENV`. They must still land on the SAME spelling
        as stub-launched renders -- the seed venv's script, derived from the
        pipx layout beside the `daecore` PATH shim -- or every cross-context
        refresh would flip the baked value back and forth forever."""
        interpreter_layout(monkeypatch, tmp_path, platform='win32')
        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        # PIPX_HOME absent: this exercises the layout INFERENCE, which is
        # what the default pipx layout (bin beside venvs) relies on.
        monkeypatch.delenv('PIPX_HOME', raising=False)
        pipx_home = tmp_path / 'pipx'
        shim = pipx_home / 'bin' / 'daecore.exe'
        shim.parent.mkdir(parents=True)
        shim.write_text('', encoding='utf-8')
        seed_script = pipx_home / 'venvs' / 'daecore' / 'Scripts' / 'daecore.exe'
        seed_script.parent.mkdir(parents=True)
        seed_script.write_text('', encoding='utf-8')
        (seed_script.parent.parent / 'pipx_metadata.json').write_text(json.dumps({
            'main_package': {'apps': ['daecore']},
        }))
        shim.write_text(f'#!{seed_script.parent / "python.exe"}\nfrom _daecore_entry import main\n')
        monkeypatch.setattr(render_mod, 'find_executable', lambda _name: str(shim))

        assert render_mod.build_render_params(daecore_version='test').daecore_command == str(seed_script)

    def test_daecore_cli_uses_the_shim_itself_without_a_pipx_layout(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        monkeypatch.delenv('PIPX_HOME', raising=False)
        shim = tmp_path / 'tools' / 'daecore.exe'
        shim.parent.mkdir(parents=True)
        shim.write_text('', encoding='utf-8')
        monkeypatch.setattr(render_mod, 'find_executable', lambda _name: str(shim))

        assert render_mod.build_render_params(daecore_version='test').daecore_command == str(shim)

    @pytest.mark.skipif(os.name != 'nt', reason='the Windows pipx layout: the command path of a seed follows the running system')
    def test_daecore_cli_agrees_across_contexts_on_a_split_pipx_layout(
        self, monkeypatch, tmp_path,
    ):
        """`PIPX_BIN_DIR` is independent of `PIPX_HOME` — pipx's own Windows
        default puts the shim in `~/.local/bin` while the venvs live
        elsewhere. Inferring the seed venv as the shim's grandparent names a
        directory that does not exist there, so a stub-launched render baked
        the seed script while a daemon-side render baked the shim, and every
        alternating refresh rewrote the file.
        """
        interpreter_layout(monkeypatch, tmp_path, platform='win32')
        pipx_home = tmp_path / 'pipx'
        seed_script = pipx_home / 'venvs' / 'daecore' / 'Scripts' / 'daecore.exe'
        seed_script.parent.mkdir(parents=True)
        seed_script.write_text('', encoding='utf-8')
        shim = tmp_path / 'local' / 'bin' / 'daecore.exe'   # NOT beside venvs
        shim.parent.mkdir(parents=True)
        shim.write_text('', encoding='utf-8')
        monkeypatch.setenv('PIPX_HOME', str(pipx_home))
        (seed_script.parent.parent / 'pipx_metadata.json').write_text(json.dumps({
            'main_package': {'apps': ['daecore']},
        }))
        shim.write_text(f'#!{seed_script.parent / "python.exe"}\nfrom _daecore_entry import main\n')
        monkeypatch.setattr(render_mod, 'find_executable', lambda _name: str(shim))

        monkeypatch.setenv('DAECORE_SEED_VENV', str(pipx_home / 'venvs' / 'daecore'))
        stub_launched = render_mod.build_render_params(daecore_version='test').daecore_command

        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        daemon_side = render_mod.build_render_params(daecore_version='test').daecore_command

        assert stub_launched == daemon_side == str(seed_script)

    def test_daecore_cli_never_bakes_a_managed_runtime_path(
        self, monkeypatch, tmp_path,
    ):
        """A daemon-side render (no seed breadcrumb) whose interpreter AND
        PATH hit both live under `runtime/` must bake nothing versioned:
        the bare name resolves through PATH at hook runtime instead."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        runtime_scripts = (
            tmp_path / 'dhome' / 'runtime' / 'daecore-0.2.0+srcabc' / 'Scripts'
        )
        runtime_scripts.mkdir(parents=True)
        runtime_exe = runtime_scripts / 'daecore.exe'
        runtime_exe.write_text('', encoding='utf-8')
        (runtime_scripts.parent / 'pyvenv.cfg').write_text(
            f'home = {render_mod.sys.base_prefix}\n', encoding='utf-8',
        )
        monkeypatch.setattr(render_mod, 'find_executable', lambda _name: str(runtime_exe))
        monkeypatch.setattr(
            render_mod.sys, 'executable', str(runtime_scripts / 'python.exe'),
        )

        command = render_mod.build_render_params(daecore_version='test').daecore_command

        assert command == 'daecore'
