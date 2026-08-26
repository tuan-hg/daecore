"""Stable relay-path coverage — the MCP relay script must survive runtime GC.

Host MCP configs (Codex/Claude/Cursor) used to render the relay-script arg
INTO the versioned side-by-side runtime dir (e.g.
``runtime/daecore-0.1.0+src82df21a3/.../daecore/scripts/mcp_relay.py``). The
side-by-side updater keeps only 2 runtimes (current + rollback) and GCs older
ones, so after two version flips a host wired against a since-swept runtime
dangles ("cannot connect to Daecore MCP server"). The fix: host configs point
at the STABLE, version-independent ``daecore.paths.relay_script_path()``
(``<home>/relay/mcp_relay.py``), which ``daecore setup`` provisions and
``daecore update`` refreshes after every flip.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.paths import relay_script_path  # noqa: E402
from daecore.setup import render as render_mod  # noqa: E402


class RendererEmitsStablePathTests:
    """The renderer must never bake a versioned-runtime path into host configs."""

    def test_mcp_invocation_arg_is_the_stable_relay_path(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        base_python = (tmp_path / 'base-python.exe').as_posix()
        # Mirrors the exact shape reported live: a versioned, keep-2-GC-able
        # runtime dir with a `+src<hash>` local-tree disambiguator.
        versioned_relay = str(
            tmp_path / 'runtime' / 'daecore-0.1.0+src82df21a3' / 'Lib'
            / 'site-packages' / 'daecore' / 'scripts' / 'mcp_relay.py'
        )
        monkeypatch.setattr(render_mod, '_base_python_executable', lambda: base_python)
        monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: versioned_relay)

        _command, args = render_mod._mcp_invocation('ignored')

        assert args == [str(relay_script_path())]
        rendered_arg = args[0].replace('\\', '/')
        assert 'runtime/daecore-' not in rendered_arg
        assert '+src' not in rendered_arg

    def test_daecore_cli_prefers_seed_venv_under_a_versioned_runtime(self, monkeypatch, tmp_path):
        """`DAECORE_CLI` must not bake the versioned runtime's own console
        script either -- it too dangles once that runtime is GC'd. When the
        pipx entry stub's re-exec has set `DAECORE_SEED_VENV` (proof this
        process IS running under a versioned, GC-able runtime -- see
        `_daecore_entry.py`), the seed's own script -- which re-resolves
        `runtime/current` on every future invocation -- must win over the
        plain venv-relative lookup."""
        monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
        seed_venv = tmp_path / 'pipx' / 'venvs' / 'daecore'
        seed_scripts = seed_venv / 'Scripts'
        seed_scripts.mkdir(parents=True)
        seed_daecore = seed_scripts / 'daecore.exe'
        seed_daecore.write_text('', encoding='utf-8')
        monkeypatch.setenv('DAECORE_SEED_VENV', str(seed_venv))
        # The plain venv-relative resolver must NOT win once a seed is known --
        # stub it to the versioned runtime's own script to prove the seed wins.
        monkeypatch.setattr(
            render_mod, '_console_script',
            lambda name: str(tmp_path / 'runtime' / 'daecore-0.2.0' / 'Scripts' / f'{name}.exe'),
        )

        command = render_mod._daecore_cli_command()

        assert command == str(seed_daecore)
        assert 'runtime' not in Path(command).parts

    def test_daecore_cli_falls_back_without_seed_venv(self, monkeypatch, tmp_path):
        """No `DAECORE_SEED_VENV` (before first managed update; dev/editable
        runs) -- the existing venv-relative behavior is unchanged."""
        monkeypatch.delenv('DAECORE_SEED_VENV', raising=False)
        monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
        fallback = (tmp_path / 'daecore.exe').as_posix()
        monkeypatch.setattr(
            render_mod, '_console_script',
            lambda name: fallback if name == 'daecore' else None,
        )

        assert render_mod._daecore_cli_command() == fallback


class SetupProvisionsStableRelayTests:
    """The setup-provisioning function writes the stable relay copy."""

    def test_provision_stable_relay_copies_source_bytes(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        from daecore.setup.execute import provision_stable_relay

        fake_source = tmp_path / 'runtime-src' / 'mcp_relay.py'
        fake_source.parent.mkdir(parents=True)
        fake_source.write_bytes(b'# stdlib-only relay body\n')

        dest = provision_stable_relay(source=fake_source)

        assert dest == relay_script_path()
        assert dest.is_file()
        assert dest.read_bytes() == fake_source.read_bytes()

    def test_provision_stable_relay_default_source_is_the_real_installed_relay(
        self, monkeypatch, tmp_path,
    ):
        """With no explicit `source`, the function imports the CURRENTLY
        active `daecore.scripts.mcp_relay` and copies ITS OWN file -- in this
        test process, the real source-tree module."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        import daecore.scripts.mcp_relay as real_relay
        from daecore.setup.execute import provision_stable_relay

        dest = provision_stable_relay()

        source_bytes = Path(real_relay.__file__).read_bytes()
        assert dest == relay_script_path()
        assert dest.is_file()
        assert dest.read_bytes() == source_bytes

    def test_provision_stable_relay_missing_source_is_best_effort_none(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        from daecore.setup.execute import provision_stable_relay

        result = provision_stable_relay(source=tmp_path / 'does-not-exist.py')

        assert result is None
        assert not relay_script_path().exists()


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
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(dhome))
        monkeypatch.chdir(tmp_path)

    def test_setup_run_leaves_the_stable_relay_copy_on_disk(self, monkeypatch, tmp_path):
        import daecore.scripts.mcp_relay as real_relay
        from daecore.setup import cli

        self._wire_fake_home(monkeypatch, tmp_path)

        rc = cli.main(['--host', 'codex', '--yes'])

        assert rc == 0
        stable = relay_script_path()
        assert stable.is_file(), 'daecore setup must provision the stable relay copy'
        assert stable.read_bytes() == Path(real_relay.__file__).read_bytes()

    def test_check_does_not_provision_the_stable_relay_copy(self, monkeypatch, tmp_path):
        from daecore.setup import cli

        self._wire_fake_home(monkeypatch, tmp_path)

        rc = cli.main(['--host', 'codex', '--check'])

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
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        monkeypatch.setenv('HOME', str(fake_home))
        monkeypatch.setenv('USERPROFILE', str(fake_home))
        monkeypatch.setenv('DAECORE_HOME', str(dhome))
        monkeypatch.chdir(tmp_path)
        return codex_home

    def _force_relay_branch(self, monkeypatch, tmp_path) -> None:
        """Make `_mcp_invocation` resolve the relay branch deterministically,
        regardless of whether this test process happens to be a venv with a
        resolvable base interpreter -- mirrors
        `test_mcp_invocation_arg_is_the_stable_relay_path` above. Without
        this, codex's rendered config might fall back to the console-script
        launcher in some test environments, which never references the
        relay and would make the guard this test targets a no-op."""
        fake_relay_source = tmp_path / 'fake-relay' / 'mcp_relay.py'
        fake_relay_source.parent.mkdir(parents=True)
        fake_relay_source.write_text('# fake relay\n', encoding='utf-8')
        monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: str(fake_relay_source))
        monkeypatch.setattr(
            render_mod, '_base_python_executable',
            lambda: (tmp_path / 'base-python.exe').as_posix(),
        )

    def test_provision_failure_with_codex_enabled_fails_the_run(self, monkeypatch, tmp_path, capsys):
        from daecore.setup import cli

        codex_home = self._wire_fake_home(monkeypatch, tmp_path)
        self._force_relay_branch(monkeypatch, tmp_path)
        monkeypatch.setattr(cli, 'provision_stable_relay', lambda **kwargs: None)

        rc = cli.main(['--host', 'codex', '--yes'])

        assert rc != 0
        codex_config = codex_home / 'config.toml'
        assert not codex_config.exists(), (
            'a codex config that would reference a missing relay must never be written'
        )
        captured = capsys.readouterr()
        assert 'failed=1' in captured.out

    def test_provision_success_with_codex_enabled_still_writes(self, monkeypatch, tmp_path):
        """Control case: with provisioning left to succeed for real, the same
        host writes normally -- proves the failure above comes from the relay
        guard, not from some other side effect of forcing the relay branch."""
        from daecore.setup import cli

        codex_home = self._wire_fake_home(monkeypatch, tmp_path)
        self._force_relay_branch(monkeypatch, tmp_path)

        rc = cli.main(['--host', 'codex', '--yes'])

        assert rc == 0
        assert (codex_home / 'config.toml').exists()
        assert relay_script_path().is_file()


class ProvisionStableRelayIsAtomicTests:
    """A relay copy interrupted mid-write must never corrupt the stable
    path -- readers only ever see the untouched prior file or the fully
    written new one, never a partial file."""

    def test_interrupted_copy_leaves_prior_file_intact(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        from daecore.setup.execute import provision_stable_relay

        stable = relay_script_path()
        stable.parent.mkdir(parents=True, exist_ok=True)
        stable.write_bytes(b'# prior relay body\n')

        fake_source = tmp_path / 'runtime-src' / 'mcp_relay.py'
        fake_source.parent.mkdir(parents=True)
        fake_source.write_bytes(b'# new relay body\n')

        def _boom(*args, **kwargs):
            raise OSError('disk full before publication')

        with monkeypatch.context() as mp:
            mp.setattr(os, 'fsync', _boom)
            result = provision_stable_relay(source=fake_source)

        assert result is None
        assert stable.read_bytes() == b'# prior relay body\n', (
            'an interrupted copy must never leave a partial/corrupt file at the destination'
        )
        leftovers = [p for p in stable.parent.iterdir() if p != stable]
        assert leftovers == [], f'interrupted copy left temp file(s) behind: {leftovers}'

    def test_interrupted_copy_then_successful_retry_replaces_cleanly(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
        from daecore.setup.execute import provision_stable_relay

        fake_source = tmp_path / 'runtime-src' / 'mcp_relay.py'
        fake_source.parent.mkdir(parents=True)
        fake_source.write_bytes(b'# new relay body\n')

        def _boom(*args, **kwargs):
            raise OSError('disk full before publication')

        with monkeypatch.context() as mp:
            mp.setattr(os, 'fsync', _boom)
            failed_result = provision_stable_relay(source=fake_source)
        assert failed_result is None
        assert not relay_script_path().exists()

        result = provision_stable_relay(source=fake_source)

        assert result == relay_script_path()
        assert result.read_bytes() == b'# new relay body\n'
        leftovers = [p for p in result.parent.iterdir() if p != result]
        assert leftovers == [], f'successful retry left temp file(s) behind: {leftovers}'

    def test_atomic_copy_mkstemp_failure_returns_false_and_preserves_dest(
        self, monkeypatch, tmp_path,
    ):
        from daecore._atomic_file import atomic_copy_file

        source = tmp_path / 'source.py'
        dest = tmp_path / 'relay.py'
        source.write_bytes(b'new bytes')
        dest.write_bytes(b'known bytes')

        def _raise_mkstemp(*_args, **_kwargs):
            raise OSError('quota exhausted')

        monkeypatch.setattr(tempfile, 'mkstemp', _raise_mkstemp)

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
        real_mkstemp = tempfile.mkstemp
        real_close = os.close
        captured = {}
        closed = []

        def _capture_mkstemp(*args, **kwargs):
            fd, name = real_mkstemp(*args, **kwargs)
            captured.update(fd=fd, name=name)
            return fd, name

        def _raise_fdopen(*_args, **_kwargs):
            raise OSError('fdopen failed')

        def _track_close(fd):
            closed.append(fd)
            real_close(fd)

        monkeypatch.setattr(tempfile, 'mkstemp', _capture_mkstemp)
        monkeypatch.setattr(os, 'fdopen', _raise_fdopen)
        monkeypatch.setattr(os, 'close', _track_close)

        try:
            assert atomic_copy_file(source, dest) is False
            assert closed == [captured['fd']]
            with pytest.raises(OSError):
                os.fstat(captured['fd'])
        finally:
            try:
                real_close(captured['fd'])
            except OSError:
                pass

        assert dest.read_bytes() == b'known bytes'
        assert not Path(captured['name']).exists()
