"""Runtime custody: the relay copy and the seed launcher follow the selected runtime.

Every test crosses the custody interface (``daecore.daemon.runtime``): a
runtime root on disk goes in, the stable relay copy, the seed's entry module,
or a currency report comes out. Nothing here reaches a private helper.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from daecore.daemon import runtime
from daecore.paths import relay_script_path
from daecore.relay_support import runtime_selection
from tests._helpers.handoffs import capture_handoffs
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.usefixtures('host_configuration_authority')


def _site(venv: Path, layout: str = 'nt') -> Path:
    site = venv / (
        'Lib/site-packages' if layout == 'nt' else 'lib/python3.12/site-packages'
    )
    site.mkdir(parents=True, exist_ok=True)
    return site


def _runtime_with_relay(root: Path, relay_body: bytes, layout: str = 'nt') -> Path:
    """A managed runtime root carrying ``daecore/relay.py`` under site-packages."""
    relay = _site(root, layout) / 'daecore' / 'relay.py'
    relay.parent.mkdir(parents=True, exist_ok=True)
    relay.write_bytes(relay_body)
    return relay


def _entry_module(site: Path, protocol: int) -> Path:
    entry = site / '_daecore_entry.py'
    entry.write_text(f'LAUNCHER_PROTOCOL_VERSION = {protocol}\ndef main():\n    pass\n', encoding='utf-8')
    return entry


def _console_wrapper(path: Path, seed: Path, *, target: bytes = b'_daecore_entry') -> Path:
    """A distlib-style Windows console wrapper whose shebang names ``seed``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b'binary-prefix#!' + str(seed / 'Scripts' / 'python.exe').encode()
        + b'\nPK\x03\x04from ' + target + b' import main\n'
    )
    return path


def _seed_command(seed: Path) -> Path:
    """The `daecore` command an installer puts in a seed environment on this system."""
    return seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')


def _point_at(home: Path, target: Path) -> None:
    """Select ``target`` through the home's runtime pointer."""
    pointer = home / 'runtime' / 'current'
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(target) + '\n', encoding='utf-8')


def _intact_relay(home: Path, name: str, body: bytes) -> tuple[Path, Path]:

    target = make_runtime_target(home, name)
    package = runtime_selection.installed_package_root(target)
    assert package is not None
    source = package / 'relay.py'
    source.write_bytes(body)
    return target, source


def _stub_protocol() -> int:
    import _daecore_entry

    return _daecore_entry.LAUNCHER_PROTOCOL_VERSION


class RelaySourceResolutionTests:
    def test_running_relay_is_the_relay_beside_the_imported_package(self):
        import daecore

        assert runtime.running_relay_source() == Path(daecore.__file__).resolve().parent / 'relay.py'

    def test_running_relay_refuses_a_package_without_its_relay(self, monkeypatch, tmp_path):
        from daecore.relay_support import spawn_broker

        monkeypatch.setattr(spawn_broker, 'relay_artifact_path', lambda: tmp_path / 'relay.py')
        with pytest.raises(runtime.RuntimeCustodyError, match='has no relay module'):
            runtime.running_relay_source()

    @pytest.mark.parametrize('layout', ['nt', 'posix'])
    def test_managed_runtime_layouts_resolve_by_path(self, tmp_path, layout):
        relay = _runtime_with_relay(tmp_path / 'rt', b'# relay\n', layout)

        assert runtime.relay_source(tmp_path / 'rt') == relay

    def test_selected_relay_follows_the_pointer(self, monkeypatch, tmp_path):
        """Hosts reach the daemon the pointer selects, so the relay they
        launch is that runtime's, whichever runtime resolves the plan."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, selected = _intact_relay(tmp_path, 'daecore-2', b'# selected relay\n')
        _point_at(tmp_path, target)

        assert runtime.selected_relay_source() == selected

    def test_selected_relay_is_the_running_relay_without_a_pointer(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

        assert runtime.selected_relay_source() == runtime.running_relay_source()

    def test_selected_relay_refuses_an_incomplete_selection(self, monkeypatch, tmp_path):
        """A pointer at a directory with no relay is a broken selection; no
        other relay is substituted for it."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        incomplete = tmp_path / 'runtime' / 'daecore-2'
        incomplete.mkdir(parents=True)
        _point_at(tmp_path, incomplete)

        with pytest.raises(runtime.RuntimeCustodyError, match='No intact managed runtime'):
            runtime.selected_relay_source()

    @pytest.mark.parametrize('current', ['missing', 'escaping', 'partial'])
    def test_host_relay_publication_follows_the_selected_fallback(self, monkeypatch, tmp_path, current):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, source = _intact_relay(tmp_path, 'daecore-selected', b'# selected relay\n')
        if current != 'missing':
            other_home = tmp_path / 'foreign' if current == 'escaping' else tmp_path
            rejected, _ = _intact_relay(other_home, 'daecore-rejected', b'# rejected relay\n')
            if current == 'partial':
                (rejected / ('Scripts/daecore-mcp.exe' if os.name == 'nt' else 'bin/daecore-mcp')).unlink()
            _point_at(tmp_path, rejected)
        (tmp_path / 'update-state.json').write_text(json.dumps({'runtime_target': str(target)}), encoding='utf-8')
        assert runtime.selected_relay_source() == source
        published = runtime.publish_selected_relay(
            approved_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            expected_destination_sha256=None,
        )
        assert published.read_bytes() == b'# selected relay\n'

    def test_root_without_a_relay_is_refused(self, tmp_path):
        (tmp_path / 'empty').mkdir()

        with pytest.raises(runtime.RuntimeCustodyError, match='does not contain daecore/relay.py'):
            runtime.relay_source(tmp_path / 'empty')


class StableRelayPublicationTests:
    """Activation publishes the candidate relay before switching runtimes."""

    def test_publish_copies_the_runtime_relay_to_the_stable_path(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        _runtime_with_relay(candidate, b'# relay v2 -- stdlib-only\n')

        published = runtime.publish_relay(candidate)

        assert published == relay_script_path()
        assert published.read_bytes() == b'# relay v2 -- stdlib-only\n'

    def test_publish_overwrites_across_repeated_updates(self, monkeypatch, tmp_path):
        """A later update must replace the stable copy with the NEW runtime's
        relay body, never keep the first one and ship stale relay code."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        for version, body in (('0.2.0', b'# relay v2\n'), ('0.3.0', b'# relay v3\n')):
            candidate = tmp_path / 'runtime' / f'daecore-{version}'
            _runtime_with_relay(candidate, body)
            runtime.publish_relay(candidate)

        assert relay_script_path().read_bytes() == b'# relay v3\n'

    def test_candidate_without_a_relay_is_refused(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        candidate.mkdir(parents=True)

        with pytest.raises(RuntimeError, match='does not contain daecore/relay.py'):
            runtime.publish_relay(candidate)

        assert not relay_script_path().exists()

    def test_publish_finds_a_posix_lib64_site_packages_layout(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        relay = candidate / 'lib64/python3.12/site-packages/daecore/relay.py'
        relay.parent.mkdir(parents=True)
        relay.write_bytes(b'# lib64 relay\n')

        runtime.publish_relay(candidate)

        assert relay_script_path().read_bytes() == b'# lib64 relay\n'

    def test_interrupted_publication_leaves_the_prior_copy_intact(self, monkeypatch, tmp_path):
        """A failed copy preserves the previously published relay and leaves
        no temp file; the next publication replaces cleanly."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        stable = relay_script_path()
        stable.parent.mkdir(parents=True, exist_ok=True)
        old_body = b'# old relay body -- must survive an interrupted refresh\n'
        stable.write_bytes(old_body)
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        _runtime_with_relay(candidate, b'# new relay body\n')

        def _boom(*args, **kwargs):
            raise OSError('disk full before publication')

        with monkeypatch.context() as mp:
            mp.setattr(os, 'fsync', _boom)
            with pytest.raises(RuntimeError, match='could not atomically publish'):
                runtime.publish_relay(candidate)

        assert stable.read_bytes() == old_body
        assert [p for p in stable.parent.iterdir() if p != stable] == []

        runtime.publish_relay(candidate)

        assert stable.read_bytes() == b'# new relay body\n'
        assert [p for p in stable.parent.iterdir() if p != stable] == []

    def test_a_relay_that_cannot_be_read_is_refused(self, monkeypatch, tmp_path):
        """A relay another process holds locked is a custody refusal, not a raw OS error."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        relay = _runtime_with_relay(candidate, b'# relay v2\n')
        read_bytes = Path.read_bytes

        def locked(path):
            if path == relay:
                raise PermissionError(13, 'the file is locked by another process', str(path))
            return read_bytes(path)

        monkeypatch.setattr(Path, 'read_bytes', locked)

        with pytest.raises(runtime.RuntimeCustodyError, match='the runtime relay is unreadable'):
            runtime.publish_relay(candidate)

        assert not relay_script_path().exists()

    def test_a_file_where_the_relay_folder_belongs_is_refused(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        candidate = tmp_path / 'runtime' / 'daecore-0.2.0'
        _runtime_with_relay(candidate, b'# relay v2\n')
        folder = relay_script_path().parent
        folder.parent.mkdir(parents=True)
        folder.write_bytes(b'not a folder\n')

        with pytest.raises(runtime.RuntimeCustodyError, match='cannot prepare the stable relay destination'):
            runtime.publish_relay(candidate)

        assert folder.read_bytes() == b'not a folder\n'


class SelectedRelayPublicationTests:
    """Setup publishes only the bytes its approved plan froze."""

    @pytest.fixture
    def selected(self, monkeypatch, tmp_path) -> Path:
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        target, relay = _intact_relay(tmp_path, 'daecore-2', b'# approved relay\n')
        _point_at(tmp_path, target)
        return relay

    def test_publishes_the_selected_relay_that_still_hashes_as_approved(self, selected):
        approved = hashlib.sha256(selected.read_bytes()).hexdigest()

        published = runtime.publish_selected_relay(
            approved_sha256=approved, expected_destination_sha256=None,
        )

        assert published == relay_script_path()
        assert published.read_bytes() == b'# approved relay\n'

    def test_refuses_a_source_that_changed_after_approval(self, selected):
        approved = hashlib.sha256(selected.read_bytes()).hexdigest()
        selected.write_bytes(b'# a relay nobody approved\n')

        with pytest.raises(runtime.RuntimeCustodyError, match='changed after the approved plan'):
            runtime.publish_selected_relay(
                approved_sha256=approved, expected_destination_sha256=None,
            )

        assert not relay_script_path().exists()

    def test_refuses_a_stable_copy_another_writer_published_meanwhile(self, selected):
        """The plan saw no stable copy (or one with a known digest); a copy
        that differs at publication belongs to another writer and stays."""
        approved = hashlib.sha256(selected.read_bytes()).hexdigest()
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# published by an activation in between\n')

        with pytest.raises(runtime.RuntimeCustodyError, match='stable relay copy .* changed'):
            runtime.publish_selected_relay(
                approved_sha256=approved, expected_destination_sha256=None,
            )
        with pytest.raises(runtime.RuntimeCustodyError, match='stable relay copy .* changed'):
            runtime.publish_selected_relay(
                approved_sha256=approved,
                expected_destination_sha256=hashlib.sha256(b'# what the plan saw\n').hexdigest(),
            )

        assert stable.read_bytes() == b'# published by an activation in between\n'

        runtime.publish_selected_relay(
            approved_sha256=approved,
            expected_destination_sha256=hashlib.sha256(stable.read_bytes()).hexdigest(),
        )

        assert stable.read_bytes() == b'# approved relay\n'

    @pytest.mark.parametrize('seen', [False, True], ids=['plan-saw-none', 'plan-saw-a-copy'])
    def test_refuses_a_stable_copy_published_while_the_relay_is_staged(self, selected, monkeypatch, seen):
        """The stable copy is compared at the replace, so a copy another writer
        publishes while the new bytes are staged is kept, not overwritten."""
        from daecore.operation_files import WorkArea

        approved = hashlib.sha256(selected.read_bytes()).hexdigest()
        stable = relay_script_path()
        expected = None
        if seen:
            stable.parent.mkdir(parents=True)
            stable.write_bytes(b'# the copy the plan saw\n')
            expected = hashlib.sha256(stable.read_bytes()).hexdigest()
        staging = WorkArea.atomic_file

        @contextlib.contextmanager
        def published_while_staging(area, **options):
            with staging(area, **options) as staged:
                stable.parent.mkdir(parents=True, exist_ok=True)
                stable.write_bytes(b'# published by an activation in between\n')
                yield staged

        monkeypatch.setattr(WorkArea, 'atomic_file', published_while_staging)

        with pytest.raises(runtime.RuntimeCustodyError, match='stable relay copy .* changed'):
            runtime.publish_selected_relay(approved_sha256=approved, expected_destination_sha256=expected)

        assert stable.read_bytes() == b'# published by an activation in between\n'


class SeedLauncherTests:
    @pytest.fixture(autouse=True)
    def launcher_runs_here(self, monkeypatch):
        """The seeds here hold no Python of their own, so this process's stands in."""
        python = Path(sys.executable)
        monkeypatch.setattr('daecore.package_install.runtime_executable', lambda _venv, _name: python)

    @pytest.mark.parametrize("protocol", [0, -1, True])
    def test_invalid_target_protocol_never_replaces_the_seed(self, tmp_path, protocol):
        seed, target = tmp_path / 'seed', tmp_path / 'target'
        seed_entry = _entry_module(_site(seed), _stub_protocol())
        original = seed_entry.read_bytes()
        _entry_module(_site(target), protocol)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        with pytest.raises(runtime.RuntimeCustodyError, match='invalid'):
            runtime.refresh_seed_launcher(target, launcher_executable=launcher)

        assert seed_entry.read_bytes() == original

    @pytest.mark.parametrize('body', [
        'break\n', 'def main():\n    raise SystemExit(3)\n', 'import no_such_module\n',
    ], ids=['does-not-compile', 'fails-when-run', 'imports-what-the-launcher-lacks'])
    def test_a_launcher_that_fails_on_its_own_python_leaves_the_old_one(self, tmp_path, body):
        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        seed_entry = _entry_module(_site(seed), 1)
        original = seed_entry.read_bytes()
        target_entry = _entry_module(_site(target), 2)
        target_entry.write_text(target_entry.read_text(encoding='utf-8') + body, encoding='utf-8')
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        with pytest.raises(runtime.RuntimeCustodyError, match='the old one stays'):
            runtime.refresh_seed_launcher(target, launcher_executable=launcher)

        assert seed_entry.read_bytes() == original

    def test_a_newer_launcher_stays_when_an_older_runtime_is_published(self, tmp_path):
        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        seed_entry = _entry_module(_site(seed), 3)
        original = seed_entry.read_bytes()
        _entry_module(_site(target), 2)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        result = runtime.refresh_seed_launcher(target, launcher_executable=launcher)

        assert result.current is True
        assert seed_entry.read_bytes() == original

    def test_an_older_launcher_is_reported_and_never_refused(self, tmp_path):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 1)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.current is False
        assert 'the next update refreshes it' in status.detail

    def test_refresh_copies_and_verifies_only_the_entry_module(self, tmp_path):
        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        seed_entry = _entry_module(_site(seed), 1)
        target_entry = _entry_module(_site(target), 2)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        before = runtime.inspect_seed_launcher(launcher_executable=launcher)
        assert before.seed_venv == seed
        assert before.protocol_version == 1
        assert before.current is False

        result = runtime.refresh_seed_launcher(target, launcher_executable=launcher)

        assert result.current is True
        assert result.protocol_version == 2
        assert seed_entry.read_bytes() == target_entry.read_bytes()

    def test_refresh_refuses_a_wrapper_owned_by_the_old_cli(self, tmp_path):
        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        seed_entry = _entry_module(_site(seed), 1)
        _entry_module(_site(target), 2)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed, target=b'daecore.cli')

        with pytest.raises(RuntimeError, match='does not target _daecore_entry'):
            runtime.refresh_seed_launcher(target, launcher_executable=launcher)

        assert seed_entry.read_text(encoding='utf-8').startswith('LAUNCHER_PROTOCOL_VERSION = 1')

    def test_authority_is_asked_for_only_after_the_trial_run(self, tmp_path, monkeypatch):
        """Authority is required just before the copy, so a launcher that fails its trial run never asks."""
        from daecore.operations import context
        from daecore.operations.contract import Authority, Effect

        asked = []
        require = context.require_operation_authority

        def recording(*args):
            asked.append(args)
            return require(*args)

        monkeypatch.setattr(context, 'require_operation_authority', recording)
        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        _entry_module(_site(seed), 1)
        target_entry = _entry_module(_site(target), 2)
        target_entry.write_text(target_entry.read_text(encoding='utf-8') + 'import no_such_module\n', encoding='utf-8')
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        with pytest.raises(runtime.RuntimeCustodyError, match='the old one stays'):
            runtime.refresh_seed_launcher(target, launcher_executable=launcher)
        assert asked == []

        _entry_module(target_entry.parent, 2)
        runtime.refresh_seed_launcher(target, launcher_executable=launcher)
        assert asked == [(Authority.HOST_INTEGRATION, Effect.MUTATE)]

    def test_a_refresh_whose_copy_reads_back_older_fails(self, tmp_path, monkeypatch):
        """The copy is read back: when the runtime's module changes just before it is copied, the seed ends up
        older than the runtime promised, and the refresh fails instead of reporting success."""
        from daecore.operations import context

        seed = tmp_path / 'seed'
        target = tmp_path / 'runtime' / 'daecore-2'
        _entry_module(_site(seed), 1)
        target_site = _site(target)
        _entry_module(target_site, 2)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)
        require = context.require_operation_authority

        def module_changes_before_the_copy(*args):
            _entry_module(target_site, 1)
            return require(*args)

        monkeypatch.setattr(context, 'require_operation_authority', module_changes_before_the_copy)

        with pytest.raises(runtime.RuntimeCustodyError, match='launcher verification failed'):
            runtime.refresh_seed_launcher(target, launcher_executable=launcher)

    def test_publish_refreshes_the_target_protocol_even_when_the_seed_is_current(
        self, tmp_path, monkeypatch,
    ):
        seed, target = tmp_path / 'seed', tmp_path / 'target'
        protocol = _stub_protocol()
        seed_entry = _entry_module(_site(seed), protocol)
        target_entry = _entry_module(_site(target), protocol + 1)
        _console_wrapper(_seed_command(seed), seed)
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))
        assert runtime.inspect_seed_launcher().current

        published = runtime.publish_seed_launcher(target)

        assert published is not None and published.current
        assert published.protocol_version == protocol + 1
        assert seed_entry.read_bytes() == target_entry.read_bytes()

    def test_publish_is_a_no_op_without_a_managed_pipx_seed(self, tmp_path, monkeypatch):
        """Direct venv and source invocations have no handoff to maintain."""
        monkeypatch.delenv(runtime.SEED_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, 'executable', str(tmp_path / 'plain' / 'Scripts' / 'python.exe'))
        target = tmp_path / 'target'
        _entry_module(_site(target), _stub_protocol())

        assert runtime.publish_seed_launcher(target) is None

    def test_publish_reports_a_seed_it_cannot_refresh(self, tmp_path, monkeypatch):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 1)
        _console_wrapper(_seed_command(seed), seed, target=b'daecore.cli')
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))
        target = tmp_path / 'target'
        _entry_module(_site(target), 2)

        with pytest.raises(runtime.RuntimeCustodyError, match='reinstall the tool launcher'):
            runtime.publish_seed_launcher(target)

    def test_inspection_uses_the_recorded_seed(self, tmp_path, monkeypatch):
        """The seed the entry stub recorded is the one inspected; nothing on
        the ambient PATH is consulted."""
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), _stub_protocol())
        launcher = _console_wrapper(_seed_command(seed), seed)
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))

        status = runtime.inspect_seed_launcher()

        assert status.launcher_executable == launcher
        assert status.seed_venv == seed
        assert status.current is True

    @pytest.mark.ci
    @pytest.mark.parametrize('damage', ['missing', 'unreadable', 'wrong-owner', OSError, ValueError, RuntimeError])
    def test_direct_seed_recognition_preserves_wrapper_faults(self, tmp_path, monkeypatch, damage):
        seed = tmp_path / 'seed'
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))
        launcher = seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
        if damage == 'unreadable':
            launcher.mkdir(parents=True)
        elif damage == 'wrong-owner' or isinstance(damage, type):
            _console_wrapper(launcher, tmp_path / 'foreign')
            if isinstance(damage, type):
                resolve = Path.resolve

                def fail_foreign_owner(path, *args, **kwargs):
                    if path == tmp_path / 'foreign':
                        raise damage('unreadable owner')
                    return resolve(path, *args, **kwargs)

                monkeypatch.setattr(Path, 'resolve', fail_foreign_owner)

        status = runtime.inspect_seed_launcher()

        assert runtime.recorded_seed_venv() == seed
        assert status.launcher_executable == launcher
        assert status.seed_venv is None
        assert status.current is False
        assert ('does not belong' if damage == 'wrong-owner' else 'unreadable') in status.detail
        target = tmp_path / 'target'
        _entry_module(_site(target), _stub_protocol())
        assert runtime.artifact_currency(target).launcher.applicable
        with pytest.raises(runtime.RuntimeCustodyError, match='does not belong|unreadable'):
            runtime.publish_seed_launcher(target)

    @pytest.mark.ci
    @pytest.mark.parametrize('name', ['seed with spaces', 'seed-' + 's' * 50])
    def test_distlib_shell_trampoline_names_its_python_owner(self, tmp_path, name):
        seed = tmp_path / name
        _entry_module(_site(seed, 'posix'), _stub_protocol())
        python = (seed / 'bin/python').as_posix()
        launcher = tmp_path / 'daecore'
        launcher.write_bytes((f'#!/bin/sh\n\'\'\'exec\' "{python}" "$0" "$@"\n'
                              "' '''\nfrom _daecore_entry import main\n").encode())
        status = runtime.inspect_seed_launcher(launcher_executable=launcher)
        assert status.seed_venv == seed
        assert status.current

    @pytest.mark.ci
    @pytest.mark.parametrize('body', [
        b"#!/bin/sh\n", b"#!/bin/sh\nexec python\n' '''\n",
        b"#!/bin/sh\n'''exec' \"broken \"$0\" \"$@\"\n' '''\n",
    ])
    def test_malformed_shell_trampoline_is_a_launcher_fault(self, tmp_path, body):
        launcher = tmp_path / 'daecore'
        launcher.write_bytes(body)
        status = runtime.inspect_seed_launcher(launcher_executable=launcher)
        assert status.seed_venv is None and not status.current
        assert 'trampoline is malformed' in status.detail

    def test_first_managed_update_recognizes_its_own_pipx_seed(self, tmp_path, monkeypatch):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), _stub_protocol())
        launcher = _console_wrapper(_seed_command(seed), seed)
        (seed / 'pipx_metadata.json').write_text(json.dumps({
            'main_package': {'apps': ['daecore.exe']},
        }), encoding='utf-8')
        monkeypatch.delenv(runtime.SEED_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts' / 'python.exe'))

        status = runtime.inspect_seed_launcher()

        assert status.launcher_executable == launcher
        assert status.seed_venv == seed
        assert status.current is True

    @pytest.mark.parametrize('line_ending', [b'\n', b'\r\n', b'\n\r\n'])
    def test_distlib_parser_ignores_shebang_bytes_inside_the_zip(self, tmp_path, line_ending):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), _stub_protocol())
        launcher = tmp_path / 'daecore.exe'
        launcher.write_bytes(
            b'binary-prefix#!' + str(seed / 'Scripts' / 'python.exe').encode()
            + line_ending + b'PK\x03\x04from _daecore_entry import main\n'
            + b'zip-metadata#!not-an-interpreter\n'
        )

        status = runtime.inspect_seed_launcher(launcher_executable=launcher)

        assert status.seed_venv == seed
        assert status.current is True

    def test_a_newer_launcher_stays_current_after_a_rollback(self, tmp_path):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 3)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.current is True
        assert 'older' not in status.detail

    def test_an_older_launcher_is_reported_for_refresh(self, tmp_path):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 1)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.current is False
        assert 'older than 2' in status.detail

    def test_a_launcher_at_the_expected_protocol_is_current(self, tmp_path):
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 2)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.current is True
        assert status.detail == 'launcher protocol 2 is current'

    def test_a_seed_without_its_entry_module_is_reported_missing(self, tmp_path):
        seed = tmp_path / 'seed'
        _site(seed)
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.seed_venv == seed and status.entry_path is None
        assert status.current is False
        assert 'entry module is missing' in status.detail

    @pytest.mark.parametrize(('body', 'protocol'), [
        ('ANOTHER_SETTING = 9\nLAUNCHER_PROTOCOL_VERSION = 2\n', 2),
        ('LAUNCHER_PROTOCOL_VERSION = ALIAS = 9\n', None),
    ], ids=['another-constant-first', 'chained-assignment'])
    def test_the_protocol_is_read_only_from_its_own_plain_assignment(self, tmp_path, body, protocol):
        """Only a plain ``LAUNCHER_PROTOCOL_VERSION = N``, the form the runtime writes, states the protocol."""
        seed = tmp_path / 'seed'
        (_site(seed) / '_daecore_entry.py').write_text(body + 'def main():\n    pass\n', encoding='utf-8')
        launcher = _console_wrapper(tmp_path / 'daecore.exe', seed)

        status = runtime.inspect_seed_launcher(launcher_executable=launcher, expected_protocol=2)

        assert status.protocol_version == protocol

    @pytest.mark.parametrize('separator', [b'', b'\nintervening-content\n'])
    def test_distlib_parser_requires_only_line_endings_before_the_zip(self, tmp_path, separator):
        launcher = tmp_path / 'daecore.exe'
        launcher.write_bytes(
            b'binary-prefix#!' + str(tmp_path / 'seed/Scripts/python.exe').encode()
            + separator + b'PK\x03\x04from _daecore_entry import main\n'
        )

        status = runtime.inspect_seed_launcher(launcher_executable=launcher)

        assert status.seed_venv is None
        assert not status.current


class ArtifactCurrencyTests:
    """The read-only report Doctor and ``daecore update`` consult."""

    @pytest.fixture(autouse=True)
    def _no_pipx_seed(self, monkeypatch, tmp_path):
        monkeypatch.delenv(runtime.SEED_ENV_VAR, raising=False)
        monkeypatch.setattr(sys, 'executable', str(tmp_path / 'plain' / 'Scripts' / 'python.exe'))

    def test_matching_relay_copy_without_a_seed_is_current(self, tmp_path):
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        _runtime_with_relay(root, b'# relay\n')
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay\n')

        report = runtime.artifact_currency(root)

        assert report.stale == ()
        assert report.relay.current is True
        assert report.launcher.applicable is False

    def test_missing_or_different_relay_copy_is_stale(self, tmp_path):
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        _runtime_with_relay(root, b'# relay v2\n')

        missing = runtime.artifact_currency(root)
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay v1\n')
        differs = runtime.artifact_currency(root)

        assert missing.stale == ('relay',) and 'missing' in missing.relay.detail
        assert differs.stale == ('relay',) and 'differs' in differs.relay.detail

    def test_runtime_without_a_relay_cannot_be_assessed(self, tmp_path):
        """No relay to compare against is not staleness: stale names a
        republication that such a root cannot satisfy, so the report says why
        the relay was not assessed instead."""
        root = tmp_path / 'home' / 'runtime' / 'daecore-1'
        root.mkdir(parents=True)

        report = runtime.artifact_currency(root)

        assert report.stale == ()
        assert report.unassessable == ('relay',)
        assert report.relay.applicable and not report.relay.assessed
        assert 'does not contain daecore/relay.py' in report.relay.detail
        # The verdict was decided by absence, so the places the relay could
        # appear are inputs: its arrival must invalidate a cached verdict.
        assert root / 'Lib' / 'site-packages' / 'daecore' / 'relay.py' in report.inputs

    def test_report_names_its_files_and_discovery_directories(self, tmp_path):
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        source = _runtime_with_relay(root, b'# relay\n')
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay\n')

        report = runtime.artifact_currency(root)

        assert set(report.inputs) == {
            stable, source, root, root / 'lib', root / 'lib64', root / 'Lib',
            root / 'Lib/site-packages', tmp_path / 'plain/pipx_metadata.json',
            tmp_path / 'plain/uv-receipt.toml',
        }

    def test_launcher_is_assessed_against_the_runtime_entry_protocol(self, tmp_path, monkeypatch):
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        _runtime_with_relay(root, b'# relay\n')
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay\n')
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 7)
        _console_wrapper(_seed_command(seed), seed)
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))

        _entry_module(_site(root), 8)
        behind = runtime.artifact_currency(root)
        _entry_module(_site(root), 7)
        current = runtime.artifact_currency(root)

        assert behind.stale == ('launcher',)
        assert behind.launcher.applicable and 'older than 8' in behind.launcher.detail
        assert current.stale == ()
        assert current.launcher.current is True

    def test_runtime_without_an_entry_module_cannot_prove_the_launcher(self, tmp_path, monkeypatch):
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        _runtime_with_relay(root, b'# relay\n')
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay\n')
        seed = tmp_path / 'seed'
        _entry_module(_site(seed), 7)
        _console_wrapper(_seed_command(seed), seed)
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))

        report = runtime.artifact_currency(root)

        assert report.stale == ()
        assert report.unassessable == ('launcher',)
        assert report.launcher.applicable and not report.launcher.assessed
        assert 'no readable _daecore_entry module' in report.launcher.detail
        assert _site(root) / '_daecore_entry.py' in report.inputs

    def test_a_missing_seed_entry_module_is_still_an_input(self, tmp_path, monkeypatch):
        """The refresh that repairs a stale launcher creates the seed's entry
        module; a cached verdict keyed on the files that existed would never
        notice it, so the would-be path is an input from the start."""
        home = tmp_path / 'home'
        root = home / 'runtime' / 'daecore-1'
        _runtime_with_relay(root, b'# relay\n')
        stable = relay_script_path()
        stable.parent.mkdir(parents=True)
        stable.write_bytes(b'# relay\n')
        _entry_module(_site(root), 7)
        seed = tmp_path / 'seed'
        _site(seed)  # site-packages exists, the entry module does not
        _console_wrapper(_seed_command(seed), seed)
        monkeypatch.setenv(runtime.SEED_ENV_VAR, str(seed))
        capture_handoffs(monkeypatch)
        seed.mkdir(parents=True, exist_ok=True)
        (seed / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
        monkeypatch.setattr(sys, 'executable', str(seed / 'Scripts/python.exe'))

        report = runtime.artifact_currency(root)

        assert report.stale == ('launcher',)
        assert _site(seed) / '_daecore_entry.py' in report.inputs
