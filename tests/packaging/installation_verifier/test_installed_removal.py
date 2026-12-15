"""Removal receipts require filesystem, host and decrypted-memory readback."""
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import daemon_readiness, profiles, removal, runner, sandbox

_PURGE_DEFECTS = ('failed-purge', 'home-left', 'still-wired', 'empty-mcp-entry', 'still-instructions',
                  'lost-host-content', 'unrecorded-purge', 'record-unknown', 'daemon-running', 'process-left',
                  'managed-python-left', 'managed-python-never-seen', 'managed-python-set-aside')
_PACKAGE_DEFECTS = ('failed-package-removal', 'launcher-left', 'dangling-launcher', 'environment-left')
_RESIDUE_DEFECTS = ('setup-content-left', 'content-lost-in-package-removal', 'unlistable-host-directory',
                    'lock-file-left', 'unlistable-control-directory')
_MODEL_QUEUE_FILES = ('model-execution-state.lock', 'model-execution.lock', 'model-execution.state')


def _deny_listing(monkeypatch, directory):
    """Refuse to list ``directory``; every other listing runs as usual.

    On Linux and macOS ``shutil.rmtree`` lists by open file descriptor, a number
    that names no path, so only a path can match the denied directory.
    """
    listing = os.scandir

    def denied(path='.'):
        if isinstance(path, str | os.PathLike) and Path(path) == directory:
            raise PermissionError(13, 'Access is denied', str(path))
        return listing(path)

    monkeypatch.setattr(os, 'scandir', denied)


def test_the_residue_check_allows_exactly_the_model_queue_lock_files():
    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.lifecycle_gate import lifecycle_control_dir

    MODEL_SCHEDULER.snapshot()  # the queue creates its files as every process that loads a model does
    created = {path.name for path in lifecycle_control_dir().iterdir()}

    assert set(_MODEL_QUEUE_FILES) == created
    assert removal._MODEL_QUEUE_LOCKS == {name for name in created if name.endswith('.lock')}


@pytest.mark.parametrize('defect', [None, *_PURGE_DEFECTS, *_PACKAGE_DEFECTS, *_RESIDUE_DEFECTS])
def test_full_removal_requires_purge_package_removal_and_no_setup_residue(tmp_path, monkeypatch, defect):
    if defect == 'dangling-launcher':
        try:
            (tmp_path / 'link-probe').symlink_to(tmp_path / 'absent')
        except OSError as exc:
            pytest.skip(f'file symlinks are unavailable: {exc}')
    profile, home = tmp_path / 'profile', tmp_path / 'home'
    config, agents = profile / 'codex/config.toml', profile / 'codex/AGENTS.md'
    config.parent.mkdir(parents=True)
    config.write_text('[mcp_servers.daecore]\ncommand = "relay"\n', encoding='utf-8')
    agents.write_text('<!-- daecore-setup:begin -->\nContinuity constitution digest\n', encoding='utf-8')
    skill = profile / 'codex/skills/daecore-management/SKILL.md'
    skill.parent.mkdir(parents=True)
    skill.write_text('---\n_daecore_owned: shared.skill.daecore-management@1\n---\n', encoding='utf-8')
    if defect == 'unlistable-host-directory':
        # Setup content the scan cannot see, because the directory cannot be listed.
        locked = profile / 'codex/skills/locked'
        locked.mkdir()
        (locked / 'SKILL.md').write_text('_daecore_owned: shared.skill.locked@1\n', encoding='utf-8')
        _deny_listing(monkeypatch, locked)
    (home / 'models').mkdir(parents=True)
    control = profile / 'Local/DaecoreControl/control'
    control.mkdir(parents=True)
    if defect == 'unlistable-control-directory':
        # A lock file the residue check cannot see, because the control directory cannot be listed.
        _deny_listing(monkeypatch, control)
    record = control / 'uninstall-transaction.json'
    bin_dir, venv = tmp_path / 'bin', tmp_path / 'pipx/venvs/daecore'
    (venv / 'Scripts').mkdir(parents=True)
    bin_dir.mkdir()
    box = SimpleNamespace(profile=profile, home=home, port=61234, root=tmp_path, installer='pipx',
                          daecore_exe=bin_dir / 'daecore.exe', mcp_exe=bin_dir / 'daecore-mcp.exe',
                          venv_python=venv / 'Scripts/python.exe')
    for launcher in (box.daecore_exe, box.mcp_exe, box.venv_python):
        launcher.touch()
    managed_python = sandbox.managed_python_root(box)
    if defect != 'managed-python-never-seen':
        managed_python.mkdir(parents=True)
    records, claims, removals = {}, [], []

    def outcome(command, rc=0, payload=None):
        return runner.Outcome(tuple(command), rc, json.dumps(payload or {}), '', 1.0)

    class Drive:
        def __init__(self):
            self.box = box
            self.receipt = SimpleNamespace(open_claim=lambda **claim: claims.append(claim))

        def active_runtime_python(self):
            return home / 'runtime/python.exe'

        def probe_python(self, script, *, python=None, timeout=120.0):
            if 'uninstall_journal_path' in script:
                assert python == home / 'runtime/python.exe'
                return outcome(['probe'], 1 if defect == 'record-unknown' else 0, {'path': str(record)})
            assert 'psutil' in script and python == Path(sys.executable)
            return outcome(['probe'], 0, {'quiet': defect != 'process-left',
                                          'processes': ['python.exe'] if defect == 'process-left' else []})

        def run(self, *args, **kwargs):
            assert args == ('uninstall', '--purge', '--yes', '--confirm-purge', 'PURGE')
            if defect != 'home-left':
                shutil.rmtree(home)
            if defect == 'managed-python-set-aside':
                managed_python.rename(managed_python.with_name(f'{managed_python.name}-removing-1'))
            elif defect not in ('managed-python-left', 'managed-python-never-seen'):
                shutil.rmtree(managed_python)
            if defect != 'still-wired':
                text = config.read_text(encoding='utf-8').split('[mcp_servers.daecore]')[0]
                empty_entry = '[mcp_servers.daecore]\n' if defect == 'empty-mcp-entry' else ''
                config.write_text(text + empty_entry, encoding='utf-8')
            if defect != 'still-instructions':
                agents.write_text(agents.read_text(encoding='utf-8').split('<!--')[0], encoding='utf-8')
            if defect == 'lost-host-content':
                config.write_text('', encoding='utf-8')
            if defect != 'setup-content-left':
                shutil.rmtree(skill.parent)
            if defect in ('lock-file-left', 'unlistable-control-directory'):
                (control / 'spawn.lock').write_text('{"pid": null, "state": "idle"}', encoding='utf-8')
            # A machine that loaded a model keeps the model queue's files after a purge.
            for name in _MODEL_QUEUE_FILES:
                (control / name).write_bytes(b'')
            # The purge record's own intent names the setup content it removed.
            record.write_text(json.dumps({
                'phase': 'complete', 'disposition': 'uninstalled' if defect == 'unrecorded-purge' else 'purged',
                'intent': {'removed': '<!-- daecore-setup:begin -->'},
            }), encoding='utf-8')
            return outcome(args, 1 if defect == 'failed-purge' else 0)

        def uninstall_package(self, installer_python):
            removals.append(installer_python)
            if defect != 'launcher-left':
                box.daecore_exe.unlink()
                box.mcp_exe.unlink()
            if defect != 'environment-left':
                shutil.rmtree(venv)
            if defect == 'dangling-launcher':
                # POSIX launchers are links into the environment just removed.
                box.daecore_exe.symlink_to(venv / 'Scripts/daecore.exe')
                box.mcp_exe.symlink_to(venv / 'Scripts/daecore-mcp.exe')
            if defect == 'content-lost-in-package-removal':
                config.write_text('', encoding='utf-8')
            return outcome(['pipx', 'uninstall', 'daecore'], 1 if defect == 'failed-package-removal' else 0)

        def record(self, name, **fields):
            records[name] = fields

        def retain_for_diagnosis(self, _outcome):
            pass

    monkeypatch.setattr(daemon_readiness, 'port_settles', lambda *a, **k: defect == 'daemon-running')

    removed = removal.exercise_full_removal(Drive(), installer_python=Path('installer-python'))

    purge, package, residue = profiles.FULL_REMOVAL_SCENARIOS
    assert removed is (defect is None)
    if defect in _PURGE_DEFECTS:
        assert records[purge]['status'] == 'failed'
        assert removals == [] and package not in records and residue not in records
        assert [(claim['name'], claim['status']) for claim in claims] == [(package, 'not_run'), (residue, 'not_run')]
        return
    assert records[purge]['status'] == 'passed'
    assert removals == [Path('installer-python')]
    assert records[package]['status'] == ('failed' if defect in _PACKAGE_DEFECTS else 'passed')
    assert records[residue]['status'] == ('failed' if defect in _RESIDUE_DEFECTS else 'passed')
    evidence = records[residue]['data']
    hidden = defect == 'unlistable-control-directory'
    left = ['spawn.lock'] if defect == 'lock-file-left' else []
    assert evidence['lock_files_left'] == left
    assert evidence['control_entries'] == (
        [] if hidden else sorted([*left, *_MODEL_QUEUE_FILES, 'uninstall-transaction.json']))
    assert evidence['unreadable_control_paths'] == (['.'] if hidden else [])
    marked = ['codex/skills/daecore-management/SKILL.md'] if defect == 'setup-content-left' else []
    assert evidence['host_files_with_setup_content'] == marked
    assert evidence['unreadable_host_paths'] == (
        ['codex/skills/locked'] if defect == 'unlistable-host-directory' else [])
    assert evidence['foreign_host_content_retained'] is (defect != 'content-lost-in-package-removal')
    assert claims == []


@pytest.mark.parametrize('defect', [
    None, 'failed-uninstall', 'missing-manifest', 'missing-store', 'remaining-runtime',
    'lost-host-content', 'still-wired', 'still-instructions', 'daemon-running', 'changed-memory', 'stale-manifest',
])
def test_removal_requires_retention_and_real_readback(tmp_path, monkeypatch, defect):
    profile, home = tmp_path / 'profile', tmp_path / 'home'
    config, agents = profile / 'codex/config.toml', profile / 'codex/AGENTS.md'
    config.parent.mkdir(parents=True)
    store = home / 'projects/default/store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'unit-fixture encrypted store')
    key = home / '.keystore/home-id.json'
    key.parent.mkdir()
    key.write_text('{}', encoding='utf-8')
    (home / 'runtime').mkdir()
    authority = home / 'daecore.toml'
    authority.write_text('schema_version = 2', encoding='utf-8')
    from tests._helpers.relay_install import relay_interpreters

    active, python = relay_interpreters(tmp_path)
    seed = tmp_path / 'daecore'
    seed.touch()
    relay = sandbox.stable_relay(SimpleNamespace(profile=profile))
    relay.parent.mkdir(parents=True)
    relay.touch()
    manifest = home / 'orphaned.json'
    calls, records = [], {}

    def wire_host():
        before = config.read_text(encoding='utf-8') if config.exists() else ''
        foreign = 'daecore_verifier_foreign = "retained"\n' if 'daecore_verifier_foreign' in before else ''
        config.write_text(foreign + '\n'.join([
            '[mcp_servers.daecore]', f'command = {json.dumps(str(python))}',
            f'args = [{json.dumps(str(relay))}]', '[mcp_servers.daecore.env]',
            f'DAECORE_CLI = {json.dumps(str(seed))}', 'DAECORE_DAEMON_PORT = "61234"',
        ]), encoding='utf-8')
        previous = agents.read_text(encoding='utf-8') if agents.exists() else ''
        agents.write_text(previous + '\n<!-- daecore-setup:begin -->\nContinuity constitution digest\n', encoding='utf-8')

    wire_host()

    class Drive:
        box = SimpleNamespace(profile=profile, home=home, port=61234, seed_daecore_exe=seed)
        content = None

        def active_runtime_python(self):
            return active

        def run(self, *args, **kwargs):
            calls.append(args)
            payload = {}
            rc = 0
            if args[0] == 'remember':
                self.content = args[1]
                payload = {'memory_id': 'mem_test'}
            elif args[0] == 'uninstall':
                rc = 1 if defect == 'failed-uninstall' else 0
                if defect != 'missing-manifest':
                    manifest.write_text('{}', encoding='utf-8')
                if defect == 'missing-store':
                    store.unlink()
                if defect != 'remaining-runtime':
                    (home / 'runtime').rmdir()
                authority.unlink()
                if defect != 'still-wired':
                    config.write_text('daecore_verifier_foreign = "retained"\n', encoding='utf-8')
                if defect != 'still-instructions':
                    agents.write_text(agents.read_text(encoding='utf-8').split('\n\n')[0] + '\n', encoding='utf-8')
                if defect == 'lost-host-content':
                    agents.write_text('', encoding='utf-8')
            elif args[0] == 'setup':
                # Production readiness deliberately keeps the orphan marker
                # and uninstall tombstone when any setup step is skipped.
                assert args == ('setup', '--yes', '--host', 'codex')
                assert kwargs['pin_dependencies'] is False
                wire_host()
                if defect != 'stale-manifest':
                    manifest.unlink()
            elif args[0] == 'search':
                payload = {'ok': True, 'inspection': {'id': 'mem_test', 'record': {
                    'id': 'mem_test', 'content': 'different' if defect == 'changed-memory' else self.content,
                }}}
            return runner.Outcome(args, rc, json.dumps(payload), '', 1.0, accept=kwargs.get('accept', (0,)))

        def step(self, *args, **kwargs):
            pass

        def record(self, name, **fields):
            records[name] = fields

        def retain_for_diagnosis(self, outcome):
            pass

    monkeypatch.setattr(daemon_readiness, 'port_settles', lambda *a, **k: defect == 'daemon-running')
    assert removal.exercise_removal(Drive()) is (defect is None)
    if defect is None:
        assert records['uninstall_retains_memory_bundle']['status'] == 'passed'
        assert records['setup_adopts_retained_memory']['status'] == 'passed'
        assert calls[-1] == ('search', '--inspect', 'mem_test', '--json')
    elif defect in ('changed-memory', 'stale-manifest'):
        assert records['setup_adopts_retained_memory']['status'] == 'failed'
    else:
        assert records['uninstall_retains_memory_bundle']['status'] == 'failed'
        assert all(call[0] != 'setup' for call in calls)
