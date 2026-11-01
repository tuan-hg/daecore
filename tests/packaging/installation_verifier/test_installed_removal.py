"""Removal receipts require filesystem, host and decrypted-memory readback."""
import json
from types import SimpleNamespace

import pytest
from installation_verifier import runner, scenarios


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
    python = tmp_path / 'python'
    python.touch()
    seed = tmp_path / 'daecore'
    seed.touch()
    relay = home / 'relay/mcp_relay.py'
    relay.parent.mkdir()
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

    monkeypatch.setattr(scenarios, '_port_settles', lambda *a, **k: defect == 'daemon-running')
    assert scenarios.exercise_removal(Drive()) is (defect is None)
    if defect is None:
        assert records['uninstall_retains_memory_bundle']['status'] == 'passed'
        assert records['setup_adopts_retained_memory']['status'] == 'passed'
        assert calls[-1] == ('search', '--inspect', 'mem_test', '--json')
    elif defect in ('changed-memory', 'stale-manifest'):
        assert records['setup_adopts_retained_memory']['status'] == 'failed'
    else:
        assert records['uninstall_retains_memory_bundle']['status'] == 'failed'
        assert all(call[0] != 'setup' for call in calls)
