"""The published example cannot inherit or operate on a live installation."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.readme_demo import (
    delete_sample_key,
    isolated_environment,
    remove_sample,
    require_sample_process,
)

pytestmark = pytest.mark.ci


def test_demo_replaces_inherited_daemon_and_model_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'live'))
    monkeypatch.setenv('DAECORE_DAEMON_URL', 'https://127.0.0.1:7424')
    monkeypatch.setenv('DAECORE_MODELS_READ_ONLY', '0')
    monkeypatch.setenv('DAECORE_KEY_OVERRIDE', 'ambient')
    sample, models = tmp_path / 'sample', tmp_path / 'prepared-models'
    env = isolated_environment(sample, models)
    assert {key: value for key, value in env.items() if key.startswith('DAECORE_')} == {
        'DAECORE_HOME': str(sample / 'home'),
        'DAECORE_MODELS_HOME': str(models),
        'DAECORE_MODELS_READ_ONLY': '1',
    }
    assert os.environ['DAECORE_HOME'] == str(tmp_path / 'live')
    for key in ('LOCALAPPDATA', 'XDG_STATE_HOME', 'XDG_RUNTIME_DIR'):
        assert Path(env[key]).is_relative_to(sample)
        monkeypatch.setenv(key, env[key])
    from daecore.relay_support.startup import (
        lifecycle_control_dir,
        maintenance_intent_path,
        maintenance_manifest_path,
        uninstall_journal_path,
    )

    for resolve in (lifecycle_control_dir, maintenance_intent_path, maintenance_manifest_path, uninstall_journal_path):
        assert resolve(sample / 'home').is_relative_to(sample)


def test_demo_accepts_its_child_and_refuses_other_processes_or_homes(tmp_path):
    home = tmp_path.resolve()
    script = 'import os,sys; print(os.getpid(), flush=True); sys.stdin.readline()'
    with subprocess.Popen(
        [sys.executable, '-c', script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    ) as child:
        try:
            pid = int(child.stdout.readline())
            record = {'pid': pid, 'port': 51000, 'host': '127.0.0.1', 'config': str(home / 'daecore.toml')}
            require_sample_process(record, child, 51000, home)
            for changed in ({'pid': os.getpid()}, {'port': 7424}, {'host': '0.0.0.0'},
                            {'config': str(home / 'live' / 'daecore.toml')}):
                with pytest.raises(RuntimeError, match='sample process and home'):
                    require_sample_process(record | changed, child, 51000, home)
        finally:
            child.stdin.write('\n')
            child.stdin.flush()
            child.wait(timeout=10)


def test_demo_preserves_sample_while_an_owned_process_is_alive(tmp_path):
    import psutil

    sample = tmp_path / 'sample'
    sample.mkdir()
    (sample / 'evidence.txt').write_text('keep this')
    with pytest.raises(RuntimeError, match='still running'):
        remove_sample(sample, [psutil.Process()], {}, tmp_path / 'models', tmp_path / 'capture')
    assert (sample / 'evidence.txt').read_text() == 'keep this'


@pytest.mark.parametrize('refuse', [False, True])
def test_demo_deletes_only_its_credential_and_keeps_identity_on_failure(monkeypatch, tmp_path, refuse):
    from daecore.security import key_material

    entries = {('other-service', 'other-home'): 'unrelated'}

    def delete(service, account):
        if refuse:
            raise RuntimeError('credential store unavailable')
        del entries[service, account]

    monkeypatch.setitem(sys.modules, 'keyring', SimpleNamespace(
        get_password=lambda service, account: entries.get((service, account)),
        set_password=lambda service, account, value: entries.__setitem__((service, account), value),
        delete_password=delete,
    ))
    monkeypatch.setattr(key_material, 'provisioning_order', lambda: (key_material.ProviderId.OS_KEYCHAIN,))
    sample = tmp_path / 'sample'
    home = sample / 'home'
    home.mkdir(parents=True)
    (sample / 'sample.json').write_text('{}')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    key_material.bootstrap_master(home=home)
    identity = key_material.home_identity(home=home)
    assert len(entries) == 2
    if refuse:
        with pytest.raises(RuntimeError, match='key cleanup failed'):
            delete_sample_key(sample)
        assert len(entries) == 2
        assert key_material.home_identity(home=home) == identity
    else:
        delete_sample_key(sample)
        assert entries == {('other-service', 'other-home'): 'unrelated'}
