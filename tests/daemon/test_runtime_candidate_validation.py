"""Pre-activation proof runs in the candidate against the live installation."""
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import candidate_checks

ROOT = Path(__file__).resolve().parents[2]
CHECK = ['-I', '-B', '-X', 'utf8', '-m', 'daecore.entry', 'candidate-check']
ANSWER_OK = json.dumps({'schema_version': 1, 'ok': True})


def test_probe_checks_the_candidate_before_dependencies(tmp_path, monkeypatch) -> None:
    from daecore import package_install

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=ANSWER_OK, stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 2
    assert calls[0][0][1:] == CHECK
    # The runtime carries no pip; the uv it ships checks its dependencies.
    assert calls[1][0] == ['/tools/uv', 'pip', 'check', '--no-config', '--python', calls[0][0][0]]


def test_probe_uses_live_home_without_source_import_overrides(
    tmp_path, monkeypatch,
) -> None:
    live_home = tmp_path / 'established-home'
    live_home.mkdir()
    (live_home / 'daecore.toml').write_text(
        'schema_version = 2\n', encoding='utf-8',
    )
    (live_home / 'workspaces.toml').write_text(
        'registry_version = 3\n', encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_HOME', str(live_home))
    monkeypatch.setenv('PYTHONPATH', 'C:/wrong/source')
    monkeypatch.setenv('PYTHONHOME', 'C:/wrong/home')
    monkeypatch.setenv('UV_CONFIG_FILE', 'C:/operator/uv.toml')
    environments = []

    def fake_run(_command, **kwargs):
        environments.append(kwargs['env'])
        return SimpleNamespace(returncode=0, stdout=ANSWER_OK, stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')

    assert [Path(env['DAECORE_HOME']) for env in environments] == [live_home, live_home]
    assert all('PYTHONPATH' not in env for env in environments)
    assert all('PYTHONHOME' not in env for env in environments)
    assert not [name for env in environments for name in env if name.upper().startswith('UV_')]


def test_dependency_check_reads_installed_metadata_despite_uv_configuration(
    tmp_path, monkeypatch,
) -> None:
    import os
    import venv

    from daecore.package_install import uv_executable

    candidate = tmp_path / 'candidate'
    venv.EnvBuilder(with_pip=False).create(candidate)
    python = candidate / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    site = Path(subprocess.run(
        [str(python), '-I', '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout.strip())
    dist = site / 'broken-1.0.dist-info'
    dist.mkdir(parents=True)
    (dist / 'METADATA').write_text(
        'Metadata-Version: 2.1\nName: broken\nVersion: 1.0\nRequires-Dist: daecore-absent-requirement\n',
        encoding='utf-8',
    )
    (dist / 'RECORD').write_text('', encoding='utf-8')
    (dist / 'WHEEL').write_text('Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n', encoding='utf-8')
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    override = workspace / 'uv.toml'
    override.write_text(
        '[[dependency-metadata]]\nname = "broken"\nversion = "1.0"\nrequires-dist = []\n',
        encoding='utf-8',
    )
    uv = uv_executable(str(python))
    real_run = subprocess.run
    # Read normally, this configuration hides the missing requirement.
    hidden = real_run([uv, 'pip', 'check', '--python', str(python)], cwd=workspace, capture_output=True, timeout=60)
    assert hidden.returncode == 0, hidden.stdout + hidden.stderr
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('UV_CONFIG_FILE', str(override))

    def run_only_the_dependency_check(command, **kwargs):
        if command[1:3] == ['pip', 'check']:
            return real_run(command, **kwargs)
        return SimpleNamespace(returncode=0, stdout=ANSWER_OK, stderr='')

    monkeypatch.setattr(subprocess, 'run', run_only_the_dependency_check)

    with pytest.raises(RuntimeError, match='daecore-absent-requirement'):
        candidate_checks.validate_runtime_candidate(candidate)


def test_a_missing_uv_is_reported_by_the_dependency_check_after_the_other_probes(
    tmp_path, monkeypatch,
) -> None:
    from daecore import package_install

    calls = []
    monkeypatch.setattr(
        'subprocess.run',
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0, stdout=ANSWER_OK, stderr=''),
    )
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: None)

    with pytest.raises(RuntimeError, match='dependency check could not run: the uv installer'):
        candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 1, 'the candidate check ran first'


def test_probe_reports_dependency_failure(tmp_path, monkeypatch) -> None:
    results = iter((
        SimpleNamespace(returncode=0, stdout=ANSWER_OK, stderr=''),
        SimpleNamespace(
            returncode=1,
            stdout='broken-package requires missing-dependency',
            stderr='',
        ),
    ))
    monkeypatch.setattr('subprocess.run', lambda *_args, **_kwargs: next(results))

    with pytest.raises(RuntimeError, match='broken-package requires'):
        candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')


def test_probe_reports_live_state_incompatibility_before_dependency_check(
    tmp_path, monkeypatch,
) -> None:
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(
            returncode=1,
            stdout=json.dumps({
                'schema_version': 1, 'ok': False, 'check': 'stored-state compatibility',
                'error': 'the erasure ledger schema version 2 is not the supported version 3',
            }),
            stderr='',
        )

    monkeypatch.setattr('subprocess.run', fake_run)

    with pytest.raises(RuntimeError, match='stored-state compatibility failed: .*schema version 2'):
        candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 1
    assert calls[0][1:] == CHECK


@pytest.mark.parametrize(('stdout', 'returncode'), [
    ("ModuleNotFoundError: No module named 'daecore.entry'", 1),
    (json.dumps({'schema_version': 2, 'ok': True}), 0),
    (ANSWER_OK, 1),
    (json.dumps({'schema_version': 1, 'ok': False}), 1),
])
def test_a_candidate_answer_outside_the_protocol_fails_closed(stdout, returncode, tmp_path, monkeypatch) -> None:
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)

    with pytest.raises(RuntimeError, match='candidate check failed: '):
        candidate_checks.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 1, 'nothing runs after a broken answer'


def test_the_candidate_check_answers_with_one_json_object(capsys, monkeypatch) -> None:
    from daecore import entry
    from daecore.server import candidate_check

    def noisy():
        print('a library writes to stdout')

    monkeypatch.setattr(candidate_check, '_CHECKS', (('noisy check', noisy),))
    assert entry.main(['candidate-check']) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {'schema_version': 1, 'ok': True}
    assert 'a library writes to stdout' in output.err

    assert entry.main(['candidate-check', '--extra']) == 1
    assert json.loads(capsys.readouterr().out) == {
        'schema_version': 1, 'ok': False, 'check': 'arguments',
        'error': 'the candidate check takes no arguments',
    }


def test_state_compatibility_skips_key_resolution_when_state_is_absent(
    tmp_path, monkeypatch,
) -> None:
    from daecore.security import key_material

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    config = SimpleNamespace(memory_root=home / 'memory')
    monkeypatch.setattr(
        key_material,
        'resolve_master',
        lambda **_kwargs: pytest.fail('an empty home must not resolve a key'),
    )

    assert candidate_checks.validate_runtime_state_compatibility(config) is None


def _registry():
    from daecore.workspace.registry import Registry, registry_path
    from tests._helpers.workspace_registry import save_registry

    save_registry(Registry())
    return registry_path(), 'registry_version'


def _consent():
    from daecore.memory.consent import consent_path, save_consent_entries

    save_consent_entries({})
    return consent_path(), 'schema_version'


def _sync_policy():
    from daecore.daemon.sync_policy import replace_sync_policy, sync_policy_path

    replace_sync_policy(automatic=False)
    return sync_policy_path(), 'schema_version'


def _installation():
    from daecore.classifier.installation import installation_path, publish_installation

    publish_installation(True)
    return installation_path(), 'schema'


def _profile():
    from daecore.inference.profile import state_path
    from tests._helpers.execution_profile import write_execution_profile

    write_execution_profile()
    return state_path(), 'schema'


def _corpus_pause():
    from daecore.corpus_pause import latch_corpus_pause, watcher_state_path

    latch_corpus_pause(scope='*', reason='test', detail='a latched pause', required_action='daecore refresh --all')
    return watcher_state_path(), 'schema_version'


def _setup_record():
    from daecore.setup.record import record_path, write_record

    write_record(())
    return record_path(), 'schema_version'


# Each saved plain file, published by its real writer: (path, version key).
PLAIN_STATE = {
    'workspace registry': _registry, 'native-memory consent': _consent, 'sync policy': _sync_policy,
    'classifier installation': _installation, 'execution profile': _profile,
    'corpus pause state': _corpus_pause, 'setup record': _setup_record,
}


@pytest.mark.parametrize('label', PLAIN_STATE)
def test_state_compatibility_names_a_saved_file_from_another_version(label, tmp_path, monkeypatch) -> None:
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.security import key_material

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr(key_material, 'resolve_master',
                        lambda **_kwargs: pytest.fail('plain saved files must not resolve a key'))
    config = SimpleNamespace(memory_root=home / 'memory')
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        path, key = PLAIN_STATE[label]()
    candidate_checks.validate_runtime_state_compatibility(config)

    text = path.read_text(encoding='utf-8')
    if path.suffix == '.toml':
        older = re.sub(rf'^{key} = (\d+)$', lambda match: f'{key} = {int(match[1]) - 1}', text, flags=re.M)
    else:
        payload = json.loads(text)
        payload[key] -= 1
        older = json.dumps(payload)
    assert older != text
    path.write_text(older, encoding='utf-8')

    with pytest.raises(RuntimeError, match=re.escape(f'this runtime cannot read the {label} at {path}: ')):
        candidate_checks.validate_runtime_state_compatibility(config)


def test_state_compatibility_opens_the_memory_store_at_its_exact_schema(
    tmp_path, monkeypatch, canonical_store_authority,
) -> None:
    from contextlib import closing

    from daecore.config import load_config, packaged_authority_template_bytes
    from daecore.memory.canonical import store_schema
    from daecore.memory.store import MemoryStore

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    (home / 'daecore.toml').write_bytes(packaged_authority_template_bytes())
    config = load_config()
    with closing(MemoryStore(config)):
        pass
    candidate_checks.validate_runtime_state_compatibility(config)

    # A runtime one store schema ahead meets the store this one wrote.
    monkeypatch.setattr(store_schema, 'ENCRYPTED_SCHEMA_VERSION', store_schema.ENCRYPTED_SCHEMA_VERSION + 1)
    with pytest.raises(RuntimeError, match='cannot read the memory store at .*schema version mismatch'):
        candidate_checks.validate_runtime_state_compatibility(config)


@pytest.mark.parametrize(
    ('artifact', 'expected'),
    [
        ('erasure', 'erasure ledger schema version'),
        ('meta', 'encrypted meta-store schema version mismatch'),
    ],
)
def test_candidate_interpreter_executes_the_state_compatibility_probe(
    artifact, expected, tmp_path, monkeypatch,
) -> None:
    """Execute the generated probe, not a hand-authored subprocess result."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '1')

    from daecore.security.key_material._machine import derive

    master_key = derive()
    if artifact == 'erasure':
        from daecore.memory.canonical.erasure_ledger import ErasureAuthority
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        with domain_authority_scope(
            internal_operation_type=INTERNAL_OPERATION_TYPES[
                'canonical-store-mutation'
            ],
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with ErasureAuthority.open(
                home, master_key=master_key, create=True,
            ) as authority:
                authority._conn.execute(
                    "UPDATE erasure_meta SET value = '2' "
                    "WHERE key = 'schema_version'"
                )
                authority._conn.commit()
    else:
        from daecore.storage.meta_store import open_meta_store

        store = open_meta_store(home, master_key)
        try:
            conn = store._connection()
            conn.execute(
                "UPDATE daecore_meta SET value = '4' "
                "WHERE key = 'encrypted_meta_schema_version'"
            )
            conn.commit()
        finally:
            store.close()

    real_run = subprocess.run
    calls = []

    def execute_candidate(command, **kwargs):
        calls.append(command)
        # The development interpreter intentionally has no Daecore install.
        # Run the real module from the exact source candidate instead; retain
        # -I and the real probe's environment and compatibility checks.
        assert command[1:] == CHECK
        bootstrap = (f'import runpy, sys\nsys.path.insert(0, {str(ROOT / "src")!r})\n'
                     "runpy.run_module('daecore.entry', run_name='__main__')\n")
        return real_run([*command[:5], '-c', bootstrap, 'candidate-check'], **kwargs)

    monkeypatch.setattr(subprocess, 'run', execute_candidate)
    # The environment this test runs in. Its interpreter is a link to the base Python on POSIX,
    # so resolving the executable would name the base installation, which has no packages.
    candidate_root = Path(sys.prefix)

    with pytest.raises(RuntimeError, match=expected):
        candidate_checks.validate_runtime_candidate(candidate_root)

    assert len(calls) == 1
