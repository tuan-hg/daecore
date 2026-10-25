"""Pre-activation proof runs in the candidate against the live installation."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import update

ROOT = Path(__file__).resolve().parents[2]


def test_probe_checks_server_before_dependencies(tmp_path, monkeypatch) -> None:
    from daecore import package_install

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: '/tools/uv')
    update.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 3
    assert all(command[1:5] == ['-I', '-B', '-X', 'utf8'] for command, _ in calls[:2])
    assert calls[0][0][5] == '-c'
    assert 'validate_runtime_state_compatibility' in calls[0][0][6]
    assert 'validate_runtime_state_compatibility(load_daemon_config())' in calls[0][0][6]
    assert 'import daecore.server' not in calls[0][0][6]
    assert 'from daecore.server.application import create_application' in calls[1][0][6]
    assert 'for installed in (False, True):' in calls[1][0][6]
    assert 'server = create_application(AgentFeatures(classifier_installed=installed))' in calls[1][0][6]
    assert 'mcp.server.mcpserver' in calls[1][0][6]
    # The runtime carries no pip; the uv it ships checks its dependencies.
    assert calls[2][0] == ['/tools/uv', 'pip', 'check', '--no-config', '--python', calls[0][0][0]]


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
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    update.validate_runtime_candidate(tmp_path / 'candidate')

    assert [Path(env['DAECORE_HOME']) for env in environments] == [
        live_home, live_home, live_home,
    ]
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
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(subprocess, 'run', run_only_the_dependency_check)

    with pytest.raises(RuntimeError, match='daecore-absent-requirement'):
        update.validate_runtime_candidate(candidate)


def test_a_missing_uv_is_reported_by_the_dependency_check_after_the_other_probes(
    tmp_path, monkeypatch,
) -> None:
    from daecore import package_install

    calls = []
    monkeypatch.setattr(
        'subprocess.run',
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0, stdout='', stderr=''),
    )
    monkeypatch.setattr(package_install, 'uv_executable', lambda _: None)

    with pytest.raises(RuntimeError, match='dependency check could not run: the uv installer'):
        update.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 2, 'state compatibility and server import ran first'


def test_probe_reports_dependency_failure(tmp_path, monkeypatch) -> None:
    results = iter((
        SimpleNamespace(returncode=0, stdout='', stderr=''),
        SimpleNamespace(returncode=0, stdout='', stderr=''),
        SimpleNamespace(
            returncode=1,
            stdout='broken-package requires missing-dependency',
            stderr='',
        ),
    ))
    monkeypatch.setattr('subprocess.run', lambda *_args, **_kwargs: next(results))

    with pytest.raises(RuntimeError, match='broken-package requires'):
        update.validate_runtime_candidate(tmp_path / 'candidate')


def test_probe_reports_live_state_incompatibility_before_dependency_check(
    tmp_path, monkeypatch,
) -> None:
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(
            returncode=1,
            stdout=(
                'the erasure ledger schema version 2 is not the supported '
                'version 3; the active runtime is unchanged'
            ),
            stderr='',
        )

    monkeypatch.setattr('subprocess.run', fake_run)

    with pytest.raises(RuntimeError, match='schema version 2'):
        update.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 1
    assert calls[0][1:6] == ['-I', '-B', '-X', 'utf8', '-c']


def test_state_compatibility_skips_key_resolution_when_state_is_absent(
    tmp_path, monkeypatch,
) -> None:
    from daecore.security import key_material

    home = tmp_path / 'home'
    home.mkdir()
    config = SimpleNamespace(memory_root=home / 'memory')
    monkeypatch.setattr(
        key_material,
        'resolve_master',
        lambda **_kwargs: pytest.fail('an empty home must not resolve a key'),
    )

    assert update.validate_runtime_state_compatibility(config) is None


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
        # Bind this one test import explicitly to the exact source candidate;
        # retain -I and the real probe's environment and compatibility checks.
        assert command[1:6] == ['-I', '-B', '-X', 'utf8', '-c']
        command = [*command[:-1], f'import sys\nsys.path.insert(0, {str(ROOT / "src")!r})\n' + command[-1]]
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', execute_candidate)
    candidate_root = Path(sys.executable).resolve().parents[1]

    with pytest.raises(RuntimeError, match=expected):
        update.validate_runtime_candidate(candidate_root)

    assert len(calls) == 1
