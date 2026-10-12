"""Pre-activation proof runs in the candidate against the live installation."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon import update

ROOT = Path(__file__).resolve().parents[2]


def test_probe_checks_server_before_dependencies(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('subprocess.run', fake_run)
    update.validate_runtime_candidate(tmp_path / 'candidate')

    assert len(calls) == 3
    assert all(command[1:4] == ['-I', '-X', 'utf8'] for command, _ in calls)
    assert calls[0][0][4] == '-c'
    assert 'validate_runtime_state_compatibility' in calls[0][0][5]
    assert 'validate_runtime_state_compatibility(load_daemon_config())' in calls[0][0][5]
    assert 'import daecore.server' not in calls[0][0][5]
    assert 'import daecore.server' in calls[1][0][5]
    assert 'mcp.server.mcpserver' in calls[1][0][5]
    assert calls[2][0][-3:] == ['-m', 'pip', 'check']


def test_probe_uses_live_home_without_source_import_overrides(
    tmp_path, monkeypatch,
) -> None:
    live_home = tmp_path / 'established-home'
    live_home.mkdir()
    (live_home / 'daecore.toml').write_text(
        'schema_version = 2\n', encoding='utf-8',
    )
    (live_home / 'config.toml').write_text(
        'registry_version = 2\n', encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_HOME', str(live_home))
    monkeypatch.setenv('PYTHONPATH', 'C:/wrong/source')
    monkeypatch.setenv('PYTHONHOME', 'C:/wrong/home')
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
    assert calls[0][1:5] == ['-I', '-X', 'utf8', '-c']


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
        assert command[1:5] == ['-I', '-X', 'utf8', '-c']
        command = [*command[:-1], f'import sys\nsys.path.insert(0, {str(ROOT / "src")!r})\n' + command[-1]]
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, 'run', execute_candidate)
    candidate_root = Path(sys.executable).resolve().parents[1]

    with pytest.raises(RuntimeError, match=expected):
        update.validate_runtime_candidate(candidate_root)

    assert len(calls) == 1
