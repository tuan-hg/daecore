"""Registered-workspace ownership for memory artifact mutations."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli import memory_commands as memory
from daecore.cli.memory_commands import verbs
from tests._helpers.evidence_ids import mem_ref


def _args():
    return SimpleNamespace(
        config=None,
        query_limit=20,
        candidate_stale_days=30,
        candidate_min_keep_confidence=0.5,
        candidate_hygiene_limit=100,
        apply_safe=True,
        candidate_limit=50,
        format='json',
        fail_on_error=False,
    )


def _workspace(root: Path, *, disabled: bool = False):
    return SimpleNamespace(
        root_path=str(root),
        display_name=root.name,
        disabled=disabled,
    )


@pytest.mark.parametrize(
    ('state', 'expected_code', 'expected_text'),
    [
        ('missing', exit_codes.FAILED, 'not inside a registered workspace'),
        ('corrupt', exit_codes.FAILED, 'workspace registry unreadable'),
        ('disabled', exit_codes.DISABLED, 'daecore enable repo'),
    ],
)
def test_apply_safe_refuses_before_config_or_report(
    monkeypatch, tmp_path, capsys, state, expected_code, expected_text,
):
    repo = tmp_path / 'repo'

    def resolve(_root):
        if state == 'missing':
            return None
        if state == 'corrupt':
            raise ValueError('registry is malformed')
        return _workspace(repo, disabled=True)

    monkeypatch.setattr(verbs, '_registered_workspace_for', resolve)
    monkeypatch.setattr(
        memory, '_load_config',
        lambda _args: pytest.fail(f'{state} scope loaded config'),
    )
    monkeypatch.setattr(
        'daecore.agentic.maintenance_report',
        lambda *_args, **_kwargs: pytest.fail(f'{state} scope built report'),
    )

    assert memory.cmd_maintain(_args()) == expected_code
    assert expected_text in capsys.readouterr().err


def test_apply_safe_reloads_and_writes_at_the_registered_root(
    monkeypatch, tmp_path,
):
    repo = tmp_path / 'repo'
    launch_root = repo / 'src' / 'pkg'
    launch_root.mkdir(parents=True)
    launch_config = SimpleNamespace(repo_root=launch_root)
    root_config = SimpleNamespace(repo_root=repo)
    monkeypatch.setattr(memory, '_load_config', lambda _args: launch_config)
    monkeypatch.setattr(
        verbs, '_registered_workspace_for', lambda _root: _workspace(repo),
    )
    loaded_roots = []

    def load_config(_path=None, *, repo_root=None):
        loaded_roots.append(Path(repo_root))
        return root_config

    monkeypatch.setattr('daecore.config.load_config', load_config)
    reported = []
    monkeypatch.setattr(
        'daecore.agentic.maintenance_report',
        lambda config, **_kwargs: reported.append(config) or {'issues': []},
    )
    written = []
    monkeypatch.setattr(
        'daecore.agentic.write_safe_artifacts',
        lambda config, *_args, **_kwargs: written.append(config) or {'written': []},
    )
    lock_paths = []

    def acquire_lock(path):
        lock_paths.append(path)
        return nullcontext()

    monkeypatch.setattr('daecore.daemon.filelock.acquire_held_lock', acquire_lock)

    assert memory.cmd_maintain(_args()) == exit_codes.OK
    assert loaded_roots == [repo]
    assert reported == [root_config]
    assert written == [root_config]
    assert lock_paths == [repo / '.daecore' / 'maintenance' / 'apply.lock']


def test_remember_human_output_discloses_unattributed_scope(
    monkeypatch, capsys,
):
    record = SimpleNamespace(
        id=mem_ref('123'), tier_mode=SimpleNamespace(value='auto'),
        effective_tier=lambda _now: SimpleNamespace(value='short'),
        attention_state=lambda _now: SimpleNamespace(value='active'),
    )
    seen = {}
    monkeypatch.setattr(
        memory, '_memory_store',
        lambda _args: SimpleNamespace(
            remember=lambda *_args, **kwargs: seen.update(kwargs) or record,
        ),
    )
    monkeypatch.setattr(
        'daecore.workspace.scope.current_process_scope',
        lambda: SimpleNamespace(
            resolved=False, workspace_id=None,
            explain=lambda: 'outside registered roots',
        ),
    )

    assert memory.cmd_remember(SimpleNamespace(
        content='durable note', source='operator', format='markdown',
    )) == exit_codes.OK
    assert seen['workspace_id'] is None
    assert 'workspace attribution: unattributed' in capsys.readouterr().out
