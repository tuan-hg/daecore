"""CLI behavior for operator forget commands."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli import forget_commands
from daecore.memory.forget import (
    ForgetError,
    ForgetPlan,
    ForgetScheduleResult,
    required_confirmation_phrase,
)
from tests._helpers.evidence_ids import mem_ref


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )


def _plan(record_count: int = 2) -> ForgetPlan:
    return ForgetPlan(
        selector={'type': 'workspace', 'workspace_id': 'repo'},
        record_ids=[mem_ref(str(idx)) for idx in range(record_count)],
        record_count=record_count,
        confirmation_phrase=required_confirmation_phrase(record_count),
    )


def test_cmd_forget_workspace_requires_exact_confirmation(monkeypatch, capsys):
    config = SimpleNamespace()
    calls: dict[str, object] = {}
    now = datetime(2026, 5, 22, tzinfo=UTC)
    result = ForgetScheduleResult(
        forget_id='fg_123',
        record_count=2,
        execute_after=now + timedelta(hours=24),
        recovery_expires_at=now + timedelta(days=31),
    )
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(forget_commands, 'plan_forget', lambda _config, _selector: _plan())
    monkeypatch.setattr('builtins.input', lambda _prompt='': 'wrong')

    args = SimpleNamespace(
        workspace='repo',
        before=None,
        by='created_at',
        all=False,
        status=None,
        cancel=None,
        execute_due=False,
    )

    assert forget_commands.cmd_forget(args) == 1
    assert 'confirmation did not match' in capsys.readouterr().err

    monkeypatch.setattr('builtins.input', lambda _prompt='': required_confirmation_phrase(2))

    def _schedule(config_arg, selector, *, confirmation):
        calls['schedule'] = (config_arg, selector, confirmation)
        return result

    monkeypatch.setattr(forget_commands, 'schedule_forget', _schedule)

    assert forget_commands.cmd_forget(args) == 0
    assert calls['schedule'][0] is config
    assert calls['schedule'][1].workspace == 'repo'
    assert calls['schedule'][2] == required_confirmation_phrase(2)
    out = capsys.readouterr().out
    assert 'Forget scheduled' in out
    assert 'fg_123' in out
    assert 'daecore store forget --cancel fg_123' in out
    assert out.count('lifecycle: Forget request') == 1
    assert out.count('  Success! —') == 1


def test_full_reset_disclosure_survives_the_connected_lifecycle(monkeypatch, capsys):
    config = SimpleNamespace()
    now = datetime(2026, 5, 22, tzinfo=UTC)
    plan = ForgetPlan(
        selector={'type': 'all'},
        record_ids=[mem_ref('0'), mem_ref('1')],
        record_count=2,
        confirmation_phrase=required_confirmation_phrase(2),
    )
    result = ForgetScheduleResult(
        forget_id='fg_full',
        record_count=2,
        execute_after=now + timedelta(hours=24),
        recovery_expires_at=now + timedelta(days=31),
    )
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(forget_commands, 'plan_forget', lambda _config, _selector: plan)
    monkeypatch.setattr(forget_commands, 'schedule_forget', lambda *_args, **_kwargs: result)
    monkeypatch.setattr('builtins.input', lambda _prompt='': plan.confirmation_phrase)
    args = SimpleNamespace(
        workspace=None,
        before=None,
        by='created_at',
        all=True,
        status=None,
        cancel=None,
        execute_due=False,
    )

    assert forget_commands.cmd_forget(args) == 0
    rendered = capsys.readouterr().out
    assert 'OS keychain re-authentication is not available yet' in rendered
    assert 'typed confirmation matched' in rendered


def test_cmd_forget_status_cancel_execute_due_and_recover(monkeypatch, capsys, tmp_path):
    config = SimpleNamespace()
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(
        forget_commands,
        'list_forgets',
        lambda _config: [
            SimpleNamespace(
                forget_id='fg_1',
                status='pending',
                record_count=3,
                execute_after=datetime(2026, 5, 23, tzinfo=UTC),
            )
        ],
    )
    monkeypatch.setattr(
        forget_commands,
        'cancel_forget',
        lambda _config, forget_id: SimpleNamespace(
            forget_id=forget_id,
            status='canceled',
        ),
    )
    monkeypatch.setattr(
        forget_commands,
        'execute_due_forgets',
        lambda _config: [
            SimpleNamespace(
                forget_id='fg_2',
                record_count=1,
                snapshot_path=tmp_path / 'snapshot',
            )
        ],
    )
    monkeypatch.setattr(
        forget_commands,
        'recover_forget_snapshot',
        lambda _config, snapshot, before_commit: (
            before_commit(),
            SimpleNamespace(
                snapshot_path=Path(snapshot),
                records_recovered=4,
                edges_recovered=0,
            ),
        )[1],
    )

    assert forget_commands.cmd_forget(SimpleNamespace(
        workspace=None,
        before=None,
        by='created_at',
        all=False,
        status='',
        cancel=None,
        execute_due=False,
    )) == 0
    out = capsys.readouterr().out
    assert 'fg_1' in out
    assert '1 forget operation(s) pending' in out
    assert '0.0s' in out

    assert forget_commands.cmd_forget(SimpleNamespace(
        workspace=None,
        before=None,
        by='created_at',
        all=False,
        status=None,
        cancel='fg_1',
        execute_due=False,
    )) == 0
    out = capsys.readouterr().out
    assert 'canceled fg_1' in out
    assert 'forget operation cancelled' in out

    assert forget_commands.cmd_forget(SimpleNamespace(
        workspace=None,
        before=None,
        by='created_at',
        all=False,
        status=None,
        cancel=None,
        execute_due=True,
    )) == 0
    out = capsys.readouterr().out
    assert 'executed fg_2' in out
    assert 'executed 1 forget operation(s)' in out

    assert forget_commands.cmd_recover(SimpleNamespace(snapshot=str(tmp_path / 'snapshot'))) == 0
    out = capsys.readouterr().out
    assert 'forget snapshot recovered · 4 records' in out
    assert out.count('lifecycle: Memory recovery') == 1
    assert out.count('  Success! —') == 1


def test_cmd_forget_reports_core_errors(monkeypatch, capsys):
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        forget_commands,
        'plan_forget',
        lambda _config, _selector: (_ for _ in ()).throw(ForgetError('no matching records')),
    )

    args = SimpleNamespace(
        workspace='repo',
        before=None,
        by='created_at',
        all=False,
        status=None,
        cancel=None,
        execute_due=False,
    )

    assert forget_commands.cmd_forget(args) == 1
    err = capsys.readouterr().err
    assert 'no matching records' in err
    assert 'fix: daecore store forget --help' in err


def test_cmd_forget_execute_due_reports_io_failures(monkeypatch, capsys):
    monkeypatch.setattr(forget_commands, '_load_config', lambda _args: SimpleNamespace())
    monkeypatch.setattr(
        forget_commands,
        'execute_due_forgets',
        lambda _config: (_ for _ in ()).throw(OSError('operation log locked')),
    )

    result = forget_commands.cmd_forget(SimpleNamespace(
        workspace=None,
        before=None,
        by='created_at',
        all=False,
        status=None,
        cancel=None,
        execute_due=True,
    ))

    assert result == 1
    assert 'operation log locked' in capsys.readouterr().err
