"""CLI behavior for `daecore forget`: approval, JSON truth, status, undo."""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands import forget as forget_commands
from daecore.cli.commands.forget import cmd_forget
from daecore.memory.forget import FORGET_DELAY, find_request, list_requests
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import imp_ref
from tests.term.shape import closing_verdicts

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _isolate_daecore_home(monkeypatch, tmp_path):
    from daecore import paths

    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    resolved = paths.home()
    assert paths.paths_equal(resolved, home), (
        'DAECORE_HOME isolation failed; a test would have touched the live install'
    )
    yield home


@pytest.fixture(autouse=True)
def _forget_operation_authority():
    with _sweep_authority():
        yield


@pytest.fixture()
def cli(monkeypatch, tmp_path):
    """One isolated config + store wired into the real command handler."""
    config = SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'daecore_home' / 'memory',
    )
    monkeypatch.setattr(forget_commands, 'load_config', lambda: config)
    store = MemoryStore(config)
    return SimpleNamespace(config=config, store=store)


def _remember(store, content, *, now=_NOW):
    return store.remember(content, now=now).record


def _args(**overrides):
    base = {
        'cmd': 'forget',
        'target': None,
        'request': None,
        'workspace': None,
        'filter': None,
        'dry_run': False,
        'all': False,
        'yes': False,
        'json': False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@contextmanager
def _sweep_authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        'daecore.background.due_forget_sweep', initiator=Initiator.SCHEDULER,
    ):
        yield


def _stdout_json(capsys) -> dict:
    payload = json.loads(capsys.readouterr().out)
    assert 'schema_version' not in payload
    return payload


@pytest.mark.parametrize(('selection', 'direct', 'historical', 'includes_newer'), [
    ('all', 2, 0, True), ('older', 1, 0, False), ('newer', 1, 1, True),
])
def test_erasure_warning_matches_direct_and_expanded_revisions(cli, capsys, selection, direct, historical, includes_newer):
    from daecore.memory.forget import plan_forget
    from tests._helpers.records import commit_test_records, make_record

    newer = make_record('corrected wording', created_at=_NOW, updated_at=_NOW)
    older = make_record('previous wording', successor=newer, invalid_at=_NOW)
    commit_test_records(cli.store.database, [older, newer])
    plan = plan_forget(cli.config, all_records=selection == 'all',
                      reference={'all': None, 'older': older.id, 'newer': newer.id}[selection])
    assert (plan.direct_match_count, plan.historical_count) == (direct, historical)
    assert (newer.id in plan.record_ids) is includes_newer
    assert cmd_forget(_args(dry_run=True, all=selection == 'all',
                           target={'all': None, 'older': older.id, 'newer': newer.id}[selection])) == exit_codes.OK
    output = capsys.readouterr().out
    matches = f"{direct} direct match{'' if direct == 1 else 'es'}"
    older = f"{historical} older revision{'' if historical == 1 else 's'}"
    assert f'Includes  {matches} · {older} · newer replacements only if selected directly' in output


# ---------------------------------------------------------------------------
# Scheduling approval
# ---------------------------------------------------------------------------


def _answering(monkeypatch, answer):
    """Simulate an operator at a real terminal answering the question.

    The prompt refuses any non-interactive stdin outright, so tests present a
    TTY-shaped stdin and answer through ``builtins.input`` — the same reader
    the prompt binds for a genuine terminal.
    """
    monkeypatch.setattr('daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True, raising=False)
    monkeypatch.setattr('builtins.input', lambda _prompt='': answer)


def test_no_schedules_nothing(cli, monkeypatch, capsys):
    record = _remember(cli.store, 'left as it is')
    _answering(monkeypatch, 'n')

    rc = cmd_forget(_args(target=record.id))

    assert rc == exit_codes.FAILED
    assert list_requests(cli.config) == []
    out = capsys.readouterr().out
    assert 'Erase this memory permanently? [y/N]' in out
    assert closing_verdicts(out) == ['Cancelled — Nothing was scheduled']


def test_yes_schedules_with_permanence_disclosure(
    cli, monkeypatch, capsys,
):
    record = _remember(cli.store, 'approved target')
    _answering(monkeypatch, 'y')

    rc = cmd_forget(_args(target=record.id))

    assert rc == exit_codes.OK
    requests = list_requests(cli.config)
    assert len(requests) == 1
    assert requests[0].execute_after == requests[0].created_at + FORGET_DELAY
    rendered = capsys.readouterr().out
    out = ' '.join(rendered.split())
    assert 'Erasure is permanent.' in out
    assert "Daecore's own restore, import, replay and rebuild never bring it back" in out
    # The screen names the request by the start of its id that undo takes.
    assert f'`daecore forget undo {requests[0].request_id[:19]}` cancels it' in out
    # The approval row names what was accepted, in the words every command uses.
    assert 'Approve erasure — you answered yes' in out
    assert closing_verdicts(rendered)[0].startswith('Erasure scheduled — Forget request ')


def test_all_scope_asks_about_every_memory(cli, monkeypatch, capsys):
    _remember(cli.store, 'a')
    _remember(cli.store, 'b')
    _answering(monkeypatch, 'y')
    assert cmd_forget(_args(all=True)) == exit_codes.OK
    assert 'Erase all 2 memories permanently? [y/N]' in capsys.readouterr().out
    assert list_requests(cli.config)[0].scope == {'kind': 'all'}


def test_yes_approves_the_same_sealed_plan_without_shortening_the_wait(
    cli, monkeypatch, capsys,
):
    record = _remember(cli.store, 'unattended approval')

    def _no_prompt(_prompt=''):
        raise AssertionError('unattended scheduling must not prompt')

    monkeypatch.setattr('builtins.input', _no_prompt)
    rc = cmd_forget(_args(target=record.id, yes=True))

    assert rc == exit_codes.OK
    request = list_requests(cli.config)[0]
    assert request.execute_after == request.created_at + FORGET_DELAY
    assert request.record_count == 1
    assert 'Approve erasure — approved by --yes' in capsys.readouterr().out


@pytest.mark.parametrize('json_mode', [False, True])
def test_forget_shows_local_times_without_changing_the_request(cli, monkeypatch, capsys, json_mode):
    from datetime import timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone
    from daecore.memory import forget

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    at = datetime(2026, 10, 22, 2, 52, 0, 123456, tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz)

    monkeypatch.setattr(forget, 'datetime', Clock)
    record = _remember(cli.store, 'locally dated erasure')
    assert cmd_forget(_args(target=record.id, yes=True, json=json_mode)) == exit_codes.OK
    request = list_requests(cli.config)[0]
    output = ' '.join(capsys.readouterr().out.split())
    assert ('2026-10-22T21:52:00-05:00' if json_mode else 'erases 1 memory after 22 Oct 21:52') in output
    if json_mode:
        payload = json.loads(output)
        assert payload['created_at'] == '2026-10-21T21:52:00-05:00'
        assert payload['undone_at'] is None and payload['completed_at'] is None
    assert request.created_at == at and request.execute_after == at + FORGET_DELAY

    assert cmd_forget(_args(target='status', request=request.request_id, json=json_mode)) == exit_codes.OK
    assert ('2026-10-22T21:52:00-05:00' if json_mode else 'erases after 22 Oct 21:52') in capsys.readouterr().out
    at += timedelta(minutes=1)
    assert cmd_forget(_args(target='undo', request=request.request_id, json=json_mode)) == exit_codes.OK
    output = capsys.readouterr().out
    if json_mode:
        assert json.loads(output)['undone_at'] == '2026-10-21T21:53:00-05:00'
    assert cmd_forget(_args(target='status', request=request.request_id, json=json_mode)) == exit_codes.OK
    assert ('2026-10-21T21:53:00-05:00' if json_mode else 'undone 21 Oct 21:53') in capsys.readouterr().out
    assert find_request(cli.config, request.request_id).undone_at == at

    assert cmd_forget(_args(target=record.id, yes=True, json=json_mode)) == exit_codes.OK
    capsys.readouterr()
    pending = list_requests(cli.config)[0]
    at += FORGET_DELAY + timedelta(minutes=1)
    forget.execute_due_forgets(cli.config, now=at, store=cli.store)
    assert cmd_forget(_args(target='status', request=pending.request_id, json=json_mode)) == exit_codes.OK
    assert ('2026-10-22T21:54:00-05:00' if json_mode else 'erased 22 Oct 21:54') in capsys.readouterr().out
    assert find_request(cli.config, pending.request_id).completed_at == at


def test_piped_stdin_cannot_approve(
    cli, monkeypatch, capsys,
):
    """Automation echoing yes into stdin is not approval.

    A non-interactive stdin must refuse the prompt outright — unattended
    approval is what --yes exists to make explicit — and the refusal must be
    a clean failure, not a traceback, including for a closed/empty pipe.
    """
    record = _remember(cli.store, 'piped approval attempt')
    monkeypatch.setattr('daecore.approval.sys.stdin', SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: False, raising=False)
    monkeypatch.setattr('builtins.input', lambda _prompt='': 'y')

    rc = cmd_forget(_args(target=record.id))

    assert rc == exit_codes.FAILED
    assert list_requests(cli.config) == []
    out = capsys.readouterr().out
    assert 'Not approved — no terminal to ask on; pass --yes to approve without asking' in out
    assert closing_verdicts(out) == ['Scheduling did not finish — Nothing was scheduled']

    def _closed_pipe(_prompt=''):
        raise EOFError

    monkeypatch.setattr('builtins.input', _closed_pipe)
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: True, raising=False)
    rc = cmd_forget(_args(target=record.id))
    assert rc == exit_codes.FAILED
    assert list_requests(cli.config) == []
    assert 'input closed before' in capsys.readouterr().out.lower()


def test_json_without_yes_refuses_before_any_mutation(cli, capsys):
    record = _remember(cli.store, 'json needs yes')

    rc = cmd_forget(_args(target=record.id, json=True))

    assert rc == exit_codes.FAILED
    payload = _stdout_json(capsys)
    assert payload['ok'] is False
    assert payload['code'] == 'approval-required'
    assert list_requests(cli.config) == []


def test_json_with_yes_returns_the_versioned_receipt(cli, capsys):
    record = _remember(cli.store, 'json receipt')

    rc = cmd_forget(_args(target=record.id, yes=True, json=True))

    assert rc == exit_codes.OK
    payload = _stdout_json(capsys)
    assert payload['ok'] is True
    assert payload['action'] == 'scheduled'
    assert payload['record_count'] == 1
    assert payload['scope'] == {'kind': 'record', 'reference': record.id}
    assert payload['request_id'] == list_requests(cli.config)[0].request_id


@pytest.mark.parametrize('json_mode', [False, True])
def test_forget_explains_where_to_change_agent_memory(cli, capsys, json_mode):
    ref = imp_ref('native')[:12]
    rc = cmd_forget(_args(target=ref, yes=True, json=json_mode))

    assert rc == exit_codes.FAILED
    out = capsys.readouterr().out
    detail = json.loads(out)['error'] if json_mode else ' '.join(out.split())
    assert (f'{ref} is agent memory from Claude Code or Codex. Change it in the agent app it came from. '
            '`daecore forget` takes saved memories (mem_ IDs).') in detail


def test_forget_explains_an_unmatched_abbreviation_in_its_selection_error(cli, capsys):
    _remember(cli.store, 'a saved memory')
    assert cmd_forget(_args(target='mem_00000000', yes=True, json=True)) == exit_codes.FAILED
    assert 'No match for mem_00000000 among saved memories. Check the ID.' in json.loads(capsys.readouterr().out)['error']


def test_scope_shape_usage_errors(cli, capsys):
    record = _remember(cli.store, 'usage shapes')
    # No scope at all.
    assert cmd_forget(_args()) == exit_codes.USAGE
    # Two scopes at once.
    assert cmd_forget(_args(target=record.id, all=True)) == exit_codes.USAGE
    # A stray positional beside a scheduling scope.
    assert cmd_forget(_args(target=record.id, request='fg_x')) == exit_codes.USAGE
    # Scope flags on the read/undo actions.
    assert cmd_forget(_args(target='status', workspace='x')) == exit_codes.USAGE
    assert cmd_forget(_args(target='undo')) == exit_codes.USAGE
    assert list_requests(cli.config) == []


@pytest.mark.parametrize('from_file', [False, True])
def test_filter_preview_reports_exact_impact_without_approval(cli, tmp_path, capsys, from_file, monkeypatch):
    from daecore.cli import entry
    from daecore.memory.canonical.erasure_ledger import erasure_ledger_path

    record = _remember(cli.store, 'specific preview text')
    _remember(cli.store, 'unrelated content')
    value = json.dumps({'contains': 'specific'})
    if from_file:
        path = tmp_path / 'filter.json'
        path.write_text(value, encoding='utf-8')
        value = '@'+str(path)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'forget', '--filter', value, '--dry-run', '--json'])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == exit_codes.OK
    payload = _stdout_json(capsys)
    assert payload['ok'] and payload['action'] == 'preview'
    assert payload['record_ids'] == [record.id]
    assert (payload['direct_match_count'], payload['historical_count'], payload['record_count']) == (1, 0, 1)
    assert payload['delay_hours'] == 24 and 'permanent' in payload['warning'].lower()
    assert not erasure_ledger_path(cli.config.memory_root.parent).exists()
    assert cli.store.get(record.id) is not None


@pytest.mark.parametrize('extra', [dict(filter='{"label":"decision"}'), dict(filter='{"strict":false}'),
                                  dict(filter='{"scored":true}'),
                                  dict(filter='{}'), dict(filter='{"state":"all","state":"current"}'),
                                  dict(filter='@missing-filter.json'), dict(filter='[]')])
def test_filter_input_errors_are_machine_readable_and_leave_no_request(cli, capsys, extra):
    _remember(cli.store, 'not approved')
    assert cmd_forget(_args(dry_run=True, json=True, **extra)) == exit_codes.FAILED
    assert not _stdout_json(capsys)['ok']
    assert list_requests(cli.config) == []


def test_oversized_filter_file_is_refused_before_store_selection(cli, tmp_path, capsys, monkeypatch):
    from daecore.memory.erasure_selection import FILTER_INPUT_MAX_BYTES

    path = tmp_path / 'oversized.json'
    path.write_bytes(b' ' * (FILTER_INPUT_MAX_BYTES + 1))
    monkeypatch.setattr(forget_commands, 'plan_forget', lambda *_a, **_k: pytest.fail('oversized filter reached selection'))
    assert cmd_forget(_args(filter='@'+str(path), dry_run=True, json=True)) == exit_codes.FAILED
    assert '64 KiB' in _stdout_json(capsys)['error']
    assert list_requests(cli.config) == []


@pytest.mark.parametrize('extra', [dict(target='status', dry_run=True), dict(target='undo', filter='{"state":"all"}'),
                                  dict(filter='{"state":"all"}', all=True), dict(all=True, dry_run=True, yes=True)])
def test_preview_flags_cannot_approve_or_change_another_action(cli, capsys, extra):
    assert cmd_forget(_args(json=True, **extra)) == exit_codes.USAGE
    assert not _stdout_json(capsys)['ok']
    assert list_requests(cli.config) == []


# ---------------------------------------------------------------------------
# Status is read-only
# ---------------------------------------------------------------------------


def test_status_reports_without_executing_a_due_request(
    cli, monkeypatch, capsys,
):
    import daecore.memory.forget as forget_mod

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            frozen = (_NOW - timedelta(days=2)).astimezone(tz)
            return frozen if tz is not None else frozen.replace(tzinfo=None)

    monkeypatch.setattr(forget_mod, 'datetime', FrozenDateTime)
    record = _remember(cli.store, 'due but unexecuted by status')
    assert cmd_forget(_args(target=record.id, yes=True)) == exit_codes.OK
    request = list_requests(cli.config)[0]
    assert request.execute_after == _NOW - timedelta(days=2) + FORGET_DELAY
    request_id = request.request_id
    capsys.readouterr()

    from daecore.memory.canonical.erasure_ledger import ErasureAuthority
    from daecore.sqlite_identity import semantic_database_digest

    with ErasureAuthority.open(
        cli.config.memory_root.parent, key_config=cli.config,
    ) as authority:
        before = semantic_database_digest(authority._conn)

    rc = cmd_forget(_args(target='status'))

    assert rc == exit_codes.OK
    out = capsys.readouterr().out
    assert request_id[:19] in out and request_id not in out
    assert 'waiting' in out and 'erases after' in out
    assert cli.store.get(record.id) is not None
    assert find_request(cli.config, request_id).status == 'pending'
    with ErasureAuthority.open(
        cli.config.memory_root.parent, key_config=cli.config,
    ) as authority:
        assert semantic_database_digest(authority._conn) == before


def test_status_json_lists_requests_and_named_lookup(cli, capsys):
    record = _remember(cli.store, 'status json')
    assert cmd_forget(_args(target=record.id, yes=True)) == exit_codes.OK
    request_id = list_requests(cli.config)[0].request_id
    capsys.readouterr()

    assert cmd_forget(_args(target='status', json=True)) == exit_codes.OK
    payload = _stdout_json(capsys)
    assert payload['ok'] is True
    assert payload['action'] == 'status'
    assert [row['request_id'] for row in payload['requests']] == [request_id]
    assert payload['requests'][0]['status'] == 'pending'

    assert cmd_forget(
        _args(target='status', request=request_id, json=True),
    ) == exit_codes.OK
    named = _stdout_json(capsys)
    assert [row['request_id'] for row in named['requests']] == [request_id]

    assert cmd_forget(
        _args(target='status', request='fg_' + '0' * 32, json=True),
    ) == exit_codes.FAILED
    missing = _stdout_json(capsys)
    assert missing['ok'] is False
    assert 'no forget request matches' in missing['error']


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


def test_undo_before_deadline_and_refusal_after_execution(cli, capsys):
    first = _remember(cli.store, 'undone in time')
    assert cmd_forget(_args(target=first.id, yes=True)) == exit_codes.OK
    first_request = list_requests(cli.config)[0].request_id
    capsys.readouterr()

    assert cmd_forget(_args(target='undo', request=first_request)) == exit_codes.OK
    assert find_request(cli.config, first_request).status == 'undone'
    assert MemoryStore(cli.config).get(first.id) is not None
    capsys.readouterr()

    second = _remember(cli.store, 'executed before undo')
    assert cmd_forget(_args(target=second.id, yes=True)) == exit_codes.OK
    second_request = list_requests(cli.config)[0].request_id
    capsys.readouterr()
    from daecore.memory.forget import execute_due_forgets

    with _sweep_authority():
        executed = execute_due_forgets(
            cli.config, now=datetime.now(tz=UTC) + FORGET_DELAY + timedelta(minutes=1),
        )
    assert [item.request_id for item in executed] == [second_request]

    rc = cmd_forget(_args(target='undo', request=second_request, json=True))
    assert rc == exit_codes.FAILED
    payload = _stdout_json(capsys)
    assert payload['ok'] is False
    assert 'cannot be undone' in payload['error']


def test_a_request_is_found_by_the_short_id_the_screen_shows(cli, monkeypatch, capsys):
    import daecore.memory.forget as forget_mod

    # Two ids that share their first 16 characters, so the screen must lengthen them to tell them apart.
    bodies = iter(['3f9c0d2e8a7b41c6' + '0' * 16, '3f9c0d2e8a7b41c6' + '1' * 16])
    monkeypatch.setattr(forget_mod, 'secrets', SimpleNamespace(token_hex=lambda _size: next(bodies)))
    first, second = _remember(cli.store, 'first erased'), _remember(cli.store, 'second erased')
    assert cmd_forget(_args(target=first.id, yes=True)) == exit_codes.OK
    capsys.readouterr()
    assert cmd_forget(_args(target=second.id, yes=True)) == exit_codes.OK
    out = ' '.join(capsys.readouterr().out.split())
    assert 'Until then, `daecore forget undo fg_3f9c0d2e8a7b41c61` cancels it.' in out

    assert cmd_forget(_args(target='status')) == exit_codes.OK
    listed = capsys.readouterr().out
    assert 'fg_3f9c0d2e8a7b41c60 ' in listed and 'fg_3f9c0d2e8a7b41c61 ' in listed

    # A start both share names neither; one too short names nothing.
    assert cmd_forget(_args(target='undo', request='fg_3f9c0d2e', json=True)) == exit_codes.FAILED
    assert 'fg_3f9c0d2e matches 2 forget requests; give more of the id: fg_3f9c' in _stdout_json(capsys)['error']
    assert cmd_forget(_args(target='undo', request='fg_3f9c', json=True)) == exit_codes.FAILED
    assert "'fg_3f9c' is not a forget request id" in _stdout_json(capsys)['error']

    assert cmd_forget(_args(target='undo', request='fg_3f9c0d2e8a7b41c60')) == exit_codes.OK
    assert find_request(cli.config, 'fg_3f9c0d2e8a7b41c6' + '0' * 16).status == 'undone'
    assert find_request(cli.config, 'fg_3f9c0d2e8a7b41c61').status == 'pending'
