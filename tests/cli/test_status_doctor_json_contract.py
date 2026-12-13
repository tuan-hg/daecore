"""Machine contracts for the one-shot status and diagnosis surfaces."""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from unittest import mock

import daecore.cli.commands.status as status_command
from daecore import exit_codes, term, time_utils
from daecore.status.snapshot import STATUS_TIMES
from tests._helpers.status import status_snapshot


def _run_json(fn, args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = fn(args)
    return code, json.loads(buffer.getvalue())


def _status_args(**overrides):
    values = {"json": True}
    values.update(overrides)
    return Namespace(**values)


def test_status_json_reports_the_observed_total_in_both_views(tmp_path) -> None:
    import os
    from dataclasses import replace

    from daecore.status.process_memory import measure_process_memory
    from tests._helpers.processes import publish_service

    publish_service()
    memory = measure_process_memory(os.getpid(), tmp_path)
    assert memory['service']['private_bytes'] > 0
    snapshot = status_snapshot()
    current = replace(snapshot, daemon=replace(snapshot.daemon, process_memory=memory))
    with mock.patch.object(status_command, 'build_status_snapshot', return_value=current):
        for verbose in (False, True):
            code, reply = _run_json(status_command.cmd_status, _status_args(verbose=verbose))
            assert code == exit_codes.OK
            assert reply['schema_version'] == 28
            assert reply['daemon']['process_memory']['total'] == memory['total']


def test_status_json_is_one_versioned_snapshot() -> None:
    snapshot = status_snapshot()
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ):
        code, payload = _run_json(status_command.cmd_status, _status_args())

    assert code == exit_codes.OK
    # The snapshot as built, its times shown in the machine's calendar.
    expected = json.loads(json.dumps(time_utils.shown_times(snapshot.as_dict(), STATUS_TIMES, time_utils.calendar())))
    assert payload == {
        **expected,
        "schema_version": 28,
        "ok": True,
    }
    assert payload['live_updates'] == {}
    assert "residency" not in payload
    assert set(payload) == {
        'schema_version', 'ok', 'daemon', 'runtime', 'sync', 'workspace',
        'workspaces', 'index', 'models', 'background_tasks', 'maintenance',
        'current_operation', 'degradation', 'daecore_home', 'memory_store_present',
        'inventory', 'observed_at', 'operations', 'live_updates', 'version', 'resources', 'tool_usage',
        'settings', 'old_folder', 'last_update', 'startup_block', 'acceleration_check',
    }
    assert payload['workspaces'] == []


def test_status_json_lists_each_retained_file_only_with_verbose(tmp_path) -> None:
    from dataclasses import replace

    from daecore.artifact_observation import ArtifactObservation

    blocked, kept = (ArtifactObservation(
        path=str(tmp_path / name), owner='runtimes', role='retained_runtime', identity=name, purpose='Environment',
        compatibility_reason='No code was executed.', retention_reason='Selected by a rollback pointer.',
        next_action='Review it.', blockers=blockers).as_dict()
        for name, blockers in (('old', ('Reader held.',)), ('current', ())))
    artifacts = {'state': 'available', 'observed_at': '2026-10-20T10:00:00+00:00',
                 'items': [blocked, kept], 'issues': []}
    snapshot = replace(status_snapshot(), resources={'artifacts': artifacts})
    with mock.patch('daecore.cli.commands.status.build_status_snapshot', return_value=snapshot):
        _, compact = _run_json(status_command.cmd_status, _status_args())
        _, detailed = _run_json(status_command.cmd_status, _status_args(verbose=True))
    # Agents reading status pay for every byte; the per-file list waits for -v.
    assert compact['resources']['artifacts'] == {
        'state': 'available', 'observed_at': compact['resources']['artifacts']['observed_at'], 'issues': [],
        'files': 2, 'needs_attention': 1}
    assert [row['identity'] for row in detailed['resources']['artifacts']['items']] == ['old', 'current']


def test_status_json_includes_the_recorded_failure_reason(tmp_path) -> None:
    from dataclasses import replace

    from daecore.observability.event_log import append_event
    from daecore.observability.usage import read_usage

    assert append_event(tmp_path / 'mcp_events.jsonl', 'read_audit', 'warn',
                        tool='inspect', outcome='error', code='rate_limited', duration_ms=6.2)
    snapshot = replace(status_snapshot(), tool_usage=read_usage(tmp_path))
    with mock.patch('daecore.cli.commands.status.build_status_snapshot', return_value=snapshot):
        code, payload = _run_json(status_command.cmd_status, _status_args())
    assert code == exit_codes.OK and payload['ok']  # A past failed call is not a current service failure.
    recent = payload['tool_usage']['recent']
    assert recent['calls'] == recent['errors'] == 1
    assert recent['error_groups'] == [{'tool': 'inspect', 'code': 'rate_limited', 'calls': 1}]
    assert recent['errors_omitted'] == 0


def test_status_json_shows_its_times_in_local_time(monkeypatch) -> None:
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    snapshot = status_snapshot()
    with mock.patch('daecore.cli.commands.status.build_status_snapshot', return_value=snapshot):
        _, payload = _run_json(status_command.cmd_status, _status_args())
    # An epoch number shows as the local time it names; the snapshot keeps the number.
    assert payload['index']['last_flip'] == '1969-12-31T19:00:42-05:00'
    assert snapshot.index.last_flip == 42.0


def test_status_json_shows_every_nested_time_in_local_time(monkeypatch) -> None:
    from dataclasses import replace
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    # The same instant as UTC text and as epoch seconds, wherever status carries one.
    at, epoch = '2026-10-22T02:52:00+00:00', 1792637520.0
    base = status_snapshot()
    deadlines = {'missing_since': epoch, 'removal_eligible_after': epoch}
    snapshot = replace(
        base, observed_at=at, workspaces=(dict(deadlines),), maintenance={'frozen_at': at},
        daemon=replace(base.daemon, started_at=epoch, execution_profile={
            'verification': {'verified_at': at}, 'acceleration_unfinished': {'recorded_at': at},
            'pending': {'recorded_at': at}, 'suspect': {'embedder': {'recorded_at': at}},
            'provider_circuits': {'cuda': {'degradation': {'recorded_at': at}}}}),
        background_tasks={'failed_tasks': {'artifact_prune': {'failed_at': epoch, 'retry_at': epoch}}},
        inventory={name: {**section, 'observed_at': at} for name, section in base.inventory.items()},
        operations={'recent': [{'recorded_at': at}], 'last': {'update': {'recorded_at': at}}},
        resources={'disk': {'observed_at': at}},
        tool_usage={'started_at': epoch, 'observed_at': epoch, 'recent': {'last_call': {'at': epoch}}},
        live_updates={'corpus': {'index_rebuild': {'started_at': epoch}, 'pause': {'latched_at': at},
                                 'pauses': [{'latched_at': at}]},
                      'workspace_lifecycle': {'workspaces': [dict(deadlines)]}},
    )
    with mock.patch('daecore.cli.commands.status.build_status_snapshot', return_value=snapshot):
        _, payload = _run_json(status_command.cmd_status, _status_args())
    daemon, profile, usage, corpus = (payload['daemon'], payload['daemon']['execution_profile'],
                                      payload['tool_usage'], payload['live_updates']['corpus'])
    shown = [
        payload['observed_at'], daemon['started_at'], profile['verification']['verified_at'],
        profile['acceleration_unfinished']['recorded_at'], profile['pending']['recorded_at'],
        profile['suspect']['embedder']['recorded_at'], profile['provider_circuits']['cuda']['degradation']['recorded_at'],
        *payload['workspaces'][0].values(), *payload['background_tasks']['failed_tasks']['artifact_prune'].values(),
        payload['maintenance']['frozen_at'], payload['inventory']['memory']['observed_at'],
        payload['inventory']['corpus']['observed_at'], payload['operations']['recent'][0]['recorded_at'],
        payload['operations']['last']['update']['recorded_at'], payload['resources']['disk']['observed_at'],
        usage['started_at'], usage['observed_at'], usage['recent']['last_call']['at'],
        corpus['index_rebuild']['started_at'], corpus['pause']['latched_at'], corpus['pauses'][0]['latched_at'],
        *payload['live_updates']['workspace_lifecycle']['workspaces'][0].values(),
    ]
    assert len(shown) == 25 and set(shown) == {'2026-10-21T21:52:00-05:00'}


def test_status_json_failure_stays_one_parseable_object() -> None:
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        side_effect=RuntimeError("workspace registry unreadable"),
    ):
        code, payload = _run_json(status_command.cmd_status, _status_args())

    assert code == exit_codes.FAILED
    assert payload == {
        "error": "workspace registry unreadable",
        "ok": False,
        "schema_version": 28,
    }


def test_status_human_view_uses_the_same_snapshot(capsys) -> None:
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=status_snapshot(),
    ), mock.patch.object(
        term,
        "summary",
        wraps=term.summary,
    ) as summary:
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    text = ' '.join(output.split())
    assert code == exit_codes.OK
    assert "Daecore status" in output
    assert "address 127.0.0.1:7424" in text
    assert "search index rebuild pending" in text
    assert "workspace here repo · enabled" in text
    assert "usable memories" in output
    assert summary.call_args.kwargs["ok"] is True


def test_status_human_view_does_not_call_an_unreadable_sentinel_enabled(
    capsys,
) -> None:
    from dataclasses import replace

    snapshot = status_snapshot()
    snapshot = replace(
        snapshot,
        workspace=replace(
            snapshot.workspace,
            user_disabled=False,
            user_sentinel_state="indeterminate",
        ),
        degradation=("user_disable_state_unreadable",),
    )
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ), mock.patch.object(
        term,
        "summary",
        wraps=term.summary,
    ) as summary:
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    text = ' '.join(output.split())
    assert code == exit_codes.OK
    assert "scope unavailable" in text and "repo · on/off state unknown" in text
    assert "the on/off state cannot be read" in output
    assert "usable memories" in output
    assert summary.call_args.kwargs["ok"] is None


def test_status_human_view_names_failed_recall_readiness(capsys) -> None:
    from dataclasses import replace

    snapshot = status_snapshot()
    snapshot = replace(
        snapshot,
        daemon=replace(
            snapshot.daemon,
            recall_ready=False,
            readiness={"phase": "failed", "posture": None},
        ),
    )
    with mock.patch(
        'daecore.cli.commands.status.build_status_snapshot',
        return_value=snapshot,
    ):
        code = status_command.cmd_status(_status_args(json=False, verbose=True))

    output = capsys.readouterr().out
    assert code == exit_codes.OK
    assert "unavailable" in output
    assert "warming" not in output
