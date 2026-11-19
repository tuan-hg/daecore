"""Doctor judges the code reference checks from what the daemon's log says about them."""
import json
from datetime import UTC, datetime
from types import SimpleNamespace

from daecore.assurance.providers import ObservationVerdict
from daecore.memory.assurance_provider import (
    CodeReferenceChecksProvider,
    judge_check_history,
    read_check_history,
)

HOUR = 3600.0
NOW = 1_000_000_000.0
CLEAN = {'eligible': 3, 'judged': 3}
BLOCKED = {'eligible': 3, 'judged': 2, 'unstable': 1}
BOTH = {'ws_a': CLEAN, 'ws_b': CLEAN}
ENABLED = {'ws-a': 'Alpha', 'ws-b': 'Beta'}
CURRENT = 'code_reference_checks_current'


def line(at, kind, **fields):
    return {'timestamp': datetime.fromtimestamp(at, UTC).isoformat(), 'kind': kind, 'level': 'info', **fields}


def work(start, end):
    """The daemon's own background work, every five minutes from ``start`` through ``end``."""
    return [line(at, 'operation.completed', operation_type='daecore.background.artifact_prune',
                 operation_correlation_id=f'op-{at}', operation_initiator='scheduler', operation_posture='live')
            for at in (start + step * 300 for step in range(int((end - start) // 300) + 1))]


def checked(at, *, unaccounted=0, **workspaces):
    return line(at, 'code_references.round_checked', unaccounted=unaccounted,
                workspaces={key.replace('_', '-'): value for key, value in workspaces.items()})


def unfinished(at, reason='cancelled'):
    return line(at, 'code_references.round_unfinished', reason=reason)


def unjudged(at, workspace_id):
    # A round names a workspace it could not judge just before the record that ends it.
    return line(at - 0.5, 'code_references.workspace_unjudged', workspace_id=workspace_id,
                reason='workspace_unavailable')


def started(at):
    return line(at, 'lifecycle.boot_stage', pid=1, stage='config_load', duration_ms=1.0)


def stopped(at):
    return line(at, 'lifecycle.stopped', pid=1, reason='stop request', version='0', runtime_fingerprint='0')


def hourly(hours, make):
    """One round every hour, the last of them now."""
    return [row for hour in range(hours, -1, -1) for row in make(NOW - hour * HOUR)]


def stamp(row):
    return datetime.fromisoformat(row['timestamp']).timestamp()


def write_log(home, rows, name='daemon_events.jsonl'):
    home.mkdir(parents=True, exist_ok=True)
    (home / name).write_text(''.join(json.dumps(row) + '\n' for row in sorted(rows, key=stamp)), encoding='utf-8')


def judge(home, rows, enabled=ENABLED, *, awake=True):
    """Judge a log holding ``rows`` and, while ``awake``, the daemon's work from the first of them until now."""
    first = min(map(stamp, rows), default=NOW)
    write_log(home, [*rows, *(work(first, NOW) if awake else ())])
    return judge_check_history(read_check_history(home, now=NOW), enabled, NOW)


def health_contract():
    from daecore.memory.assurance import assurance_declarations

    return next(contract for contract in assurance_declarations().health_contracts
                if contract.provider_id == CodeReferenceChecksProvider.provider_id)


def test_ordinary_rounds_are_current_even_with_a_file_being_written_now_and_then(tmp_path):
    rounds = hourly(48, lambda at: [checked(at, ws_a=CLEAN, ws_b=BLOCKED if int(at / HOUR) % 5 else CLEAN)])
    reason, counts, details = judge(tmp_path, rounds)
    assert (reason, details) == (CURRENT, ())
    assert counts == {'rounds': 25, 'unaccounted': 0, 'stalled': 0, 'unjudged_workspaces': 0, 'blocked_workspaces': 0}
    assert judge(tmp_path, [])[0] == CURRENT
    assert judge_check_history(read_check_history(tmp_path / 'no-log', now=NOW), ENABLED, NOW)[0] == CURRENT


def test_a_round_that_left_a_name_unaccounted_for_warns_for_a_day(tmp_path):
    rounds = hourly(30, lambda at: [checked(at, **BOTH)])
    lost = checked(NOW - 2 * HOUR + 1, unaccounted=1, ws_a={'eligible': 3, 'judged': 2}, ws_b=CLEAN)
    reason, counts, _details = judge(tmp_path, [*rounds, lost])
    assert (reason, counts['unaccounted']) == ('code_reference_round_unaccounted', 1)
    older = checked(NOW - 25 * HOUR + 1, unaccounted=1, ws_a={'eligible': 3, 'judged': 2}, ws_b=CLEAN)
    assert judge(tmp_path, [*rounds, older])[0] == CURRENT


def test_rounds_that_stop_finishing_warn_after_three_hours_of_running_and_not_before(tmp_path):
    stalled = [checked(NOW - 3 * HOUR, **BOTH), *(unfinished(NOW - hour * HOUR) for hour in (2, 1, 0))]
    reason, _counts, details = judge(tmp_path, stalled)
    assert reason == 'code_reference_rounds_unfinished'
    assert len(details) == 1 and details[0].startswith('The latest check was cancelled')
    early = [checked(NOW - 2.5 * HOUR, **BOTH), unfinished(NOW - 1.5 * HOUR), unfinished(NOW - 0.5 * HOUR)]
    assert judge(tmp_path, early)[0] == CURRENT
    # Retries five minutes apart for a quarter of an hour are not three hours.
    retries = [checked(NOW - 20 * 60, **BOTH), *(unfinished(NOW - step * 300) for step in (3, 2, 1, 0))]
    assert judge(tmp_path, retries)[0] == CURRENT
    # A daemon asleep since its last finished round missed nothing.
    assert judge(tmp_path, [checked(NOW - 10 * HOUR, **BOTH), unfinished(NOW)], awake=False)[0] == CURRENT
    # With no finished round in the log, running time counts from the first round that ended.
    assert judge(tmp_path, [unfinished(NOW - hour * HOUR) for hour in (3, 2, 1, 0)])[0] == (
        'code_reference_rounds_unfinished')


def test_a_check_that_falls_silent_while_the_daemon_works_warns(tmp_path):
    # The daemon kept working for ten hours after its last finished round, and no round ended since.
    assert judge(tmp_path, [checked(NOW - 10 * HOUR, **BOTH)]) == (
        'code_reference_rounds_unfinished',
        {'rounds': 1, 'unaccounted': 0, 'stalled': 1, 'unjudged_workspaces': 0, 'blocked_workspaces': 0}, ())


def test_short_daemon_sessions_are_not_hours_of_running(tmp_path):
    for clean_stop in (True, False):
        rows = [checked(NOW - 10 * HOUR, **BOTH)]
        # Four sessions an hour apart, each stopped, or ended without a stop record, during its round.
        for hour in (4, 3, 2, 1):
            begin = NOW - hour * HOUR
            rows += [started(begin), *work(begin + 60, begin + 360), unfinished(begin + 400),
                     *([stopped(begin + 420)] if clean_stop else [])]
        assert judge(tmp_path, rows, awake=False)[0] == CURRENT


def test_records_from_before_the_checks_kept_rounds_are_no_history(tmp_path):
    # An older release named unjudged workspaces but never recorded a round's end.
    assert judge(tmp_path, hourly(30, lambda at: [unjudged(at, 'ws-b')])) == (
        CURRENT, {'rounds': 0, 'unaccounted': 0, 'stalled': 0, 'unjudged_workspaces': 0, 'blocked_workspaces': 0},
        ())


def test_a_project_unchecked_for_a_day_of_running_warns_and_names_it(tmp_path):
    def alpha_only(hours):
        return hourly(hours, lambda at: [checked(at, ws_a=CLEAN), unjudged(at, 'ws-b')])

    # Two finished rounds without Beta are no warning; a day of them is.
    assert judge(tmp_path, alpha_only(1))[0] == CURRENT
    reason, counts, details = judge(tmp_path, alpha_only(24))
    assert (reason, details, counts['unjudged_workspaces']) == ('code_reference_workspace_unjudged', ('Beta',), 1)
    # Rounds more than a day apart, the daemon asleep between, are not a day of running.
    asleep = [checked(NOW - 30 * HOUR, ws_a=CLEAN), unjudged(NOW - 30 * HOUR, 'ws-b'),
              checked(NOW, ws_a=CLEAN), unjudged(NOW, 'ws-b')]
    assert judge(tmp_path, asleep, awake=False)[0] == CURRENT
    # A disabled or removed project is not checked at all, and one just added has no record yet.
    assert judge(tmp_path, alpha_only(24), enabled={'ws-a': 'Alpha'})[0] == CURRENT
    added = hourly(24, lambda at: [checked(at, ws_a=CLEAN)])
    assert judge(tmp_path, added, enabled={'ws-a': 'Alpha', 'ws-c': 'Gamma'})[0] == CURRENT
    # A project judged once and then unavailable for a day of running warns from that last judgment.
    lapsed = [checked(NOW - 25 * HOUR, **BOTH), *alpha_only(24)]
    assert judge(tmp_path, lapsed)[2] == ('Beta',)


def test_a_project_re_enabled_after_a_day_starts_its_day_again(tmp_path):
    # Judged two days ago, then disabled for a day of rounds that do not name it, then enabled again and
    # not yet available.
    rows = [checked(NOW - 50 * HOUR, **BOTH),
            *(checked(NOW - hour * HOUR, ws_a=CLEAN) for hour in range(48, 1, -1)),
            *hourly(1, lambda at: [checked(at, ws_a=CLEAN), unjudged(at, 'ws-b')])]
    assert judge(tmp_path, rows)[0] == CURRENT


def test_files_being_written_through_a_whole_day_of_rounds_warn_and_name_the_project(tmp_path):
    day = hourly(24, lambda at: [checked(at, ws_a=BLOCKED, ws_b=CLEAN)])
    reason, counts, details = judge(tmp_path, day)
    assert (reason, details, counts['blocked_workspaces']) == ('code_reference_files_unstable', ('Alpha',), 1)
    # One round of the day judged everything it observed.
    assert judge(tmp_path, [*day[:-1], checked(NOW, **BOTH)])[0] == CURRENT
    # Two hours of running, blocked throughout, are not a day of it.
    assert judge(tmp_path, hourly(2, lambda at: [checked(at, ws_a=BLOCKED, ws_b=CLEAN)]))[0] == CURRENT
    # A project added after a day of clean rounds elsewhere does not inherit that day.
    added = [*hourly(24, lambda at: [checked(at, ws_a=CLEAN)])[:-1], checked(NOW, ws_a=CLEAN, ws_b=BLOCKED)]
    assert judge(tmp_path, added)[0] == CURRENT


def test_older_log_generations_are_read_only_as_far_as_the_rules_look(tmp_path):
    # The newest generations hold nine hours; a round that lost a name 20 hours ago is two back.
    write_log(tmp_path, [*work(NOW - 22 * HOUR, NOW - 10 * HOUR),
                         checked(NOW - 20 * HOUR, unaccounted=1, ws_a={'eligible': 1}, ws_b=CLEAN)],
              name='daemon_events.jsonl.2')
    write_log(tmp_path, [*work(NOW - 10 * HOUR, NOW - 2 * HOUR), checked(NOW - 3 * HOUR, **BOTH)],
              name='daemon_events.jsonl.1')
    write_log(tmp_path, [*work(NOW - 2 * HOUR, NOW), checked(NOW - HOUR, **BOTH)])
    history = read_check_history(tmp_path, now=NOW)
    assert judge_check_history(history, ENABLED, NOW)[0] == 'code_reference_round_unaccounted'
    # Once the newest holds a round that ended and more than a day of running, older ones are not read.
    write_log(tmp_path, [*work(NOW - 30 * HOUR, NOW), *hourly(30, lambda at: [checked(at, **BOTH)])])
    write_log(tmp_path, [checked(NOW - 40 * HOUR, unaccounted=1, ws_a=None)], name='daemon_events.jsonl.1')
    assert judge_check_history(read_check_history(tmp_path, now=NOW), ENABLED, NOW)[0] == CURRENT


def test_the_provider_judges_the_records_the_daemon_log_holds():
    from daecore.observability.event_log import append_daemon_event
    from daecore.paths import home

    provider = CodeReferenceChecksProvider(home(), workspaces=lambda: {'ws-a': 'Alpha'})
    assert provider.observe(health_contract()).reason_code == CURRENT
    append_daemon_event('code_references.round_checked', 'warn',
                        workspaces={'ws-a': {'eligible': 2, 'judged': 1}}, unaccounted=1)
    result = provider.observe(health_contract())
    assert (result.verdict, result.reason_code, result.counts['unaccounted']) == (
        ObservationVerdict.WARN, 'code_reference_round_unaccounted', 1)

    def unreadable():
        raise ValueError('the registry could not be read')

    blind = CodeReferenceChecksProvider(home(), workspaces=unreadable)
    assert blind.observe(health_contract()).reason_code == 'code_reference_records_unavailable'


def test_a_record_that_cannot_be_judged_makes_the_records_unavailable(tmp_path):
    # The event schema checks only that `workspaces` is a map; a map of something else must not crash Doctor.
    write_log(tmp_path, [*work(NOW - HOUR, NOW), checked(NOW - HOUR, ws_a=CLEAN, ws_b=None)])
    provider = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED,
                                           clock=lambda: datetime.fromtimestamp(NOW, UTC))
    result = provider.observe(health_contract())
    assert (result.verdict, result.reason_code) == (ObservationVerdict.WARN, 'code_reference_records_unavailable')


def test_other_lines_that_cannot_be_read_are_skipped(tmp_path):
    write_log(tmp_path, [*work(NOW - 2 * HOUR, NOW), checked(NOW - HOUR, **BOTH)])
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as log:
        # The event-schema check reports these; they say nothing about the code reference checks.
        log.write('not json\n[1, 2]\n{"kind": 5}\n')
        log.write(json.dumps(line(NOW, 'operation.started', operation_initiator=['scheduler'])) + '\n')
    assert judge_check_history(read_check_history(tmp_path, now=NOW), ENABLED, NOW)[0] == CURRENT


def test_doctor_reads_the_registry_of_the_home_it_examines(tmp_path, monkeypatch):
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    examined, ambient = tmp_path / 'examined', tmp_path / 'ambient'
    for home, workspace_id, name in ((examined, 'ws-examined', 'Examined'), (ambient, 'ws-ambient', 'Ambient')):
        home.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(home))
        register_workspace(WorkspaceEntry(workspace_id=workspace_id, display_name=name,
                                          root_path=str(tmp_path / workspace_id)))
    # This process's home is the other one; the examined home's project went a day unchecked.
    write_log(examined, [*work(NOW - 25 * HOUR, NOW),
                         *hourly(24, lambda at: [checked(at), unjudged(at, 'ws-examined')])])
    provider = CodeReferenceChecksProvider(examined, clock=lambda: datetime.fromtimestamp(NOW, UTC))
    result = provider.observe(health_contract())
    assert (result.reason_code, result.details) == ('code_reference_workspace_unjudged', ('Examined',))


def test_a_line_written_while_doctor_runs_leaves_the_check_subject_unchanged(tmp_path, monkeypatch):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    write_log(tmp_path, work(NOW - HOUR, NOW))
    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=tmp_path, config=SimpleNamespace(resources=ResourcesConfig(), index_path=tmp_path / 'index.db'),
        master=SimpleNamespace(key=b'k' * 32), ledger=SimpleNamespace(), catalog=catalog,
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )
    provider = providers.campaign.require(CodeReferenceChecksProvider.provider_id)
    health = catalog.health_contracts['memory.code-references.health']
    before = provider.plan(health).identity_digest
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(line(NOW, 'operation.started', operation_initiator='scheduler')) + '\n')
    assert provider.plan(health).identity_digest == before
    # A registry change does change what the check judges.
    register_workspace(WorkspaceEntry(workspace_id='ws-new', display_name='New', root_path=str(tmp_path / 'new')))
    assert provider.plan(health).identity_digest != before
