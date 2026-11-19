"""Doctor judges the code reference checks from the records their rounds leave in the daemon's log."""
from daecore.assurance.providers import ObservationVerdict
from daecore.memory.assurance_provider import (
    CodeReferenceChecksProvider,
    RoundRecord,
    judge_round_records,
)

HOUR = 3600.0
NOW = 1_000_000_000.0
CLEAN = {'eligible': 3, 'judged': 3}
BLOCKED = {'eligible': 3, 'judged': 2, 'unstable': 1}
ENABLED = {'ws-a': 'Alpha', 'ws-b': 'Beta'}


def checked(at, *, unaccounted=0, **workspaces):
    return RoundRecord(at, 'code_references.round_checked',
                       workspaces={key.replace('_', '-'): value for key, value in workspaces.items()},
                       unaccounted=unaccounted)


def unfinished(at):
    return RoundRecord(at, 'code_references.round_unfinished')


def unjudged(at, workspace_id):
    return RoundRecord(at, 'code_references.workspace_unjudged', workspace_id=workspace_id)


def hourly(hours, make):
    """One round every hour, the last of them now."""
    return [record for hour in range(hours, -1, -1) for record in make(NOW - hour * HOUR)]


def judge(records, enabled=ENABLED):
    return judge_round_records(sorted(records, key=lambda record: record.at), enabled, NOW)


def test_ordinary_rounds_are_current_even_with_a_file_being_written_now_and_then():
    rounds = hourly(48, lambda at: [checked(at, ws_a=CLEAN, ws_b=BLOCKED if int(at / HOUR) % 5 else CLEAN)])
    reason, counts, named = judge(rounds)
    assert (reason, named) == ('code_reference_checks_current', ())
    assert counts == {'rounds': 25, 'unaccounted': 0, 'stalled': 0, 'unjudged_workspaces': 0, 'blocked_workspaces': 0}
    assert judge([])[0] == 'code_reference_checks_current'


def test_a_round_that_left_a_name_unaccounted_for_warns_for_a_day():
    rounds = hourly(30, lambda at: [checked(at, ws_a=CLEAN, ws_b=CLEAN)])
    lost = checked(NOW - 2 * HOUR + 1, unaccounted=1, ws_a={'eligible': 3, 'judged': 2}, ws_b=CLEAN)
    reason, counts, _named = judge([*rounds, lost])
    assert (reason, counts['unaccounted']) == ('code_reference_round_unaccounted', 1)
    older = checked(NOW - 25 * HOUR + 1, unaccounted=1, ws_a={'eligible': 3, 'judged': 2}, ws_b=CLEAN)
    assert judge([*rounds, older])[0] == 'code_reference_checks_current'


def test_rounds_that_stop_finishing_warn_after_three_hours_of_running_and_not_before():
    both = {'ws_a': CLEAN, 'ws_b': CLEAN}
    stalled = [checked(NOW - 3 * HOUR, **both), *(unfinished(NOW - hour * HOUR) for hour in (2, 1, 0))]
    assert judge(stalled)[0] == 'code_reference_rounds_unfinished'
    early = [checked(NOW - 2.5 * HOUR, **both), unfinished(NOW - 1.5 * HOUR), unfinished(NOW - 0.5 * HOUR)]
    assert judge(early)[0] == 'code_reference_checks_current'
    # Retries five minutes apart for a quarter of an hour are not three rounds.
    retries = [checked(NOW - 20 * 60, **both), *(unfinished(NOW - step * 300) for step in (3, 2, 1, 0))]
    assert judge(retries)[0] == 'code_reference_checks_current'
    # A daemon asleep since its last finished round missed nothing.
    assert judge([checked(NOW - 10 * HOUR, **both), unfinished(NOW)])[0] == 'code_reference_checks_current'
    # With no finished round in the log at all, running time counts from its first record.
    assert judge([unfinished(NOW - hour * HOUR) for hour in (3, 2, 1, 0)])[0] == 'code_reference_rounds_unfinished'


def test_a_project_unchecked_for_a_day_of_running_warns_and_names_it():
    def alpha_only(hours):
        return hourly(hours, lambda at: [checked(at, ws_a=CLEAN), unjudged(at, 'ws-b')])

    # Two finished rounds without Beta are no warning; a day of them is.
    assert judge(alpha_only(1))[0] == 'code_reference_checks_current'
    reason, counts, named = judge(alpha_only(24))
    assert (reason, named, counts['unjudged_workspaces']) == ('code_reference_workspace_unjudged', ('Beta',), 1)
    # Rounds more than a day apart, the daemon asleep between, are not a day of running.
    asleep = [checked(NOW - 30 * HOUR, ws_a=CLEAN), unjudged(NOW - 30 * HOUR, 'ws-b'),
              checked(NOW, ws_a=CLEAN), unjudged(NOW, 'ws-b')]
    assert judge(asleep)[0] == 'code_reference_checks_current'
    # A disabled or removed project is not checked at all, and one just added has no record yet.
    assert judge(alpha_only(24), enabled={'ws-a': 'Alpha'})[0] == 'code_reference_checks_current'
    added = hourly(24, lambda at: [checked(at, ws_a=CLEAN)])
    assert judge(added, enabled={'ws-a': 'Alpha', 'ws-c': 'Gamma'})[0] == 'code_reference_checks_current'
    # A project judged once and then unavailable for a day of running warns from that last judgment.
    lapsed = [checked(NOW - 25 * HOUR, ws_a=CLEAN, ws_b=CLEAN), *alpha_only(24)]
    assert judge(lapsed)[2] == ('Beta',)


def test_files_being_written_through_a_whole_day_of_rounds_warn_and_name_the_project():
    day = hourly(24, lambda at: [checked(at, ws_a=BLOCKED, ws_b=CLEAN)])
    reason, counts, named = judge(day)
    assert (reason, named, counts['blocked_workspaces']) == ('code_reference_files_unstable', ('Alpha',), 1)
    # One round of the day judged everything it observed.
    assert judge([*day[:-1], checked(NOW, ws_a=CLEAN, ws_b=CLEAN)])[0] == 'code_reference_checks_current'
    # Two hours of running, blocked throughout, are not a day of it.
    assert judge(hourly(2, lambda at: [checked(at, ws_a=BLOCKED, ws_b=CLEAN)]))[0] == 'code_reference_checks_current'


def test_the_provider_judges_the_records_the_daemon_log_holds():
    from daecore.memory.assurance import assurance_declarations
    from daecore.observability.event_log import append_daemon_event
    from daecore.paths import home

    health = next(contract for contract in assurance_declarations().health_contracts
                  if contract.provider_id == CodeReferenceChecksProvider.provider_id)
    provider = CodeReferenceChecksProvider(home(), workspaces=lambda: {'ws-a': 'Alpha'})
    assert provider.observe(health).reason_code == 'code_reference_checks_current'
    append_daemon_event('code_references.round_checked', 'warn',
                        workspaces={'ws-a': {'eligible': 2, 'judged': 1}}, unaccounted=1)
    result = provider.observe(health)
    assert (result.verdict, result.reason_code, result.counts['unaccounted']) == (
        ObservationVerdict.WARN, 'code_reference_round_unaccounted', 1)

    def unreadable():
        raise ValueError('the registry could not be read')

    blind = CodeReferenceChecksProvider(home(), workspaces=unreadable)
    assert blind.observe(health).reason_code == 'code_reference_records_unavailable'
