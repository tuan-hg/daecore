"""Doctor reads the code reference checks from the one record each check leaves in the daemon's log."""
import json
from datetime import UTC, datetime
from types import SimpleNamespace

from daecore.assurance.providers import ObservationVerdict
from daecore.memory.assurance_provider import (
    CodeReferenceChecksProvider,
    read_round_records,
    summarize_round_records,
)

CLEAN = {'eligible': 3, 'concluded': 3}
BLOCKED = {'eligible': 3, 'concluded': 2, 'unstable': 1}
BOTH = {'ws_a': CLEAN, 'ws_b': CLEAN}
ENABLED = {'ws-a': 'Alpha', 'ws-b': 'Beta'}
CURRENT = 'code_reference_checks_current'
STALLED = 'code_reference_rounds_unfinished'
UNCHECKED = 'code_reference_workspace_unchecked'
UNSTABLE = 'code_reference_files_unstable'
# The hourly check's own fixtures: a registered workspace with a published index, and no memory store.
pytest_plugins = ('tests.daemon.test_name_observation',)


def checked(*, unaccounted=None, unchecked=(), stuck=None, **workspaces):
    """A finished check's record: the workspaces it checked, those it could not, and per workspace the names a
    file being written blocked through 24 published checks in a row (``stuck``). Given ``unaccounted``, the net
    count discrepancy, it is a record written before release 2, which counted no blocked names."""
    return {'kind': 'code_references.round_checked', 'level': 'info',
            **({'stuck_unstable': stuck or {}} if unaccounted is None else {'unaccounted': unaccounted}),
            'unchecked': {workspace: {'reason': 'workspace_unavailable'} for workspace in unchecked},
            'workspaces': {key.replace('_', '-'): value for key, value in workspaces.items()}}


def unfinished(reason='cancelled'):
    # A check that must run again names the workspaces it could not check, none here; a refused one counts the
    # results it missed and those it did not expect.
    return {'kind': 'code_references.round_unfinished', 'level': 'info', 'reason': reason,
            **({'unchecked': {}} if reason == 'must_run_again' else {}),
            **({'missing': 1, 'unexpected': 0} if reason == 'unaccounted' else {})}


def refused():
    """A check whose staged results did not match the names it set out to check, so it published nothing."""
    return {**unfinished('unaccounted'), 'level': 'warn'}


def times(count, row):
    return [row] * count


def write_log(home, rows, name='daemon_events.jsonl', *, start=1_000_000_000):
    """Rows in the order given, an hour apart unless a row carries its own timestamp."""
    home.mkdir(parents=True, exist_ok=True)
    stamped = [{'timestamp': datetime.fromtimestamp(start + 3600 * index, UTC).isoformat(timespec='seconds'), **row}
               for index, row in enumerate(rows)]
    (home / name).write_text(''.join(json.dumps(row) + '\n' for row in stamped), encoding='utf-8')


def assess(home, rows, enabled=ENABLED):
    write_log(home, rows)
    return summarize_round_records(read_round_records(home), enabled)


def health_contract():
    from daecore.memory.assurance import assurance_declarations

    return next(contract for contract in assurance_declarations().health_contracts
                if contract.provider_id == CodeReferenceChecksProvider.provider_id)


def test_ordinary_checks_are_current_even_with_a_file_being_written_now_and_then(tmp_path):
    rows = [checked(ws_a=CLEAN, ws_b=BLOCKED if index % 5 else CLEAN) for index in range(48)]
    rows[10:12] = [unfinished(), unfinished('must_run_again')]
    assert assess(tmp_path, rows) == (CURRENT, {'finished_checks': 24, 'miscounted_checks': 0, 'unfinished_checks': 0,
                                               'unchecked_workspaces': 0, 'blocked_workspaces': 0}, ())


def test_before_any_check_ends_doctor_says_none_is_recorded(tmp_path):
    none_yet = ('code_reference_checks_not_recorded', {}, ())
    assert summarize_round_records(read_round_records(tmp_path / 'no-log'), ENABLED) == none_yet
    # Other lines, including the per-project notices an older release wrote, are no record of a check.
    notices = [{'kind': 'code_references.workspace_unjudged', 'level': 'warn', 'workspace_id': 'ws-b',
                'reason': 'workspace_unavailable'}, {'kind': 'operation.completed', 'level': 'info'}]
    assert assess(tmp_path, notices * 30) == none_yet
    provider = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED)
    result = provider.observe(health_contract())
    assert (result.verdict, result.reason_code) == (ObservationVerdict.PASS, 'code_reference_checks_not_recorded')


def test_a_refused_publication_warns_while_it_is_one_of_the_last_24_checks(tmp_path):
    reason, counts, _details = assess(tmp_path, [refused(), *times(23, checked(**BOTH))])
    assert (reason, counts['miscounted_checks'], counts['finished_checks']) == (
        'code_reference_round_unaccounted', 1, 23)
    # The next hourly check runs again, and any 24 checks since leave it behind, finished or not.
    assert assess(tmp_path, [refused(), *times(24, checked(**BOTH))])[0] == CURRENT
    assert assess(tmp_path, [refused(), *times(24, unfinished())])[0] == CURRENT
    # A record from before release 2 whose counts did not add up warns the same way.
    legacy = checked(unaccounted=1, ws_a={'eligible': 3, 'concluded': 2}, ws_b=CLEAN)
    assert assess(tmp_path, [legacy, *times(23, checked(**BOTH))])[0] == 'code_reference_round_unaccounted'
    assert assess(tmp_path, [legacy, *times(24, checked(**BOTH))])[0] == CURRENT


def test_checks_that_stop_finishing_warn_after_36_in_a_row(tmp_path):
    reason, counts, details = assess(tmp_path, [checked(**BOTH), *times(36, unfinished())])
    assert (reason, counts['unfinished_checks']) == (STALLED, 36)
    assert details == ('The latest check was cancelled, as a stop, an update or an index rebuild does.',)
    assert assess(tmp_path, [checked(**BOTH), *times(35, unfinished())])[0] == CURRENT
    # One finished check starts the count again, and a log with none counts from its first record.
    assert assess(tmp_path, [*times(30, unfinished()), checked(**BOTH), *times(30, unfinished())])[0] == CURRENT
    assert assess(tmp_path, [*times(35, unfinished()), unfinished('failed')])[2] == (
        'The latest check failed with an error; the daemon log names it.',)


def test_doctor_follows_the_order_the_daemon_wrote_not_the_clock(tmp_path):
    # A clock set back: the newest records carry the oldest times. The finished check written last ends
    # the run of unfinished ones, whatever its timestamp says.
    rows = [*times(36, unfinished()), checked(**BOTH)]
    write_log(tmp_path, rows[:-1], start=2_000_000_000)
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps({'timestamp': '2001-01-01T00:00:00+00:00', **rows[-1]}) + '\n')
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == CURRENT
    # And unfinished checks written after it count, however old they claim to be.
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as log:
        log.writelines(json.dumps({'timestamp': '2001-01-01T00:00:00+00:00', **unfinished()}) + '\n'
                       for _ in range(36))
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == STALLED


def test_a_project_no_finished_check_could_check_24_times_in_a_row_warns_and_names_it(tmp_path):
    alpha_only = checked(unchecked=('ws-b',), ws_a=CLEAN)
    assert assess(tmp_path, times(23, alpha_only))[0] == CURRENT
    reason, counts, details = assess(tmp_path, times(24, alpha_only))
    assert (reason, details, counts['unchecked_workspaces']) == (UNCHECKED, ('Beta',), 1)
    # Unfinished checks in between neither add to the count nor reset it.
    assert assess(tmp_path, [*times(12, alpha_only), *times(20, unfinished()), *times(12, alpha_only)])[0] == UNCHECKED
    # One check that could check it starts the count again.
    assert assess(tmp_path, [*times(12, alpha_only), checked(**BOTH), *times(12, alpha_only)])[0] == CURRENT
    # A disabled or removed project is not checked at all, and one just added has no record yet.
    assert assess(tmp_path, times(24, alpha_only), enabled={'ws-a': 'Alpha'})[0] == CURRENT
    added = times(24, checked(ws_a=CLEAN))
    assert assess(tmp_path, added, enabled={'ws-a': 'Alpha', 'ws-c': 'Gamma'})[0] == CURRENT


def test_a_re_enabled_project_starts_its_count_again(tmp_path):
    # Unchecked for a while, then disabled for checks that do not name it, then enabled again and still
    # not available.
    rows = [*times(20, checked(unchecked=('ws-b',), ws_a=CLEAN)), *times(30, checked(ws_a=CLEAN)),
            *times(23, checked(unchecked=('ws-b',), ws_a=CLEAN))]
    assert assess(tmp_path, rows)[0] == CURRENT


def test_a_name_blocked_through_24_published_checks_warns_until_a_check_reports_none(tmp_path):
    """Doctor counts names, not checks: the latest check naming a project says whether a name there stayed
    blocked by a file being written through 24 published checks in a row."""
    stuck = checked(ws_a=BLOCKED, ws_b=CLEAN, stuck={'ws-a': 1})
    reason, counts, details = assess(tmp_path, [checked(**BOTH), stuck])
    assert (reason, details, counts['blocked_workspaces']) == (UNSTABLE, ('Alpha',), 1)
    # A check that cannot read the project carries its count, and another blocked one keeps it.
    carried = checked(unchecked=('ws-a',), ws_b=CLEAN, stuck={'ws-a': 1})
    assert assess(tmp_path, [stuck, carried, stuck])[0] == UNSTABLE
    # A clean check clears it.
    assert assess(tmp_path, [stuck, checked(**BOTH)])[0] == CURRENT


def test_names_blocked_in_turn_and_records_before_release_2_do_not_warn(tmp_path):
    # Every check blocks some name, but never the same one 24 times in a row.
    assert assess(tmp_path, times(48, checked(ws_a=BLOCKED, ws_b=CLEAN)))[0] == CURRENT
    # Records written before release 2 counted held-back checks, not blocked names, and seed no count.
    assert assess(tmp_path, times(48, checked(unaccounted=0, ws_a=BLOCKED, ws_b=CLEAN)))[0] == CURRENT


def test_a_project_enabled_again_starts_without_a_blocked_name(tmp_path):
    stuck = checked(ws_a=BLOCKED, ws_b=CLEAN, stuck={'ws-a': 1})
    # Disabled for the latest check, then enabled again: nothing has checked it in this enabled period.
    assert assess(tmp_path, [stuck, checked(ws_b=CLEAN)])[0] == CURRENT
    assert assess(tmp_path, [stuck], enabled={'ws-b': 'Beta'})[0] == CURRENT


def test_a_stall_still_shows_under_a_miscount(tmp_path):
    from daecore.doctor.findings import detail_for_counts

    # A refusal among checks that keep ending unfinished: the stall's latest reason still shows.
    rows = [checked(**BOTH), *times(13, unfinished('must_run_again')), refused(),
            *times(22, unfinished('must_run_again'))]
    reason, counts, details = assess(tmp_path, rows)
    assert reason == 'code_reference_round_unaccounted'
    assert details[0].startswith('The latest check could not save its results')
    assert detail_for_counts(reason, counts) == (
        "1 recent check whose results did not match its names · 36 unfinished checks since the last finished one")


def test_a_project_both_held_back_and_then_unreadable_counts_as_both(tmp_path):
    from daecore.doctor.findings import detail_for_counts

    # A name stayed blocked, and the 24 finished checks since could not read the project, carrying that count.
    rows = [checked(ws_a=BLOCKED, ws_b=CLEAN, stuck={'ws-a': 1}),
            *times(24, checked(unchecked=('ws-a',), ws_b=CLEAN, stuck={'ws-a': 1}))]
    reason, counts, details = assess(tmp_path, rows)
    assert (reason, details) == (UNCHECKED, ('Alpha',))
    assert detail_for_counts(reason, counts) == (
        '1 project unchecked · 1 project with a name blocked by a file being written')


def test_every_record_the_check_writes_reads_back_the_same():
    from daecore.memory.name_state import CheckRecord, UncheckedReason, UnfinishedReason

    counts = {'ws-a': {'eligible': 4, 'concluded': 1, 'unstable': 1, 'out_of_view': 1, 'changed': 1},
              'ws-empty': {'eligible': 0}}
    skipped = [('ws-b', UncheckedReason.SCAN_INCOMPLETE, 'TraversalIncompleteError'),
               ('ws-c', UncheckedReason.WORKSPACE_UNAVAILABLE, None)]
    records = [CheckRecord.checked(counts, skipped), CheckRecord.checked(counts, skipped, {'ws-a': 2, 'ws-b': 1}),
               CheckRecord.checked({}, ()),
               *(CheckRecord.unfinished(reason) for reason in UnfinishedReason
                 if reason is not UnfinishedReason.UNACCOUNTED),
               CheckRecord.unfinished(UnfinishedReason.MUST_RUN_AGAIN, unchecked=skipped),
               CheckRecord.unfinished(UnfinishedReason.FAILED, detail='OSError'),
               CheckRecord.unfinished(UnfinishedReason.UNACCOUNTED, missing=2, unexpected=1)]
    for record in records:
        stored = json.loads(json.dumps({'kind': record.kind, **record.fields()}))
        assert CheckRecord.parse(stored['kind'], stored) == record


def test_every_way_a_check_can_end_unfinished_has_its_words(tmp_path):
    from daecore.memory.name_state import UnfinishedReason

    for reason in UnfinishedReason:
        _reason, _counts, details = assess(tmp_path, times(36, unfinished(str(reason))))
        assert details and details[0].startswith('The latest check'), reason


def test_no_corrupted_field_makes_doctor_fail(tmp_path):
    from daecore.memory.name_state import CheckRecord, UncheckedReason, UnfinishedReason

    skipped = [('ws-b', UncheckedReason.SCAN_INCOMPLETE, 'OSError')]
    bases = [CheckRecord.checked({'ws-a': {'eligible': 2, 'concluded': 1, 'unstable': 1}}, skipped),
             CheckRecord.unfinished(UnfinishedReason.FAILED, detail='OSError'),
             CheckRecord.unfinished(UnfinishedReason.MUST_RUN_AGAIN, unchecked=skipped),
             CheckRecord.unfinished(UnfinishedReason.UNACCOUNTED, missing=1, unexpected=2)]
    values = (None, True, -1, 1.5, '', 'x', [], {}, [1], {'x': 1})

    def mutants(fields):
        # Every field at every depth: replaced by each value of another kind, dropped, or joined by an unknown key.
        for key, value in fields.items():
            for other in values:
                yield {**fields, key: other}
            yield {name: kept for name, kept in fields.items() if name != key}
            if isinstance(value, dict):
                for inner in mutants(value):
                    yield {**fields, key: inner}
        yield {**fields, 'unknown': 1}

    provider = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED)
    tried = 0
    for base in bases:
        for fields in mutants(base.fields()):
            write_log(tmp_path, [{'kind': base.kind, 'level': 'info', **fields}])
            result = provider.observe(health_contract())
            assert result.verdict in (ObservationVerdict.PASS, ObservationVerdict.WARN), fields
            tried += 1
    # Every field of all four records, nested ones included, was tried.
    assert tried > 180


def test_a_record_that_contradicts_itself_cannot_clear_a_stall(tmp_path):
    # A finished check's record carrying an unfinished check's parts is no finished check.
    forged = {**checked(), 'reason': 'failed', 'detail': 'OSError'}
    write_log(tmp_path, [*times(36, unfinished()), forged])
    result = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED).observe(health_contract())
    assert result.reason_code == 'code_reference_records_unavailable'


def test_no_caller_can_build_a_record_that_contradicts_itself():
    import pytest

    from daecore.memory.name_state import CheckRecord, UncheckedReason, UnfinishedReason

    unreadable = [('ws-a', UncheckedReason.WORKSPACE_UNAVAILABLE, None)]
    for build in (lambda: CheckRecord.checked({'ws-a': {'eligible': 1, 'concluded': 1}}, unreadable),
                  lambda: CheckRecord.unfinished(UnfinishedReason.CANCELLED, unchecked=unreadable),
                  lambda: CheckRecord.unfinished(UnfinishedReason.CANCELLED, detail='OSError'),
                  lambda: CheckRecord.unfinished(UnfinishedReason.CANCELLED, missing=1),
                  lambda: CheckRecord.checked({'ws-a': {'eligible': 1}}, (), {'ws-gone': 1}),
                  lambda: CheckRecord.unfinished(UnfinishedReason.UNACCOUNTED)):
        with pytest.raises(ValueError):
            build()


def test_doctor_names_which_file_it_could_not_read(tmp_path):
    def unreadable():
        raise ValueError('the registry could not be read')

    write_log(tmp_path, [checked(**BOTH)])
    result = CodeReferenceChecksProvider(tmp_path, workspaces=unreadable).observe(health_contract())
    assert (result.reason_code, result.details) == (
        'code_reference_records_unavailable', ('The project list (workspaces.toml) could not be read.',))
    write_log(tmp_path, [{**checked(**BOTH), 'unaccounted': -1}])
    result = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED).observe(health_contract())
    assert result.details[0].startswith('The daemon log could not be read, or holds a check record')


def test_a_log_rotated_while_doctor_looks_is_still_read(tmp_path, monkeypatch):
    from daecore import path_lock
    from daecore.observability import rotate

    write_log(tmp_path, [checked(**BOTH)], name='daemon_events.jsonl.1')
    # The log's lock exists, as it does once the daemon has logged anything.
    with path_lock.serialized_path(tmp_path / 'daemon_events.jsonl'):
        pass
    listings, rotated_log_paths = [], rotate.rotated_log_paths

    def listed(base, **options):
        # The first look comes before the newest log was renamed, after the older ones were probed.
        listings.append(base)
        return () if len(listings) == 1 else rotated_log_paths(base, **options)

    monkeypatch.setattr(rotate, 'rotated_log_paths', listed)
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == CURRENT


def test_every_retained_generation_is_read_oldest_first(tmp_path):
    # The finished check and most of the unfinished ones are a generation behind the newest.
    write_log(tmp_path, [checked(**BOTH), *times(35, unfinished())], name='daemon_events.jsonl.1')
    write_log(tmp_path, [unfinished()])
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == STALLED
    write_log(tmp_path, [checked(**BOTH)])
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == CURRENT


def test_check_records_leave_the_writer_free_and_ignore_later_appends(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.observability import rotate

    log = tmp_path / 'daemon_events.jsonl'
    write_log(tmp_path, [checked(**BOTH)])
    decode = rotate.decode_line

    def during_decode(line):
        assert 'round_checked' in line  # A later line must not extend this scan.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(rotate.append_with_rotation, log, json.dumps(unfinished()) + '\n',
                        lock_timeout_seconds=0).result()
        return decode(line)

    with monkeypatch.context() as patch:
        patch.setattr(rotate, 'decode_line', during_decode)
        assert [record.finished for record in read_round_records(tmp_path)] == [True]
    assert [record.finished for record in read_round_records(tmp_path)] == [True, False]


def test_doctor_reads_what_the_hourly_check_writes(installed_workspace, tmp_path):
    from daecore.daemon_process import name_observation
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    config, home, _entry = installed_workspace
    register_workspace(WorkspaceEntry(workspace_id='ws-away', display_name='Away',
                                      root_path=str(tmp_path / 'away'), availability='missing'))
    # Adding the offline scope leaves the checked workspace's applied policy current.
    with (home / 'daecore.toml').open('a', encoding='utf-8') as settings:
        settings.write('\n[workspace."ws-away"]\n')
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert name_observation.name_observation_task(config)() is None
    (record,) = read_round_records(home)
    assert (record.finished, dict(record.workspaces), record.unchecked, record.miscounted) == (
        True, {'ws-names': {'eligible': 0}}, {'ws-away': ('workspace_unavailable', None)}, False)
    assert CodeReferenceChecksProvider(home).observe(health_contract()).reason_code == CURRENT


def test_the_provider_reads_the_records_the_daemon_log_holds():
    from daecore.observability.event_log import append_daemon_event
    from daecore.paths import home

    provider = CodeReferenceChecksProvider(home(), workspaces=lambda: {'ws-a': 'Alpha'})
    assert provider.observe(health_contract()).reason_code == 'code_reference_checks_not_recorded'
    append_daemon_event('code_references.round_unfinished', 'warn', reason='unaccounted', missing=1, unexpected=0)
    result = provider.observe(health_contract())
    assert (result.verdict, result.reason_code, result.counts['miscounted_checks']) == (
        ObservationVerdict.WARN, 'code_reference_round_unaccounted', 1)

    def unreadable():
        raise ValueError('the registry could not be read')

    blind = CodeReferenceChecksProvider(home(), workspaces=unreadable)
    assert blind.observe(health_contract()).reason_code == 'code_reference_records_unavailable'


def test_a_check_record_that_cannot_be_read_makes_the_records_unavailable(tmp_path):
    good = checked(**BOTH)
    # The event schema checks only the outer types; anything else must not crash Doctor or be guessed at.
    for broken in ({**good, 'workspaces': {'ws-a': None}}, {**good, 'unchecked': ['ws-b']},
                   {**good, 'unchecked': {'ws-b': 'workspace_unavailable'}}, {**good, 'unaccounted': -1},
                   {key: value for key, value in good.items() if key != 'unchecked'},
                   {key: value for key, value in unfinished().items() if key != 'reason'},
                   {**unfinished(), 'reason': 5}, {**unfinished(), 'reason': ''}, {**unfinished(), 'reason': 'paused'},
                   {**unfinished('failed'), 'detail': 7},
                   {**unfinished('must_run_again'), 'unchecked': {'ws-b': {'reason': 3}}},
                   {**good, 'unchecked': {'ws-b': {'reason': 'scan_incomplete', 'detail': None}}},
                   # One project cannot be both checked and not checked by one check.
                   {**good, 'unchecked': {'ws-a': {'reason': 'workspace_unavailable'}}},
                   # A reason of another type, a count the check never writes, or a reason it never gives.
                   {**unfinished(), 'reason': []}, {**unfinished(), 'reason': {}},
                   {**good, 'workspaces': {'ws-a': {}}}, {**good, 'workspaces': {'ws-a': {'eligible': 3, 'unstabl': 1}}},
                   {**good, 'unchecked': {'ws-c': {'reason': 'gone_fishing'}}},
                   {**unfinished(), 'unchecked': {}},
                   # Parts of the other kind of record, or a part the reason never carries.
                   {**good, 'reason': 'failed', 'detail': 'OSError'}, {**unfinished(), 'workspaces': {}},
                   {**unfinished(), 'detail': 'OSError'},
                   {key: value for key, value in unfinished('must_run_again').items() if key != 'unchecked'},
                   # A refusal names how many results it missed and did not expect, and only a refusal does.
                   {**refused(), 'missing': -1}, {key: value for key, value in refused().items() if key != 'unexpected'},
                   {**refused(), 'missing': 0, 'unexpected': 0}, {**unfinished(), 'missing': 1, 'unexpected': 0}):
        write_log(tmp_path, [good, broken])
        result = CodeReferenceChecksProvider(tmp_path, workspaces=lambda: ENABLED).observe(health_contract())
        assert (result.verdict, result.reason_code) == (
            ObservationVerdict.WARN, 'code_reference_records_unavailable'), broken


def test_other_lines_that_cannot_be_read_are_skipped(tmp_path):
    from tests._helpers.deep_json import undecodable_nesting

    too_deep = undecodable_nesting()
    write_log(tmp_path, times(2, checked(**BOTH)))
    with (tmp_path / 'daemon_events.jsonl').open('a', encoding='utf-8') as log:
        # The event-schema check reports these; they say nothing about the code reference checks.
        log.write('not json\n[1, 2]\n{"kind": 5}\n{"kind": "code_references.round_checked"\n'
                  '{"kind": ["code_references.round_checked"]}\n'
                  # Too deeply nested for the decoder.
                  + '{"kind": "code_references.round_checked", "x": ' + too_deep + '}\n')
    assert summarize_round_records(read_round_records(tmp_path), ENABLED)[0] == CURRENT


def test_doctor_states_what_it_counted():
    from daecore.doctor.findings import detail_for_counts, message_for_reason

    assert detail_for_counts(STALLED, {'unfinished_checks': 40}) == '40 unfinished checks since the last finished one'
    # The thresholds Doctor applies are the ones the messages name.
    assert '24' in message_for_reason(UNCHECKED) and '24' in message_for_reason(UNSTABLE)


def test_doctor_reads_the_registry_of_the_home_it_examines(tmp_path, monkeypatch):
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    examined, ambient = tmp_path / 'examined', tmp_path / 'ambient'
    for home, workspace_id, name in ((examined, 'ws-examined', 'Examined'), (ambient, 'ws-ambient', 'Ambient')):
        home.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(home))
        register_workspace(WorkspaceEntry(workspace_id=workspace_id, display_name=name,
                                          root_path=str(tmp_path / workspace_id)))
    # This process's home is the other one; no check could check the examined home's project.
    write_log(examined, times(24, checked(unchecked=('ws-examined',))))
    result = CodeReferenceChecksProvider(examined).observe(health_contract())
    assert (result.reason_code, result.details) == (UNCHECKED, ('Examined',))


def test_a_line_written_while_doctor_runs_leaves_the_check_subject_unchanged(tmp_path, monkeypatch):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    write_log(tmp_path, times(2, checked(**BOTH)))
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
        log.write(json.dumps({'timestamp': '2001-09-09T02:00:00+00:00', **checked(**BOTH)}) + '\n')
    assert provider.plan(health).identity_digest == before
    # A registry change does change what the check covers.
    register_workspace(WorkspaceEntry(workspace_id='ws-new', display_name='New', root_path=str(tmp_path / 'new')))
    assert provider.plan(health).identity_digest != before
