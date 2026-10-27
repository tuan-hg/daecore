"""Loss of evidence must not lose an observed identity or invent its result."""
from daecore.status.watch import comparison_value, merge_operations


def _command(identity, outcome='running'):
    return {'evidence': 'command', 'correlation_id': identity, 'operation': 'daecore.cli.update',
            'outcome': outcome, 'exit_code': 0 if outcome == 'succeeded' else None, 'recorded_at': None}


def test_watch_retains_lost_running_and_completed_identities():
    seen = merge_operations({}, {'recent': [_command('running'), _command('done', 'succeeded')]})
    lost = merge_operations(seen, {'recent': []})
    assert [(row['correlation_id'], row['outcome']) for row in lost['recent']] == [
        ('running', 'unknown'), ('done', 'succeeded'),
    ]
    assert lost['gaps'] is True
    assert merge_operations(lost, {'recent': []}) == lost
    recovered = merge_operations(lost, {'recent': [_command('running', 'succeeded')]})
    assert all(row['outcome'] == 'succeeded' for row in recovered['recent'])
    assert recovered['gaps'] is False


def test_maintenance_identity_never_borrows_a_command_result():
    active = {'operation': 'runtime-update', 'correlation_id': 'same-text', 'verified': True}
    live = {'recent': [_command('same-text', 'succeeded')], 'active': active, 'gaps': False}
    seen = merge_operations({}, live)
    assert merge_operations(seen, live) == seen
    ended = merge_operations(seen, {**live, 'active': None})
    assert {(row['evidence'], row['outcome']) for row in ended['recent']} == {
        ('command', 'succeeded'), ('maintenance', 'unknown'),
    }
    assert ended['gaps'] is True


def test_watch_retains_only_five_recent_observations():
    seen = {}
    for number in range(20):
        seen = merge_operations(seen, {'recent': [_command(str(number), 'succeeded')]})
    assert [row['correlation_id'] for row in seen['recent']] == [str(n) for n in range(15, 20)]


def test_both_live_queue_ages_are_ignored_but_real_changes_remain_visible():
    first = {'live_updates': {family: {'queue_depth': 1, 'oldest_deferred_age_seconds': 1}
                              for family in ('corpus', 'native_memory')}}
    later = {'live_updates': {family: {'queue_depth': 1, 'oldest_deferred_age_seconds': 2}
                              for family in ('corpus', 'native_memory')}}
    assert comparison_value(first) == comparison_value(later)
    later['live_updates']['native_memory']['queue_depth'] = 2
    assert comparison_value(first) != comparison_value(later)


def test_memory_use_that_moves_on_every_reading_is_not_a_new_state():
    def reading(private, state='running'):
        return {'daemon': {'state': state, 'process_memory': {'service': {'processes': 1, 'private_bytes': private}}}}

    assert comparison_value(reading(400 << 20)) == comparison_value(reading(401 << 20))
    assert comparison_value(reading(400 << 20)) != comparison_value(reading(400 << 20, 'stopped'))
