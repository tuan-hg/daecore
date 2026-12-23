"""Every finished check concludes what it can; a disappearance has one date, kept across changes in what checks see."""
from dataclasses import replace

import pytest

from daecore.memory.code_references.results import (
    ABSENCE_SECONDS,
    NameResult,
    decide_result,
    disappearance_id,
)
from daecore.memory.code_references.rows import (
    CONCLUDED,
    HELD_BACK,
    UNSTABLE,
    UNSTABLE_LIMIT,
    NameObservation,
    RoundRow,
    decide_name,
    decide_rows,
)
from daecore.memory.code_references.targets import outside_every_root, root_parts
from daecore.name_coverage import NameCoverage
from daecore.name_presence import NameMatcher
from daecore.named_references import NamedReference

REFERENCE = NamedReference('old_name.py', frozenset({'filename'}))
KEY = ('mem_a', 'b' * 64, 'c' * 64)
PLAIN = NameCoverage('root', 'recipe', True, (), (), (), ())
WRITING = replace(PLAIN, excluded=(('src/old_name.py', 'unstable'),))
MOVED = replace(PLAIN, root_identity='other-root')
HOUR = 3600.0
DAY = ABSENCE_SECONDS


def round_check(workspace, at, present, coverage=PLAIN):
    """A finished check of one project."""
    return NameObservation(workspace, f'scan-{workspace}-{at}', 'boot', at, at + 1, coverage.digest, present,
                           coverage=coverage)


def present_row(at=101, coverage=PLAIN, reference=REFERENCE):
    return decide_name(None, round_check('workspace', at, True, coverage), asserted_at=100, reference=reference).row


class Rounds:
    """Successive rounds of one name, each building from the one before."""

    def __init__(self):
        self.rows, self.result, self.round = {}, None, 0

    def check(self, *, enabled=None, set_aside=False, release=None, **checks):
        """One round; ``release`` is the undo, hold release or arrival its capture saw."""
        self.round += 1
        enabled = frozenset(checks) if enabled is None else frozenset(enabled)
        checks = {key: checks.get(key) for key in enabled}
        self.rows = decide_rows(self.rows, checks, round_id=self.round, asserted_at=100, reference=REFERENCE,
                                release=release)
        self.result = decide_result(self.rows, self.result, enabled=enabled, target_key=KEY, release=release,
                                    set_aside=set_aside)
        return self.result


# How one check decides one name in one project.


def test_a_held_back_name_says_which_change_could_hide_it():
    present = present_row()

    def hidden_by(row, check):
        return decide_name(row, check, asserted_at=100, reference=REFERENCE).hidden_by

    assert hidden_by(present, round_check('workspace', 200, False, MOVED)) == 'root_changed'
    # A scope with no description proves nothing, and an equal one needs none.
    unknown = NameObservation('workspace', 'scan', 'boot', 200, 201, 'b' * 64, False)
    assert hidden_by(present, unknown) == 'scope_unknown'
    equal = NameObservation('workspace', 'scan', 'boot', 200, 201, PLAIN.digest, False)
    assert decide_name(present, equal, asserted_at=100, reference=REFERENCE).outcome == CONCLUDED


def test_a_row_out_of_view_proves_its_loss_against_the_scope_before_the_change():
    """A row kept out of view holds the scope of the check before the change: a check comparable with that scope
    concludes the loss at that check, and any other keeps it out of view."""
    out_of_view = replace(present_row(), state='out_of_view', checked_coverage_hash=MOVED.digest)
    back = decide_name(out_of_view, round_check('workspace', 300, False), asserted_at=100, reference=REFERENCE)
    assert back.outcome == CONCLUDED and back.row.state == 'absent' and back.row.missing_since == 301
    still = decide_name(out_of_view, round_check('workspace', 300, False, MOVED), asserted_at=100,
                        reference=REFERENCE)
    assert (still.outcome, still.hidden_by, still.row) == (HELD_BACK, 'root_changed', None)
    seen = decide_name(out_of_view, round_check('workspace', 300, True, MOVED), asserted_at=100, reference=REFERENCE)
    assert seen.row.state == 'present' and seen.row.first_seen == 101


def test_a_row_marked_unknown_after_a_sighting_waits_like_a_present_one():
    """A converted row marked unknown after a sighting never saw the name go either."""
    unknown = replace(present_row(), state='unknown')
    changed = round_check('workspace', 200, False, MOVED)
    assert decide_name(unknown, changed, asserted_at=100, reference=REFERENCE).outcome == HELD_BACK
    never_held = replace(unknown, first_seen=None, last_seen=None)
    assert decide_name(never_held, changed, asserted_at=100, reference=REFERENCE).outcome == CONCLUDED


def test_a_file_being_written_holds_back_only_the_names_it_could_hold():
    during = round_check('workspace', 200, False, WRITING)
    assert decide_name(present_row(), during, asserted_at=100, reference=REFERENCE).outcome == UNSTABLE
    unrelated = NamedReference('guide.md', frozenset({'filename'}))
    before = present_row(reference=unrelated)
    assert decide_name(before, during, asserted_at=100, reference=unrelated).outcome == CONCLUDED


@pytest.mark.parametrize(('value', 'listed'), [
    ('{root}/src/tool.py', 'src/tool.py'),
    # A relative path can be in any project, even under a folder whose name starts with ~.
    ('src/tool.py', 'src/tool.py'),
    ('~cache/tool.py', '~cache/tool.py'),
    ('{root}-copy/src/tool.py', None),
    ('{elsewhere}/tool.py', None),
    # A check lists files under the root the project was registered with, and matches a path's parts
    # exactly: another spelling of that root, ~ and .. never match, whichever file they mean.
    ('{elsewhere}/../project/src/tool.py', None),
    ('{root}/../elsewhere/tool.py', None),
    ('../src/tool.py', None),
    ('src/../tool.py', None),
    ('~/project/src/tool.py', None),
    ('~', None),
])
def test_a_path_is_set_aside_exactly_when_no_check_could_find_it(tmp_path, value, listed):
    project = tmp_path / 'project'
    roots = root_parts((project,))
    reference = NamedReference(value.format(root=project.as_posix(), elsewhere=(tmp_path / 'elsewhere').as_posix()),
                               frozenset({'path'}))
    file = f'{project.as_posix()}/{listed or "src/tool.py"}'
    assert bool(NameMatcher((reference,)).matching_references(file)) is (listed is not None)
    assert outside_every_root(reference, roots) is (listed is None)


def test_with_no_project_enabled_only_relative_paths_and_file_names_stay(tmp_path):
    assert outside_every_root(NamedReference((tmp_path / 'project' / 'tool.py').as_posix(), frozenset({'path'})), ())
    assert not outside_every_root(NamedReference('src/tool.py', frozenset({'path'})), ())
    assert not outside_every_root(NamedReference('tool.py', frozenset({'filename'})), ())


def test_same_spelling_in_other_memories_cannot_lend_the_wrong_kind_of_proof():
    named = NamedReference('response.json', frozenset({'filename'}))
    path = NamedReference('data/response.json', frozenset({'path'}))
    both = NamedReference('response.json', frozenset({'filename', 'path'}))
    matcher = NameMatcher((named, path, both))
    assert matcher.matching_references('src/response.json') == {named, both}
    assert matcher.matching_references('data/response.json') == {named, path, both}
    assert matcher.matching_references('data/other.json') == set()


# A round decides each name's rows from its own checks and its predecessor's, and one result from those rows.


def test_absence_starts_at_a_finished_check_and_flags_a_full_day_later():
    rounds = Rounds()
    rounds.check(workspace=round_check('workspace', 101, True))
    missing = rounds.check(workspace=round_check('workspace', 200, False))
    assert (missing.state, missing.since, rounds.rows['workspace'].history.missing_since) == ('recently_missing',
                                                                                              201, 201)
    later = Rounds()
    later.rows, later.result, later.round = dict(rounds.rows), rounds.result, rounds.round
    assert later.check(workspace=round_check('workspace', 201 + DAY - .01, False)).state == 'recently_missing'
    assert rounds.check(workspace=round_check('workspace', 201 + DAY, False)).state == 'gone'
    returned = rounds.check(workspace=round_check('workspace', 300 + DAY, True))
    assert returned.state == 'present' and rounds.rows['workspace'].history.missing_since is None


@pytest.mark.parametrize('early', [None, 99, 100])
def test_a_name_never_seen_after_its_text_is_never_flagged(early):
    rounds = Rounds()
    if early is not None:
        assert rounds.check(workspace=round_check('workspace', early, True)).state == 'awaiting'
    rounds.check(workspace=round_check('workspace', 200, False))
    assert rounds.check(workspace=round_check('workspace', 201 + DAY, False)).state == 'not_tracked'


def test_a_project_the_round_could_not_check_keeps_the_disappearance_running():
    rounds = Rounds()
    rounds.check(workspace=round_check('workspace', 101, True))
    rounds.check(workspace=round_check('workspace', 200, False))
    before = rounds.rows['workspace']
    assert rounds.check(workspace=None).state == 'recently_missing'
    assert rounds.rows['workspace'].history == before.history and rounds.rows['workspace'].outcome == 'carried'
    after = rounds.check(workspace=round_check('workspace', 201 + DAY, False))
    assert (after.state, after.since) == ('gone', 201)


def test_an_established_disappearance_keeps_its_date_across_any_lasting_change():
    """A name already missing stays missing whatever changed in what a check can see or how it reads."""
    rounds = Rounds()
    rounds.check(workspace=round_check('workspace', 101, True))
    rounds.check(workspace=round_check('workspace', 200, False))
    rounds.check(workspace=round_check('workspace', 300, False, MOVED))
    row = rounds.rows['workspace'].history
    assert (row.state, row.missing_since, row.coverage_hash) == ('absent', 201, MOVED.digest)
    assert rounds.check(workspace=round_check('workspace', 201 + DAY, False, MOVED)).state == 'gone'


def test_a_name_lost_as_the_scope_changed_waits_until_a_check_can_compare_or_sees_it():
    rounds = Rounds()
    rounds.check(workspace=round_check('workspace', 101, True))
    assert rounds.check(workspace=round_check('workspace', 200, False, MOVED)).state == 'out_of_view'
    seen = Rounds()
    seen.rows, seen.result, seen.round = dict(rounds.rows), rounds.result, rounds.round
    assert seen.check(workspace=round_check('workspace', 300, True, MOVED)).state == 'present'
    # The earlier scope returns and the name is still missing: lost at this check, not before.
    lost = rounds.check(workspace=round_check('workspace', 300, False))
    assert (lost.state, rounds.rows['workspace'].history.missing_since) == ('recently_missing', 301)


@pytest.mark.parametrize('order', ['ab', 'ba'])
def test_each_project_is_checked_on_its_own_whichever_comes_first(order):
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, True))
    checks = {'a': round_check('a', 200, False, MOVED), 'b': round_check('b', 200, True)}
    rounds.check(**{key: checks[key] for key in order})
    # 'a' keeps its scope until it can compare again; 'b' still holds the name.
    assert rounds.rows['a'].history.coverage_hash == PLAIN.digest and rounds.rows['b'].history.state == 'present'
    assert rounds.result.state == 'present'


def test_a_name_seen_again_starts_a_new_disappearance_after_a_gap():
    rounds = Rounds()
    rounds.check(workspace=round_check('workspace', 101, True))
    first = rounds.check(workspace=round_check('workspace', 200, False))
    rounds.check(workspace=None)
    rounds.check(workspace=round_check('workspace', 400, True))
    again = rounds.check(workspace=round_check('workspace', 500 + DAY, False))
    assert (again.state, again.since) == ('recently_missing', 501 + DAY)
    assert again.disappearance != first.disappearance


def test_adding_a_project_never_restarts_a_disappearance():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True))
    missing = rounds.check(a=round_check('a', 200, False))
    # A project added a day later never held the name, so its first check only confirms the absence.
    at = 201 + DAY
    added = rounds.check(a=round_check('a', at, False), new=round_check('new', at, False))
    assert (added.state, added.since, added.disappearance) == ('gone', missing.since, missing.disappearance)


@pytest.mark.parametrize('same_round', [False, True], ids=['later-sighting', 'tied-sighting'])
def test_removing_the_project_where_the_name_was_last_present_creates_no_disappearance(same_round):
    """Seen last, or at the same round, in a project that left without seeing it go: no running check saw the
    loss, whatever order the projects come in. Sightings in one round are equally recent, so the leaving
    project's earlier scan in that round does not make the other project's sighting the latest."""
    rounds = Rounds()
    rounds.check(a=round_check('a', 150, True), b=round_check('b', 101, True))
    if not same_round:
        rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, True))
    assert rounds.check(enabled=('a',), a=round_check('a', 300 + DAY, False)).state == 'not_tracked'
    assert rounds.check(enabled=('a',), a=round_check('a', 400 + 2 * DAY, False)).state == 'not_tracked'


def test_presence_elsewhere_resets_the_shared_missing_interval():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, True))
    rounds.check(a=round_check('a', 300 + DAY, False), b=round_check('b', 300 + DAY, True))
    assert rounds.result.state == 'present' and rounds.rows['a'].history.missing_since is None
    gone = rounds.check(a=round_check('a', 400 + DAY, False), b=round_check('b', 400 + DAY, False))
    assert gone.state == 'recently_missing'
    ready = rounds.check(a=round_check('a', 401 + 2 * DAY, False), b=round_check('b', 401 + 2 * DAY, False))
    assert ready.state == 'gone'
    # A project enabled but not yet checked keeps the result as it stands, never maturing a new one.
    assert rounds.check(a=round_check('a', 402 + 2 * DAY, False), b=round_check('b', 402 + 2 * DAY, False),
                        unreachable=None).state == 'gone'


def test_a_disappearance_is_dated_when_every_project_first_confirms_it():
    """A first misses the name while B cannot be checked; the date is when both confirmed it, and only a check
    starting a full day after that flags it."""
    monday, tuesday = 200 * HOUR, 225 * HOUR
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))
    assert rounds.check(a=round_check('a', monday, False), b=None).state == 'present'
    missing = rounds.check(a=round_check('a', tuesday, False), b=round_check('b', tuesday, False))
    assert (missing.state, missing.since) == ('recently_missing', tuesday + 1)
    early = tuesday + 1 + ABSENCE_SECONDS - 1
    assert rounds.check(a=round_check('a', early, False), b=round_check('b', early, False)).state == 'recently_missing'
    late = rounds.check(a=round_check('a', early + 1, False), b=round_check('b', early + 1, False))
    assert (late.state, late.since, late.disappearance) == ('gone', tuesday + 1, missing.disappearance)


def test_a_sighting_anywhere_ends_the_disappearance_with_another_project_unread():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    assert rounds.check(a=None, b=round_check('b', 300, True)).state == 'present'
    assert rounds.rows['a'].history.missing_since == 201  # a project the round could not check keeps its row


def test_a_sighting_ends_the_missing_interval_of_every_row_the_round_concluded_about():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    rounds.check(a=round_check('a', 300, False), b=round_check('b', 300, True))
    assert rounds.rows['a'].history.missing_since is None and rounds.rows['a'].history.state == 'absent'


def test_removing_the_only_holder_quiets_the_name_even_while_another_project_is_unread():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, False), b=round_check('b', 101, True))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    rounds.check(a=round_check('a', 201 + ABSENCE_SECONDS, False), b=round_check('b', 201 + ABSENCE_SECONDS, False))
    assert rounds.result.state == 'gone'
    quiet = rounds.check(enabled=('a',), a=None)
    assert quiet.state == 'not_tracked' and quiet.disappearance == rounds.result.disappearance
    assert rounds.rows['b'].outcome == 'retained'


@pytest.mark.parametrize('order', ['ab', 'ba'])
def test_a_project_that_saw_the_name_go_and_then_left_does_not_quiet_it(order):
    """A and B both held the name, B most recently; B confirmed the loss and was then removed."""
    rounds = Rounds()
    rounds.check(**{key: round_check(key, 101, True) for key in order})
    rounds.check(**{key: round_check(key, 150, key == 'b') for key in order})
    rounds.check(**{key: round_check(key, 200, False) for key in order})
    left = rounds.check(enabled=('a',), a=round_check('a', 300, False))
    assert left.state == 'recently_missing'


def test_a_project_that_left_while_it_still_saw_the_name_quiets_it():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, True))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, True))
    assert rounds.check(enabled=('a',), a=round_check('a', 300, False)).state == 'not_tracked'


@pytest.mark.parametrize(('a', 'b', 'state'), [
    (round_check('a', 300, False, WRITING), round_check('b', 50, False), 'inconclusive'),  # b began before the text
    (round_check('a', 300, False, WRITING), None, 'inconclusive'),  # a blocker this round met beats carrying
    (round_check('a', 300, False), None, 'gone'),  # an unread project alone: the earlier result stands
    # A disappearance already established keeps its date whatever changed in what a check sees.
    (round_check('a', 300, False, MOVED), round_check('b', 300, False), 'gone'),
], ids=['unstable-awaiting', 'unstable-unread', 'unread-only', 'moved'])
def test_a_blocker_this_round_met_comes_before_the_result_it_carries(a, b, state):
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))
    rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    later = 300 + ABSENCE_SECONDS
    rounds.check(a=round_check('a', later, False), b=round_check('b', later, False))
    gone = rounds.result
    assert gone.state == 'gone'
    shift = {'started_at': later + 100, 'finished_at': later + 101}
    result = rounds.check(a=replace(a, **shift), b=b if b is None or b.started_at < 100 else replace(b, **shift))
    assert result.state == state
    # The disappearance keeps its date and identity through any result that cannot show the name.
    assert (result.since, result.disappearance) == (gone.since, gone.disappearance)


def test_a_name_no_check_could_reach_awaits_one():
    assert Rounds().check(a=None).state == 'awaiting'


def test_a_file_being_written_counts_each_blocked_check_up_to_the_limit():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, False, WRITING))
    assert (rounds.rows['a'].history.state, rounds.rows['a'].unstable_run) == ('unknown', 1)
    for at in range(2, UNSTABLE_LIMIT + 3):
        rounds.check(a=round_check('a', 100 + at, False, WRITING))
    assert rounds.rows['a'].unstable_run == UNSTABLE_LIMIT
    rounds.check(enabled=('a', 'b'), a=None, b=round_check('b', 200, False))
    assert rounds.rows['a'].unstable_run == UNSTABLE_LIMIT  # a check that could not read the project pauses it
    rounds.check(a=round_check('a', 300, False))
    assert (rounds.rows['a'].unstable_run, rounds.result.state) == (0, 'not_tracked')


def test_a_name_out_of_view_keeps_the_change_that_hid_it_and_the_scope_before_it():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True))
    rounds.check(a=round_check('a', 200, False, MOVED))
    row = rounds.rows['a']
    assert (row.history.state, row.reason, row.history.coverage_hash) == ('out_of_view', 'root_changed', PLAIN.digest)
    rounds.check(a=round_check('a', 300, False, replace(MOVED, recipe='changed')))
    row = rounds.rows['a']
    assert (row.reason, row.history.coverage_hash) == ('root_changed', PLAIN.digest)
    assert row.history.checked_coverage_hash == replace(MOVED, recipe='changed').digest
    back = rounds.check(a=round_check('a', 400, False))
    assert rounds.rows['a'].history.missing_since == 401
    assert (back.state, back.since) == ('recently_missing', 401)


def test_a_return_and_a_new_loss_is_a_new_disappearance_even_at_the_same_times():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True))
    first = rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    rounds.check(a=round_check('a', 101, True), b=round_check('b', 101, False))  # a clock set back: the same times again
    second = rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    assert first.disappearance != second.disappearance


def test_a_new_disappearance_is_told_apart_from_the_last_even_at_the_same_date():
    """A disappearance is named by the round of the sighting before it, never by a date two sightings can
    share."""
    row = RoundRow(present_row(), 'concluded', sighting_round=3)
    assert disappearance_id(KEY, row) != disappearance_id(KEY, replace(row, sighting_round=5))
    assert disappearance_id(KEY, row) == disappearance_id(KEY, replace(row, outcome='carried'))


def test_a_disappearance_is_never_dated_before_its_latest_sighting_anywhere():
    """After a clock set back, a project that left can hold a later sighting time than the checks that confirm
    the loss; the date waits for it, while which sighting is latest follows the rounds."""
    rounds = Rounds()
    rounds.check(a=round_check('a', 900, False), b=round_check('b', 900, True))
    # B leaves while it still holds the name, and the clock is then set back: A sees it at an earlier time.
    assert rounds.check(enabled=('a',), a=round_check('a', 200, True)).state == 'present'
    result = rounds.check(enabled=('a',), a=round_check('a', 300, False))
    assert (result.state, result.since) == ('recently_missing', 901)
    assert result.disappearance == disappearance_id(KEY, rounds.rows['a'])


def test_a_path_no_enabled_project_holds_keeps_its_disappearance_while_set_aside():
    rounds = Rounds()
    rounds.check(a=round_check('a', 101, True))
    missing = rounds.check(a=round_check('a', 200, False), b=round_check('b', 200, False))
    aside = rounds.check(a=None, b=None, set_aside=True)
    assert (aside.state, aside.since, aside.disappearance) == ('set_aside', missing.since, missing.disappearance)
    assert {row.outcome for row in rounds.rows.values()} == {'carried'}


def test_with_no_enabled_project_a_name_is_not_tracked():
    assert decide_result({}, NameResult('present'), enabled=frozenset(), target_key=KEY,
                         release=None).state == 'not_tracked'
