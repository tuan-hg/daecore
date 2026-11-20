"""Every finished check concludes what it can; a disappearance has one date, kept across changes in what checks see."""
from dataclasses import replace

import pytest

from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    CONCLUDED,
    HELD_BACK,
    UNSTABLE,
    NameObservation,
    advance_round,
    decide_name,
    missing_workspaces,
    outside_every_root,
    root_parts,
    unobserved_loss,
)
from daecore.name_coverage import NameCoverage
from daecore.name_presence import NameMatcher
from daecore.named_references import NamedReference

REFERENCE = NamedReference('old_name', frozenset({'identifier'}))


def observation(at, present, *, workspace='workspace', coverage='a' * 64, boot='boot', provenance='scan',
                description=None):
    return NameObservation(workspace, f'scan-{at}', boot, at, at + 1, coverage, present, provenance=provenance,
                           coverage=description)


def advance(previous, *observations, reference=REFERENCE):
    # What the store holds after a round: a workspace the round did not check keeps its row.
    rows, _outcomes = advance_round(previous, observations, asserted_at=100, reference=reference)
    return {**previous, **rows}


def outcomes(previous, *observations, reference=REFERENCE):
    return advance_round(previous, observations, asserted_at=100, reference=reference)[1]


def flagged(history, *, workspaces=('workspace',), boot='boot', recheck=100):
    return missing_workspaces(history.values(), workspace_ids=workspaces, boot_id=boot, recheck_after=recheck)


def test_absence_starts_at_completed_scan_and_waits_for_a_later_full_day():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    assert history['workspace'].missing_since == 201
    early = advance(history, observation(201 + ABSENCE_SECONDS - .01, False))
    assert not flagged(early)
    ready = advance(history, observation(201 + ABSENCE_SECONDS, False))
    assert flagged(ready)
    returned = advance(ready, observation(300 + ABSENCE_SECONDS, True))
    assert not flagged(returned) and returned['workspace'].missing_since is None


def test_a_name_never_seen_after_assertion_is_never_flagged():
    for early_presence in (None, 99, 100):
        history = {} if early_presence is None else advance({}, observation(early_presence, True))
        history = advance(history, observation(200, False))
        history = advance(history, observation(201 + ABSENCE_SECONDS, False))
        assert not flagged(history)


def test_a_scan_that_cannot_conclude_leaves_the_absence_interval_running():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    unchecked = advance(history, observation(300, None, coverage=None))
    assert unchecked == history
    after = advance(unchecked, observation(201 + ABSENCE_SECONDS, False))
    assert after['workspace'].missing_since == 201 and flagged(after)


def test_an_established_disappearance_keeps_its_date_across_any_lasting_change():
    """A name already missing stays missing whatever changed in what a check can see or how it reads."""
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    changed = advance(history, observation(300, False, coverage='b' * 64))
    assert changed['workspace'].missing_since == 201 and changed['workspace'].coverage_hash == 'b' * 64
    assert flagged(advance(changed, observation(201 + ABSENCE_SECONDS, False, coverage='b' * 64)))


def test_a_name_lost_as_the_scope_changed_waits_until_a_check_can_compare_or_sees_it():
    history = advance({}, observation(101, True))
    # Missing for the first time under a scope with no description to compare: the change could hide it.
    changed = observation(200, False, coverage='b' * 64)
    assert outcomes(history, changed) == {'workspace': HELD_BACK}
    assert advance(history, changed) == history
    # The earlier scope returns and the name is still missing: lost at this check, not before.
    assert advance(history, observation(300, False))['workspace'].missing_since == 301
    assert advance(history, observation(300, True, coverage='b' * 64))['workspace'].state == 'present'


def test_a_held_back_name_says_which_change_could_hide_it():
    plain = NameCoverage('root', 'recipe', True, (), (), (), ())
    present = advance({}, observation(101, True, coverage=plain.digest, description=plain))['workspace']
    moved = replace(plain, root_identity='other-root')

    def hidden_by(row, check):
        return decide_name(row, check, asserted_at=100, reference=REFERENCE).hidden_by

    assert hidden_by(present, observation(200, False, coverage=moved.digest, description=moved)) == 'root_changed'
    # A scope with no description proves nothing, and an equal one needs none.
    assert hidden_by(present, observation(200, False, coverage='b' * 64)) == 'scope_unknown'
    assert decide_name(present, observation(200, False, coverage=plain.digest), asserted_at=100,
                       reference=REFERENCE).outcome == CONCLUDED


def test_a_row_out_of_view_proves_its_loss_against_the_scope_before_the_change():
    """A row kept out of view holds the scope of the check before the change: a check comparable with that scope
    concludes the loss at that check, and any other keeps it out of view."""
    plain = NameCoverage('root', 'recipe', True, (), (), (), ())
    moved = replace(plain, root_identity='other-root')
    present = advance({}, observation(101, True, coverage=plain.digest, description=plain))['workspace']
    out_of_view = replace(present, state='out_of_view', checked_coverage_hash=moved.digest)
    back = decide_name(out_of_view, observation(300, False, coverage=plain.digest, description=plain),
                       asserted_at=100, reference=REFERENCE)
    assert back.outcome == CONCLUDED and back.row.state == 'absent' and back.row.missing_since == 301
    still = decide_name(out_of_view, observation(300, False, coverage=moved.digest, description=moved),
                        asserted_at=100, reference=REFERENCE)
    assert (still.outcome, still.hidden_by, still.row) == (HELD_BACK, 'root_changed', None)
    seen = decide_name(out_of_view, observation(300, True, coverage=moved.digest, description=moved),
                       asserted_at=100, reference=REFERENCE)
    assert seen.row.state == 'present' and seen.row.first_seen == 101


def test_a_row_marked_unknown_after_a_sighting_waits_like_a_present_one():
    """A failure path since retired could mark a row unknown after the name was seen; its loss was never seen."""
    present = advance({}, observation(101, True))['workspace']
    unknown = replace(present, state='unknown')
    changed = observation(200, False, coverage='b' * 64)
    assert outcomes({'workspace': unknown}, changed) == {'workspace': HELD_BACK}
    never_held = replace(unknown, first_seen=None, last_seen=None, first_seen_basis=None)
    assert outcomes({'workspace': never_held}, changed) == {'workspace': CONCLUDED}


def test_a_file_being_written_holds_back_only_the_names_it_could_hold():
    plain = NameCoverage('root', 'recipe', True, (), (), (), ())
    writing = replace(plain, excluded=(('src/code.py', 'unstable'),))
    before = observation(101, True, coverage=plain.digest, description=plain)
    during = observation(200, False, coverage=writing.digest, description=writing)
    assert outcomes(advance({}, before), during) == {'workspace': UNSTABLE}
    unrelated = NamedReference('guide.md', frozenset({'filename'}))
    assert outcomes(advance({}, before, reference=unrelated), during, reference=unrelated) == {'workspace': CONCLUDED}


def test_each_workspace_is_checked_on_its_own_whichever_comes_first():
    history = advance({}, observation(101, True, workspace='a'), observation(101, True, workspace='b'))
    hidden_from_a = observation(200, False, workspace='a', coverage='b' * 64)
    seen_in_b = observation(200, True, workspace='b')
    after = advance(history, hidden_from_a, seen_in_b)
    assert after == advance(history, seen_in_b, hidden_from_a)
    # 'a' keeps its last result until it can compare again; 'b' still holds the name.
    assert after['a'] == history['a'] and after['b'].state == 'present'


def test_a_name_seen_again_starts_a_new_interval_after_a_gap():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    history = advance(history, observation(300, None, coverage=None))
    returned = advance(history, observation(400, True))
    assert returned['workspace'].missing_since is None
    gone_again = advance(returned, observation(500 + ABSENCE_SECONDS, False))
    assert gone_again['workspace'].missing_since == 501 + ABSENCE_SECONDS and not flagged(gone_again)


def test_the_latest_loss_dates_the_disappearance_whichever_workspace_saw_it():
    """A workspace the check could not check keeps its old interval; a later sighting and loss elsewhere date it."""
    history = advance({}, observation(101, True, workspace='a'), observation(101, True, workspace='b'))
    history = advance(history, observation(200, False, workspace='a'), observation(200, False, workspace='b'))
    # 'a' cannot be checked this hour while 'b' sees the name; 'b' then loses it and leaves the registry.
    seen = 150 + ABSENCE_SECONDS
    history = advance(history, observation(seen, True, workspace='b'))
    assert history['a'].missing_since == 201
    history = advance(history, observation(seen + 50, False, workspace='b'))
    history = advance(history, observation(seen + 100, False, workspace='a'))
    assert not flagged(history, workspaces=('a',)), "'b' lost it fifty seconds before"
    assert flagged(advance(history, observation(seen + 51 + ABSENCE_SECONDS, False, workspace='a')), workspaces=('a',))


def test_adding_a_project_never_restarts_a_disappearance():
    history = advance({}, observation(101, True, workspace='a'))
    history = advance(history, observation(200, False, workspace='a'))
    # A project added a day later never held the name, so its first check only confirms the absence.
    at = 201 + ABSENCE_SECONDS
    added = advance(history, observation(at, False, workspace='a'), observation(at, False, workspace='new'))
    assert flagged(added, workspaces=('a', 'new'))


def test_removing_the_project_where_the_name_was_last_present_creates_no_disappearance():
    history = advance({}, observation(101, True, workspace='a'), observation(101, True, workspace='b'))
    history = advance(history, observation(200, False, workspace='a'), observation(200, True, workspace='b'))
    # 'b' still held the name when it left the registry; 'a' keeps missing it for days.
    later = advance(history, observation(300 + ABSENCE_SECONDS, False, workspace='a'))
    later = advance(later, observation(400 + 2 * ABSENCE_SECONDS, False, workspace='a'))
    assert unobserved_loss(later.values(), ('a',)) and not flagged(later, workspaces=('a',))
    # Had 'b' lost it before leaving, the loss was seen and the name flags.
    seen_going = {**later, 'b': replace(later['b'], state='absent', missing_since=202, missing_basis='scan')}
    assert flagged(seen_going, workspaces=('a',))
    # Seen at the same moment in both, the removed workspace's sighting decides, whichever row comes first.
    tied = {**seen_going, 'a': replace(seen_going['a'], last_seen=later['b'].last_seen),
            'b': later['b']}
    assert unobserved_loss(tied.values(), ('a',)) and unobserved_loss(reversed(tied.values()), ('a',))


def test_removing_every_project_that_held_a_name_quiets_it():
    history = advance({}, observation(101, False, workspace='a'), observation(101, True, workspace='b'))
    history = advance(history, observation(200, False, workspace='a'), observation(200, False, workspace='b'))
    at = 300 + ABSENCE_SECONDS
    ready = advance(history, observation(at, False, workspace='a'), observation(at, False, workspace='b'))
    assert flagged(ready, workspaces=('a', 'b'))
    assert not flagged(ready, workspaces=('a',)), "'a' never held it, so it only confirms the absence"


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


def test_presence_elsewhere_resets_the_shared_missing_interval():
    history = advance({}, observation(101, True, workspace='a'), observation(101, False, workspace='b'))
    history = advance(history, observation(200, False, workspace='a'), observation(200, True, workspace='b'))
    history = advance(history, observation(300 + ABSENCE_SECONDS, False, workspace='a'),
                      observation(300 + ABSENCE_SECONDS, True, workspace='b'))
    assert not flagged(history, workspaces=('a', 'b'))
    assert history['a'].missing_since is None
    all_gone = advance(history, observation(400 + ABSENCE_SECONDS, False, workspace='a'),
                       observation(400 + ABSENCE_SECONDS, False, workspace='b'))
    assert not flagged(all_gone, workspaces=('a', 'b'))
    ready = advance(all_gone, observation(401 + 2 * ABSENCE_SECONDS, False, workspace='a'),
                    observation(401 + 2 * ABSENCE_SECONDS, False, workspace='b'))
    assert len(flagged(ready, workspaces=('a', 'b'))) == 2
    assert not flagged(ready, workspaces=('a', 'b', 'unreachable'))


def test_restart_retains_interval_but_needs_the_current_process_epoch():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    history = advance(history, observation(201 + ABSENCE_SECONDS, False))
    assert flagged(history) and not flagged(history, boot='new-boot')
    current = advance(history, observation(300 + ABSENCE_SECONDS, False, boot='new-boot'))
    assert current['workspace'].missing_since == 201 and flagged(current, boot='new-boot')


def test_undo_must_get_a_fresh_completed_scan_without_erasing_old_evidence():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    history = advance(history, observation(201 + ABSENCE_SECONDS, False))
    assert not flagged(history, recheck=250 + ABSENCE_SECONDS)
    refreshed = advance(history, observation(300 + ABSENCE_SECONDS, False))
    assert flagged(refreshed, recheck=250 + ABSENCE_SECONDS)


def test_git_provenance_stays_with_its_first_seen_and_missing_dates():
    history = advance({}, observation(101, True, provenance='git'))
    history = advance(history, observation(200, False, provenance='git'))
    history = advance(history, observation(201 + ABSENCE_SECONDS, False))
    row = history['workspace']
    assert (row.first_seen_basis, row.missing_basis, row.checked_basis) == ('git', 'git', 'scan')
    history = advance(history, observation(300 + ABSENCE_SECONDS, True))
    assert history['workspace'].first_seen_basis == 'git' and history['workspace'].missing_basis is None


def test_a_clock_regression_does_not_mint_comparable_absence():
    history = advance({}, observation(101, True))
    after = advance(history, observation(50, False))
    assert after == history and not flagged(after)
    assert not flagged({'workspace': replace(history['workspace'], boot_id='before-restart')}, boot='after-restart')


def test_same_spelling_in_other_memories_cannot_lend_the_wrong_kind_of_proof():
    file = NamedReference('response.json', frozenset({'filename'}))
    code = NamedReference('response.json', frozenset({'identifier'}))
    ambiguous = NamedReference('response.json', frozenset({'filename', 'identifier'}))
    matcher = NameMatcher((file, code, ambiguous))
    assert matcher.matching_references('src/handler.py', ('response.json',)) == {code, ambiguous}
    assert matcher.matching_references('data/response.json') == {file, ambiguous}
