"""Absence requires post-assertion presence and comparable complete coverage."""
from dataclasses import replace

from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    NameObservation,
    advance_round,
    missing_workspaces,
)
from daecore.name_presence import NameMatcher
from daecore.named_references import NamedReference


def observation(at, present, *, workspace='workspace', coverage='a' * 64, boot='boot', provenance='scan'):
    return NameObservation(workspace, f'scan-{at}', boot, at, at + 1, coverage, present, provenance=provenance)


def advance(previous, *observations):
    # What the store holds after a round: a workspace the round did not judge keeps its row.
    return {**previous, **advance_round(previous, observations, asserted_at=100)}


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


def test_a_scan_that_cannot_judge_leaves_the_absence_interval_running():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    unjudged = advance(history, observation(300, None, coverage=None))
    assert unjudged == history
    after = advance(unjudged, observation(201 + ABSENCE_SECONDS, False))
    assert after['workspace'].missing_since == 201 and flagged(after)


def test_narrower_coverage_judges_nothing_and_the_interval_resumes_when_coverage_returns():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    narrowed = advance(history, observation(300, False, coverage='b' * 64))
    narrowed = advance(narrowed, observation(301 + ABSENCE_SECONDS, False, coverage='b' * 64))
    # A day under a narrower scope proves nothing: the row is still the scan that last judged it.
    assert narrowed == history and not flagged(narrowed)
    restored = advance(narrowed, observation(400 + ABSENCE_SECONDS, False))
    assert restored['workspace'].missing_since == 201 and flagged(restored)


def test_a_name_seen_again_starts_a_new_interval_after_a_gap():
    history = advance({}, observation(101, True))
    history = advance(history, observation(200, False))
    history = advance(history, observation(300, None, coverage=None))
    returned = advance(history, observation(400, True))
    assert returned['workspace'].missing_since is None
    gone_again = advance(returned, observation(500 + ABSENCE_SECONDS, False))
    assert gone_again['workspace'].missing_since == 501 + ABSENCE_SECONDS and not flagged(gone_again)


def test_a_sighting_elsewhere_ends_an_interval_kept_through_an_unjudged_check():
    """A workspace the check could not judge keeps its old absence; a sighting meanwhile still counts."""
    history = advance({}, observation(101, True, workspace='a'), observation(101, True, workspace='b'))
    history = advance(history, observation(200, False, workspace='a'), observation(200, False, workspace='b'))
    # 'a' cannot be judged this hour while 'b' sees the name; then 'b' leaves the registry.
    seen = 150 + ABSENCE_SECONDS
    history = advance(history, observation(seen, True, workspace='b'))
    assert history['a'].missing_since == 201
    history = advance(history, observation(seen + 100, False, workspace='a'))
    assert not flagged(history, workspaces=('a',)), 'seen in b a hundred seconds ago'
    assert flagged(advance(history, observation(seen + 2 + ABSENCE_SECONDS, False, workspace='a')), workspaces=('a',))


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
