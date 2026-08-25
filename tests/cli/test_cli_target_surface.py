"""Coverage of the live surface by the approved target record.

The record in ``_approved_target_surface`` is forward-looking: it names
spellings that do not exist yet and spellings that still parse. The one rule
enforced here is that nothing lives in the parser without a decision — a new
command must be classified as kept, hidden, internal, or booked for retirement
before it ships.
"""

from __future__ import annotations

from tests.cli._approved_target_surface import (
    APPROVED_INTERNAL,
    APPROVED_NORMAL_HELP,
    APPROVED_RETIREMENTS,
    APPROVED_WITHOUT_NORMAL_HELP,
)


def test_no_live_route_is_missing_from_the_approved_target_surface(routes):
    approved = (
        set(APPROVED_NORMAL_HELP)
        | set(APPROVED_WITHOUT_NORMAL_HELP)
        | set(APPROVED_INTERNAL)
    )
    unaccounted = sorted(
        r.spelling for r in routes
        if r.invocable
        and r.spelling not in approved
        and r.spelling not in APPROVED_RETIREMENTS
    )
    assert not unaccounted, (
        'live routes the approved target neither keeps nor retires: '
        f'{unaccounted}'
    )


def test_approved_target_classes_are_disjoint():
    groups = (
        set(APPROVED_NORMAL_HELP),
        set(APPROVED_WITHOUT_NORMAL_HELP),
        set(APPROVED_INTERNAL),
        set(APPROVED_RETIREMENTS),
    )
    for index, first in enumerate(groups):
        for second in groups[index + 1 :]:
            assert not first & second, sorted(first & second)


def test_every_recorded_retirement_names_a_currently_reachable_spelling(routes):
    """A retirement row must describe a real command, not a guessed name.

    Rows drop out of the record as their owning phase lands, so a row that no
    longer matches any live route has either been completed (delete the row) or
    was never spelled correctly.
    """
    live = {r.spelling for r in routes if r.invocable}
    phantom = sorted(APPROVED_RETIREMENTS - live)
    assert not phantom, (
        'retirement rows with no live command left to retire: ' f'{phantom}'
    )
