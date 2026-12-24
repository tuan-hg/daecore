"""A progress change reaches each active display and stops at close."""

from __future__ import annotations

from io import StringIO

import pytest

from daecore import term
from daecore.setup.bootstrap.transcript import Transcript


@pytest.mark.parametrize('total, tally', [(10, None), (None, 'found')])
def test_a_new_place_reaches_the_wizard_without_a_count_update(total, tally):
    stream = Transcript()
    seen = []
    with term.lifecycle('Setup', stream=stream) as flow, term.observe_progress(seen.append):
        with term.Progress('Reading', total, tally=tally, stream=stream) as bar:
            bar.update(2)
            bar.set_place('notes')
            shown = flow.nested[-1].event
            assert shown == seen[-1]
            assert (shown.done, shown.place) == (2, 'notes')
            bar.set_place('notes')
            bar.set_place('')
            assert flow.nested[-1].event == seen[-1]
            assert flow.nested[-1].event.place == ''
    assert [event.place for event in seen] == ['', 'notes', '']


def test_observer_cannot_receive_late_changes_after_close():
    seen = []
    stream = StringIO()
    with term.observe_progress(seen.append):
        with term.Progress('Reading', 5, stream=stream) as bar:
            bar.update(2)
            bar.set_place('notes')
        settled = stream.getvalue()
        bar.update(4)
        bar.set_place('elsewhere')
        bar.close()
    assert [(e.done, e.place) for e in seen] == [(2, ''), (2, 'notes')]
    assert settled and stream.getvalue() == settled
