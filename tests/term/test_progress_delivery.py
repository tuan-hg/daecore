"""A progress change reaches each active display and stops at close."""

from __future__ import annotations

from io import StringIO

import pytest

from daecore import term
from daecore.setup.bootstrap.wizard import Transcript, WizardFlow


@pytest.mark.parametrize('total, tally', [(10, None), (None, 'found')])
def test_note_changes_reach_the_wizard_without_a_count_update(total, tally):
    stream = Transcript()
    seen = []
    with WizardFlow(stream) as flow, term.observe_progress(seen.append):
        with term.Progress('Reading', total, tally=tally, stream=stream) as bar:
            bar.update(2)
            bar.set_place('notes')
            bar.set_note('paused')
            assert flow.measured == seen[-1]
            assert (flow.measured.done, flow.measured.place, flow.measured.note) == (
                2,
                'notes',
                'paused',
            )
            bar.set_note('paused')
            bar.set_note('')
            assert flow.measured == seen[-1]
            assert flow.measured.note == ''
    assert [event.note for event in seen] == ['', '', 'paused', '']


def test_observer_cannot_receive_late_changes_after_close():
    seen = []
    stream = StringIO()
    with term.observe_progress(seen.append):
        with term.Progress('Reading', 5, stream=stream) as bar:
            bar.update(2)
            bar.set_note('finishing')
        settled = stream.getvalue()
        bar.update(4)
        bar.set_place('elsewhere')
        bar.set_note('late')
        bar.close()
    assert [(e.done, e.note, e.place) for e in seen] == [(2, '', ''), (2, 'finishing', '')]
    assert settled and stream.getvalue() == settled
