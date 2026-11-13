"""Completed work survives while failed or cancelled work never looks complete."""
from __future__ import annotations

import pytest

from daecore import term
from tests.term.shape import terminal_screen
from tests.term.streams import ColorTTY, Plain, PlainTTY


@pytest.mark.parametrize('stream_type', [ColorTTY, PlainTTY, Plain])
def test_selected_stages_survive_child_output_and_precede_the_receipt(monkeypatch, stream_type):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    stream = stream_type()
    with term.lifecycle('Update Daecore', stream=stream) as flow:
        flow.stage('apply', 'Installing', settled='Update applied')
        with term.child_flow(stream=stream) as child:
            child.stage('verify', 'Child check', settled='Child complete')
            child.finish('complete', title='Child finished')
        flow.stage('verify', 'Verifying', settled='Installation verified')
        flow.complete_stage()
        term.panel('', [('Version', '0.2.0'), ('Service', 'Online')], stream=stream)
        flow.finish('complete', title='Updated')
    rendered = '\n'.join(terminal_screen(stream.getvalue()))
    assert rendered.index('Update applied') < rendered.index('Installation verified') < rendered.index('Version')
    assert rendered.index('Service') < rendered.index('Updated')
    assert rendered.count('Installation verified') == 1
    assert 'Child complete' not in rendered and 'Child finished' not in rendered
    if stream_type is PlainTTY:
        # Without animation, an interactive terminal keeps one line for each step that ran.
        assert rendered.count('Installing...') == 1 and rendered.count('Verifying...') == 1
    else:
        assert 'Installing' not in rendered and 'Verifying' not in rendered


@pytest.mark.parametrize('outcome', ['failed', 'partial', 'interrupted', 'exception', 'cancel'])
def test_failed_stage_is_not_settled_but_previous_work_remains(outcome):
    stream = Plain()
    try:
        with term.lifecycle('Update', stream=stream) as flow:
            flow.stage('preflight', 'Preparing', settled='Prepared')
            flow.stage('apply', 'Installing', settled='Applied')
            if outcome == 'exception':
                raise RuntimeError('disk full')
            if outcome == 'cancel':
                raise KeyboardInterrupt
            flow.stage(outcome, 'Unfinished')
            flow.finish(outcome)
    except (RuntimeError, KeyboardInterrupt):
        pass
    rendered = stream.getvalue()
    assert rendered.count('Prepared') == 1
    assert 'Applied' not in rendered and 'Complete' not in rendered


@pytest.mark.parametrize('width', [24, 42, 80])
def test_long_completion_retains_words_and_one_close_after_resize(monkeypatch, width):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '100')
    stream = ColorTTY()
    title = 'Update applied; completion needs attention'
    with term.lifecycle('Update Daecore', stream=stream) as flow:
        flow.stage('verify', 'Verifying', settled='Installation verified')
        monkeypatch.setenv('COLUMNS', str(width))
        flow.finish('failed', title=title, detail='Service could not start')
    lines = terminal_screen(stream.getvalue())
    # This fixture uses single-cell characters; measure the rendered screen.
    assert all(len(line) < width for line in lines), lines
    assert sum(line.startswith('✗ ') for line in lines) == 1
    text = ' '.join(' '.join(line.lstrip('✗ ') for line in lines).split())
    assert title in text and 'Service could not start' in text
    assert 'Installation verified' not in text

    stream = ColorTTY()
    with term.lifecycle('Update Daecore', stream=stream) as flow:
        flow.finish('failed', title=title, detail='X' * 42)
    lines = terminal_screen(stream.getvalue())
    assert all(len(line) < width for line in lines), lines
    assert ''.join(line.lstrip() for line in lines).count('X' * 42) == 1
