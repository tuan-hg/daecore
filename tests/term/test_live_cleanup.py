"""Failed entry must release its own display and leave the next operation usable."""
import logging
import threading
from contextlib import ExitStack, contextmanager

import pytest
from rich.live import Live

from daecore import term
from daecore.term import live_region
from tests.term.shape import redrawn, terminal_screen
from tests.term.streams import ColorTTY


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '80')
    _forget_displays()  # Another test in this process may have left one open.
    yield ColorTTY()
    _forget_displays()


def _forget_displays():
    for renderer in list(live_region._LIVE_RENDERERS.values()):
        renderer.stop()
    for registry in (live_region._LIVE_RENDERERS, live_region._ACTIVE_LIFECYCLE_FLOWS, live_region._ROWS):
        registry.clear()
    live_region._LIVE_STREAMS.clear()
    live_region._detach_log_bridge()


@contextmanager
def indicator(kind, stream):
    with ExitStack() as stack:
        if kind == 'task':
            stack.enter_context(term.task('Working', stream=stream))
        elif kind == 'bar':
            bar = stack.enter_context(term.Progress('Working', 10, stream=stream))
            bar.update(1)
        else:
            flow = stack.enter_context(owner(kind, stream))
            flow.stage('apply', 'Working')
        yield


def owner(kind, stream):
    return term.lifecycle('Operation', stream=stream) if kind == 'lifecycle' else term.child_flow(stream=stream)


def nested(kind, stream):
    return term.task('Nested work', stream=stream) if kind == 'task' else term.Progress('Nested work', 10, stream=stream)


def assert_released():
    assert not live_region._LIVE_STREAMS
    assert not live_region._LIVE_RENDERERS
    assert not live_region._ACTIVE_LIFECYCLE_FLOWS
    assert not live_region._ROWS
    assert not logging.getLogger().handlers


def shown(stream) -> str:
    return '\n'.join(redrawn(stream))


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('partial', [False, True])
def test_a_display_that_cannot_start_cleans_up_and_allows_reuse(terminal, monkeypatch, kind, failure, partial):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    original = Live.start
    renderers = []

    def fail_once(renderer, *args, **kwargs):
        if renderers:
            return original(renderer, *args, **kwargs)
        renderers.append(renderer)
        if partial:
            original(renderer, *args, **kwargs)
        raise failure('renderer startup')

    with monkeypatch.context() as fault:
        fault.setattr(Live, 'start', fail_once)
        if failure is RuntimeError:
            with indicator(kind, terminal):
                pass  # ordinary display failure preserves the work
        else:
            with pytest.raises(failure, match='renderer startup'), indicator(kind, terminal):
                pytest.fail('interrupted startup must not run the body')
    assert not renderers[0].is_started
    assert renderers[0]._refresh_thread is None
    assert_released()
    with term.task('Next operation', stream=terminal):
        assert live_region._LIVE_RENDERERS[id(terminal)].is_started
        assert 'Next operation' in shown(terminal)


@pytest.mark.parametrize('seam', ['write', 'flush'])
@pytest.mark.parametrize('when', ['entry', 'finish'])
def test_flow_output_failure_releases_ownership(terminal, monkeypatch, seam, when):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    flow = term.lifecycle('Operation', stream=terminal)
    if when == 'finish':
        flow.__enter__()
        flow.stage('apply', 'Working', settled='Work verified')
    with monkeypatch.context() as fault:
        fault.setattr(terminal, seam, lambda *args: (_ for _ in ()).throw(OSError('output failed')))
        with pytest.raises(OSError, match='output failed'):
            if when == 'entry':
                flow.__enter__()
            else:
                flow.finish('complete')
    assert_released()
    with term.lifecycle('Next operation', stream=terminal) as next_flow:
        next_flow.stage('apply', 'Working')
        next_flow.finish('complete')
    assert 'Complete' in '\n'.join(terminal_screen(terminal.getvalue()))


@pytest.mark.parametrize('kind', ['lifecycle', 'child'])
@pytest.mark.parametrize('work', ['task', 'bar'])
@pytest.mark.parametrize('drawn', [False, True])
def test_interrupted_nested_work_gives_the_row_back(terminal, monkeypatch, kind, work, drawn):
    """Ctrl-C can arrive while the row draws the nested work's first or last change."""
    original = Live.refresh

    def interrupt(renderer):
        if drawn or threading.current_thread() is not threading.main_thread():
            original(renderer)
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt('drawing')

    with owner(kind, terminal) as flow:
        flow.stage('apply', 'Parent work')
        with monkeypatch.context() as fault:
            fault.setattr(Live, 'refresh', interrupt)
            with pytest.raises(KeyboardInterrupt, match='drawing'), nested(work, terminal):
                pytest.fail('interrupted entry must not run')
        assert 'Nested work' not in shown(terminal) and 'Parent work' in shown(terminal)

        active = nested(work, terminal).__enter__()
        with monkeypatch.context() as fault:
            fault.setattr(Live, 'refresh', interrupt)
            with pytest.raises(KeyboardInterrupt, match='drawing'):
                active.close() if work == 'bar' else active.stop()
        assert 'Nested work' not in shown(terminal) and 'Parent work' in shown(terminal)
        assert live_region._ACTIVE_LIFECYCLE_FLOWS[id(terminal)] is flow
        with term.task('Following work', stream=terminal):
            assert 'Following work' in shown(terminal)
        assert 'Parent work' in shown(terminal)


@pytest.mark.parametrize('kind', ['lifecycle', 'child'])
def test_a_flow_clears_its_live_row_once_its_last_activity_ends(terminal, kind):
    with owner(kind, terminal) as flow:
        with term.task('Checking stores', stream=terminal):
            pass
        # Nothing is running, so no finished activity keeps spinning on screen.
        assert 'Checking stores' not in shown(terminal)
        flow.finish('complete')


def test_a_flow_that_opened_inside_another_gives_the_screen_back(terminal, monkeypatch):
    """A command that composes another keeps its row, its flow and its later steps."""
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    with term.lifecycle('Outer command', stream=terminal) as outer:
        outer.stage('apply', 'Outer work')
        with term.lifecycle('Inner command', stream=terminal) as inner:
            inner.stage('apply', 'Inner work')
            assert 'Inner work' in shown(terminal)
            inner.finish('complete')
        assert 'Outer work' in shown(terminal)
        assert live_region._ACTIVE_LIFECYCLE_FLOWS[id(terminal)] is outer
        with term.Progress('Outer bar', 10, stream=terminal) as bar:
            bar.update(3)
            assert '3/10' in shown(terminal)
        outer.finish('complete')
    assert_released()


def test_loading_shows_its_label_only_while_the_body_runs(terminal, capsys):
    with term.lifecycle('Operation', stream=terminal) as flow:
        with term.loading('Reading the store', flow=flow):
            assert 'Reading the store' in shown(terminal)
        with pytest.raises(ValueError), term.loading('Writing the store', flow=flow):
            raise ValueError('disk failed')
        flow.finish('failed', title='Nothing written')
    screen = '\n'.join(terminal_screen(terminal.getvalue()))
    # The command reports the outcome; the loader leaves no row and tells no failure itself.
    assert 'Reading the store' not in screen and 'Writing the store' not in screen
    assert screen.count('✗') == 1 and '✗ Nothing written' in screen
    with term.loading('Without a flow', flow=None):
        pass
    assert capsys.readouterr() == ('', '')


def test_task_cancellation_is_distinct_from_failure(terminal):
    with pytest.raises(KeyboardInterrupt), term.task('Cancelled work', stream=terminal):
        raise KeyboardInterrupt
    text = '\n'.join(terminal_screen(terminal.getvalue()))
    assert text.count('cancelled') == 1
    assert 'KeyboardInterrupt' not in text
    assert '✗' not in text
    with pytest.raises(ValueError, match='real failure'), term.task('Failed work', stream=terminal):
        raise ValueError('real failure')
    text = '\n'.join(terminal_screen(terminal.getvalue()))
    assert '✗ Failed work' in text
    # Exception class names belong to the crash frame, never routine rows.
    assert 'ValueError' not in text


@pytest.mark.parametrize('kind', ['standalone', 'lifecycle', 'child'])
@pytest.mark.parametrize('seam', ['stop', 'start'])
def test_interrupted_output_pause_restores_ownership(terminal, monkeypatch, kind, seam):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    original = getattr(Live, seam)

    def interrupt(renderer, *args, **kwargs):
        original(renderer, *args, **kwargs)
        raise KeyboardInterrupt('pause')

    with ExitStack() as stack:
        if kind != 'standalone':
            stack.enter_context(owner(kind, terminal)).stage('apply', 'Parent work')
        with term.Progress('Working', 10, stream=terminal) as bar:
            bar.update(1)
            with monkeypatch.context() as fault:
                fault.setattr(Live, seam, interrupt)
                with pytest.raises(KeyboardInterrupt, match='pause'), term.suspend_live_output(stream=terminal):
                    pass
            assert id(terminal) in live_region._LIVE_STREAMS
        if kind != 'standalone':
            assert 'Parent work' in shown(terminal)
    assert_released()


def test_failed_independent_terminal_does_not_borrow_or_release_parent(terminal, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    other = ColorTTY()
    original = Live.start

    def interrupt(renderer, *args, **kwargs):
        if renderer.console.file is other:
            raise KeyboardInterrupt('other terminal')
        return original(renderer, *args, **kwargs)

    with term.lifecycle('Parent', stream=terminal) as parent:
        parent.stage('apply', 'Parent work')
        with monkeypatch.context() as fault:
            fault.setattr(Live, 'start', interrupt)
            with pytest.raises(KeyboardInterrupt, match='other terminal'), term.task('Other work', stream=other):
                pytest.fail('failed independent entry must not run')
        assert live_region._LIVE_STREAMS == {id(terminal)} and set(live_region._ROWS) == {id(terminal)}
        assert logging.getLogger().handlers
        assert 'Parent work' in shown(terminal)
    assert_released()


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
def test_failed_verdict_cannot_replace_work_failure(terminal, monkeypatch, kind):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    with monkeypatch.context() as fault:
        with pytest.raises(ValueError, match='work failed'), indicator(kind, terminal):
            def fail_write(*args):
                raise OSError('verdict failed')

            fault.setattr(terminal, 'write', fail_write)
            raise ValueError('work failed')
    assert_released()


@pytest.mark.parametrize('borrowed', [False, True])
def test_a_paused_row_stays_silent_and_a_broken_one_goes_on_as_lines(terminal, monkeypatch, borrowed):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    with ExitStack() as stack:
        if borrowed:
            stack.enter_context(term.child_flow(stream=terminal)).stage('apply', 'Parent work')
        bar = stack.enter_context(term.Progress('Working', 10, stream=terminal))
        bar.update(1)
        with monkeypatch.context() as fault:
            def fail_start(_renderer, *_args, **_kwargs):
                raise RuntimeError('repaint unavailable')

            fault.setattr(Live, 'start', fail_start)
            with term.suspend_live_output(stream=terminal):
                before = terminal.getvalue()
                bar.update(2)
                assert id(terminal) not in live_region._LIVE_RENDERERS
                assert terminal.getvalue() == before
        bar.update(3)
        assert '30%' in '\n'.join(terminal_screen(terminal.getvalue()))
    assert_released()


@pytest.mark.filterwarnings('error::pytest.PytestUnhandledThreadExceptionWarning')
def test_a_terminal_that_vanishes_between_changes_ends_the_row_and_not_the_work(terminal, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    before = set(threading.enumerate())
    with monkeypatch.context() as fault, term.lifecycle('Operation', stream=terminal) as flow:
        flow.stage('apply', 'Long work')
        redrawing, = set(threading.enumerate()) - before
        fault.setattr(terminal, 'write', lambda _text: (_ for _ in ()).throw(OSError('the console went away')))
        redrawing.join(timeout=5)
        assert not redrawing.is_alive()
        flow.stage('apply', 'Later work')
        fault.undo()
        flow.finish('complete')
    assert any(row.startswith('✓ Complete') for row in terminal_screen(terminal.getvalue()))
    assert_released()


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
def test_partial_cursor_write_restores_cursor_and_allows_reuse(terminal, monkeypatch, kind):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    original = terminal.write
    failed = False

    def partial_write(text):
        nonlocal failed
        written = original(text)
        if not failed and '\x1b[?25l' in text:
            failed = True
            raise OSError('partial cursor write')
        return written

    with monkeypatch.context() as fault:
        fault.setattr(terminal, 'write', partial_write)
        with indicator(kind, terminal):
            pass
    text = terminal.getvalue()
    assert failed
    assert text.rfind('\x1b[?25h') > text.rfind('\x1b[?25l')
    assert_released()
    with term.task('Following work', stream=terminal):
        assert live_region._LIVE_RENDERERS[id(terminal)].is_started
