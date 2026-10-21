"""Failed entry must release its own display and leave the next operation usable."""
import logging
from contextlib import ExitStack, contextmanager

import pytest
from rich.progress import Progress as RichProgress

from daecore import term
from daecore.term import live_region
from tests.term.shape import terminal_screen
from tests.term.streams import ColorTTY


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '80')
    stream = ColorTTY()
    yield stream
    # Isolate a failing regression; assertions below run before this cleanup.
    for renderer in list(live_region._LIVE_RENDERERS.values()):
        renderer.stop()
    live_region._LIVE_RENDERERS.clear()
    live_region._ACTIVE_LIFECYCLE_RAILS.clear()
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
            flow = stack.enter_context(
                term.lifecycle('Operation', stream=stream) if kind == 'lifecycle'
                else term.child_flow(stream=stream)
            )
            flow.stage('apply', 'Working')
        yield


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('seam', ['before_start', 'start', 'add_task'])
def test_partial_renderer_start_cleans_up_and_allows_reuse(terminal, monkeypatch, kind, failure, seam):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    method = 'start' if seam == 'before_start' else seam
    original = getattr(RichProgress, method)
    renderers = []

    def fail_after_start(renderer, *args, **kwargs):
        if not renderers and seam == 'before_start':
            renderers.append(renderer)
            raise failure('renderer startup')
        result = original(renderer, *args, **kwargs)
        if not renderers:
            renderers.append(renderer)
            raise failure('renderer startup')
        return result

    with monkeypatch.context() as fault:
        fault.setattr(RichProgress, method, fail_after_start)
        if failure is RuntimeError:
            with indicator(kind, terminal):
                pass  # ordinary display failure preserves the work
        else:
            with pytest.raises(failure, match='renderer startup'), indicator(kind, terminal):
                pytest.fail('interrupted startup must not run the body')
    try:
        assert not renderers[0].live.is_started
        assert renderers[0].live._refresh_thread is None
        assert not live_region._LIVE_STREAMS
        assert not live_region._LIVE_RENDERERS
        assert not live_region._ACTIVE_LIFECYCLE_RAILS
        assert not logging.getLogger().handlers
        with term.task('Next operation', stream=terminal) as task:
            assert task._rich[0].live.is_started
        assert 'Next operation' in '\n'.join(terminal_screen(terminal.getvalue()))
    finally:
        # Partial startup is not yet in the registry on the broken baseline.
        renderers[0].stop()


@pytest.mark.parametrize('seam', ['write', 'flush'])
@pytest.mark.parametrize('when', ['entry', 'finish'])
def test_rail_output_failure_releases_ownership(terminal, monkeypatch, seam, when):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    rail = term.lifecycle('Operation', stream=terminal)
    if when == 'finish':
        rail.__enter__()
        rail.stage('apply', 'Working', settled='Work verified')
    with monkeypatch.context() as fault:
        fault.setattr(terminal, seam, lambda *args: (_ for _ in ()).throw(OSError('output failed')))
        with pytest.raises(OSError, match='output failed'):
            if when == 'entry':
                rail.__enter__()
            else:
                rail.finish('complete')
    assert not live_region._LIVE_STREAMS
    assert not live_region._LIVE_RENDERERS
    assert not live_region._ACTIVE_LIFECYCLE_RAILS
    assert not logging.getLogger().handlers
    with term.lifecycle('Next operation', stream=terminal) as next_rail:
        next_rail.stage('apply', 'Working')
        next_rail.finish('complete')
    assert 'Complete' in '\n'.join(terminal_screen(terminal.getvalue()))


@pytest.mark.parametrize('owner', ['lifecycle', 'child'])
@pytest.mark.parametrize('nested', ['task', 'bar'])
@pytest.mark.parametrize('after_update', [False, True])
def test_failed_nested_entry_restores_parent_activity(terminal, monkeypatch, owner, nested, after_update):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    flow = term.lifecycle('Operation', stream=terminal) if owner == 'lifecycle' else term.child_flow(stream=terminal)
    with flow:
        flow.stage('apply', 'Parent work')
        original = RichProgress.update

        def interrupt_update(renderer, *args, **kwargs):
            if kwargs.get('description') == 'Nested work':
                if after_update:
                    original(renderer, *args, **kwargs)
                    renderer.refresh()
                raise KeyboardInterrupt('nested entry')
            return original(renderer, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(RichProgress, 'update', interrupt_update)
            context = term.task('Nested work', stream=terminal) if nested == 'task' else term.Progress('Nested work', 10, stream=terminal)
            with pytest.raises(KeyboardInterrupt, match='nested entry'), context:
                pytest.fail('interrupted entry must not run')
        visible = '\n'.join(terminal_screen(terminal.getvalue()))
        assert 'Parent work' in visible
        assert 'Nested work' not in visible
        assert live_region._ACTIVE_LIFECYCLE_RAILS[id(terminal)] is flow
        assert id(terminal) in live_region._LIVE_STREAMS
        with term.task('Following work', stream=terminal):
            pass
        assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))


@pytest.mark.parametrize('owner', ['lifecycle', 'child'])
def test_interrupted_borrowed_bar_restores_parent(terminal, monkeypatch, owner):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    flow = term.lifecycle('Operation', stream=terminal) if owner == 'lifecycle' else term.child_flow(stream=terminal)
    with flow:
        flow.stage('apply', 'Parent work')
        original = RichProgress.add_task

        def interrupt_bar(renderer, description, *args, **kwargs):
            if description == 'Nested work':
                raise KeyboardInterrupt('bar entry')
            return original(renderer, description, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(RichProgress, 'add_task', interrupt_bar)
            with pytest.raises(KeyboardInterrupt, match='bar entry'):
                with term.Progress('Nested work', 10, stream=terminal) as bar:
                    bar.update(1)
        assert id(terminal) in live_region._LIVE_STREAMS
        assert flow._rich[0].live.is_started
        assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))


@pytest.mark.parametrize('kind', ['lifecycle', 'child'])
def test_a_flow_clears_its_live_row_once_its_last_activity_ends(terminal, kind):
    with term.lifecycle('Operation', stream=terminal) if kind == 'lifecycle' else term.child_flow(stream=terminal) as flow:
        with term.task('Checking stores', stream=terminal):
            pass
        # Nothing is running, so no finished activity keeps spinning on screen.
        assert not any('Checking stores' in row for row in terminal_screen(terminal.getvalue()))
        flow.finish('complete')


def test_loading_shows_its_label_only_while_the_body_runs(terminal, capsys):
    with term.lifecycle('Operation', stream=terminal) as flow:
        with term.loading('Reading the store', flow=flow):
            assert any('Reading the store' in row for row in terminal_screen(terminal.getvalue()))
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


def test_task_cancellation_is_distinct_from_failure(terminal, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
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


@pytest.mark.parametrize('owner', ['standalone', 'lifecycle', 'child'])
@pytest.mark.parametrize('seam', ['stop', 'start'])
def test_interrupted_output_pause_restores_ownership(terminal, monkeypatch, owner, seam):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    with ExitStack() as stack:
        flow = None
        if owner != 'standalone':
            flow = stack.enter_context(term.lifecycle('Operation', stream=terminal) if owner == 'lifecycle'
                                       else term.child_flow(stream=terminal))
            flow.stage('apply', 'Parent work')
        with term.Progress('Working', 10, stream=terminal) as bar:
            bar.update(1)
            renderer = bar._rich[0]
            original = getattr(renderer, seam)

            def interrupt():
                original()
                raise KeyboardInterrupt('pause')

            with monkeypatch.context() as fault:
                fault.setattr(renderer, seam, interrupt)
                with pytest.raises(KeyboardInterrupt, match='pause'):
                    with term.suspend_live_output(stream=terminal):
                        pass
            assert id(terminal) in live_region._LIVE_STREAMS
        if flow is not None:
            assert flow._rich[0].live.is_started
            assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))
    assert not live_region._LIVE_STREAMS
    assert not live_region._LIVE_RENDERERS
    assert not logging.getLogger().handlers


@pytest.mark.parametrize('owner', ['lifecycle', 'child'])
def test_interrupted_bar_close_returns_parent_row_immediately(terminal, monkeypatch, owner):
    flow = term.lifecycle('Operation', stream=terminal) if owner == 'lifecycle' else term.child_flow(stream=terminal)
    with flow:
        flow.stage('apply', 'Parent work')
        with term.Progress('Nested work', 10, stream=terminal) as bar:
            bar.update(1)
            renderer = bar._rich[0]
            original = renderer.stop

            def interrupt():
                original()
                raise KeyboardInterrupt('closing bar')

            with monkeypatch.context() as fault:
                fault.setattr(renderer, 'stop', interrupt)
                with pytest.raises(KeyboardInterrupt, match='closing bar'):
                    bar.close()
            assert flow._rich[0].live.is_started
            assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))


def test_failed_independent_terminal_does_not_borrow_or_release_parent(terminal, monkeypatch):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    other = ColorTTY()
    with term.lifecycle('Parent', stream=terminal) as parent:
        parent.stage('apply', 'Parent work')
        original = RichProgress.add_task

        def interrupt(renderer, description, *args, **kwargs):
            if renderer.console.file is other:
                raise KeyboardInterrupt('other terminal')
            return original(renderer, description, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(RichProgress, 'add_task', interrupt)
            with pytest.raises(KeyboardInterrupt, match='other terminal'), term.task('Other work', stream=other):
                pytest.fail('failed independent entry must not run')
        assert id(terminal) in live_region._LIVE_STREAMS
        assert id(other) not in live_region._LIVE_STREAMS
        assert live_region._LIVE_RENDERERS[id(terminal)] is parent._rich[0]
        assert parent._rich[0].live.is_started
        assert logging.getLogger().handlers
        assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))
    assert not logging.getLogger().handlers


@pytest.mark.parametrize('kind', ['task', 'bar', 'lifecycle', 'child'])
def test_failed_verdict_cannot_replace_work_failure(terminal, monkeypatch, kind):
    monkeypatch.setattr(logging.getLogger(), 'handlers', [])
    with monkeypatch.context() as fault:
        with pytest.raises(ValueError, match='work failed'), indicator(kind, terminal):
            def fail_write(*args):
                raise OSError('verdict failed')

            fault.setattr(terminal, 'write', fail_write)
            raise ValueError('work failed')
    assert not live_region._LIVE_STREAMS
    assert not live_region._LIVE_RENDERERS
    assert not live_region._ACTIVE_LIFECYCLE_RAILS
    assert not logging.getLogger().handlers


@pytest.mark.parametrize('owner', ['lifecycle', 'child'])
@pytest.mark.parametrize('operation', ['pause', 'borrow'])
def test_interrupted_spinner_pause_restores_parent_before_return(terminal, monkeypatch, owner, operation):
    flow = term.lifecycle('Operation', stream=terminal) if owner == 'lifecycle' else term.child_flow(stream=terminal)
    with flow:
        flow.stage('apply', 'Parent work')
        original = flow._rich[0].stop

        def interrupt():
            original()
            raise KeyboardInterrupt('spinner pause')

        with monkeypatch.context() as fault:
            fault.setattr(flow._rich[0], 'stop', interrupt)
            with pytest.raises(KeyboardInterrupt, match='spinner pause'):
                if operation == 'pause':
                    with term.suspend_live_output(stream=terminal):
                        pytest.fail('failed pause must not run')
                else:
                    with term.Progress('Borrowed work', 10, stream=terminal) as bar:
                        try:
                            bar.update(1)
                        except KeyboardInterrupt:
                            assert flow._rich[0].live.is_started
                            raise
        assert flow._rich[0].live.is_started
        assert 'Parent work' in '\n'.join(terminal_screen(terminal.getvalue()))


@pytest.mark.parametrize('borrowed', [False, True])
def test_next_update_recovers_failed_resume_but_respects_an_active_pause(terminal, monkeypatch, borrowed):
    with ExitStack() as stack:
        if borrowed:
            flow = stack.enter_context(term.child_flow(stream=terminal))
            flow.stage('apply', 'Parent work')
        bar = stack.enter_context(term.Progress('Working', 10, stream=terminal))
        bar.update(1)
        previous = bar._rich[0]
        with monkeypatch.context() as fault:
            def fail_start():
                raise RuntimeError('repaint unavailable')

            fault.setattr(previous, 'start', fail_start)
            with term.suspend_live_output(stream=terminal):
                before = terminal.getvalue()
                bar.update(2)
                assert not previous.live.is_started
                assert terminal.getvalue() == before
        bar.update(3)
        assert bar._rich[0].live.is_started
        assert live_region._LIVE_RENDERERS[id(terminal)] is bar._rich[0]
        assert '30%' in '\n'.join(terminal_screen(terminal.getvalue()))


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
    assert not live_region._LIVE_STREAMS
    assert not live_region._LIVE_RENDERERS
    assert not logging.getLogger().handlers
    with term.task('Following work', stream=terminal) as following:
        assert following._rich[0].live.is_started
