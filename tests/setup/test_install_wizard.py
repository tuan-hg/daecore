"""Real keyboard, layout and progress boundaries of the production wizard."""
from __future__ import annotations

import io
import re
from types import SimpleNamespace

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input.defaults import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output

from daecore import term
from daecore.setup.bootstrap.types import InstallBack, StepResult
from daecore.setup.bootstrap.wizard import InstallWizard, Transcript, WizardFlow


class TerminalBuffer(io.StringIO):
    encoding = 'utf-8'

    def isatty(self):
        return True


@pytest.mark.parametrize('width', [28, 48, 100])
def test_real_keyboard_selection_survives_resize_and_restores_terminal(monkeypatch, width):
    import prompt_toolkit.application

    monkeypatch.delenv('NO_COLOR', raising=False)
    raw = TerminalBuffer()
    size = [Size(rows=14, columns=width)]
    output = Vt100_Output(raw, lambda: size[0], term='xterm-256color')
    frames = []
    real_application = prompt_toolkit.application.Application
    with create_pipe_input() as pipe:
        def application(**kwargs):
            app = real_application(**kwargs)
            def rendered(sender):
                screen = sender.renderer._last_screen
                if screen is None:
                    return
                lines = [''.join(screen.data_buffer[y][x].char for x in range(size[0].columns))
                         for y in range(size[0].rows)]
                frames.append('\n'.join(lines))
                if len(frames) == 1:
                    pipe.send_text(' \x1b[B ')
                    size[0] = Size(rows=18, columns=width + 9)
                    sender.invalidate()
                elif len(frames) == 2:
                    pipe.send_text('\r')
            app.after_render += rendered
            return app
        monkeypatch.setattr(prompt_toolkit.application, 'Application', application)
        wizard = InstallWizard(stream=raw, input=pipe, output=output)
        answer = wizard.page(1, 'Connect your agents', ['No agent is installed by this selection.'],
                             [('one', 'First agent', 'Detected', True),
                              ('two', 'Another agent', 'Not detected · configuration will be prepared', False)])
    assert answer == {'two'}
    assert len(frames) >= 2
    assert all('cancel' in frame for frame in frames)
    assert '\x1b[?1049h' in raw.getvalue()
    assert '\x1b[?1049l' in raw.getvalue()
    assert '\x1b[?25h' in raw.getvalue()
    # The page keeps its weight on a real terminal: the header is bold.
    assert re.search(r'\x1b\[[0-9;]*1m  Daecore setup', raw.getvalue())


def test_the_page_never_shows_the_terminals_caret(monkeypatch):
    """The `›` mark is the one sign of focus. A caret would jump to the top whenever
    the page scrolls to reveal its text, as Up on the first choice does."""
    import prompt_toolkit.application

    raw = TerminalBuffer()
    caret = []
    real_application = prompt_toolkit.application.Application
    with create_pipe_input() as pipe:
        def application(**kwargs):
            app = real_application(**kwargs)

            def rendered(sender):
                screen = sender.renderer._last_screen
                if screen is not None:
                    caret.append(screen.show_cursor)
                    if len(caret) == 1:
                        pipe.send_text('\x1b[A')
                    elif len(caret) == 2:
                        pipe.send_text('\x1b[B\x1b[B\r')
            app.after_render += rendered
            return app
        monkeypatch.setattr(prompt_toolkit.application, 'Application', application)
        wizard = InstallWizard(stream=raw, input=pipe,
                               output=Vt100_Output(raw, lambda: Size(rows=14, columns=60), term='xterm-256color'))
        wizard.page(1, 'Connect your agents', ['No agent is installed by this selection.'],
                    [('one', 'First agent', 'Detected', True), ('two', 'Another agent', 'Not detected', False)])
    assert len(caret) >= 2
    assert not any(caret)


@pytest.mark.parametrize(('keys', 'exception'), [('\x1b', InstallBack), ('\x03', KeyboardInterrupt)])
def test_back_and_cancel_restore_terminal_without_granting_approval(keys, exception):
    raw = io.StringIO()
    with create_pipe_input() as pipe:
        wizard = InstallWizard(stream=raw, input=pipe,
                               output=Vt100_Output(raw, lambda: Size(rows=24, columns=80)))
        wizard.visited = [0, 1]
        pipe.send_text(keys)
        with pytest.raises(exception):
            wizard.page(3, 'Review installation', ['Exact changes are listed here.'], install=True)
    assert wizard.result is None
    assert wizard.resume == (1 if exception is InstallBack else 0)
    assert '\x1b[?1049l' in raw.getvalue()
    assert '\x1b[?25h' in raw.getvalue()


def test_consent_choice_covers_every_route_without_selecting_another_source():
    raw = io.StringIO()
    first = SimpleNamespace(consent_key='first', kind='claude-code', files=('a',), path='one')
    other_route = SimpleNamespace(consent_key='first', kind='claude-code', files=('b',), path='two')
    other = SimpleNamespace(consent_key='other', kind='codex', files=('c',), path='three')
    with create_pipe_input() as pipe:
        wizard = InstallWizard(stream=raw, input=pipe,
                               output=Vt100_Output(raw, lambda: Size(rows=24, columns=80)))
        pipe.send_text('\x1b[B \r')
        selected = wizard.memory([first, other_route, other])
    assert selected == [first, other_route]


def test_measured_progress_uses_one_owner_and_clears_at_next_activity():
    output = Transcript()
    with WizardFlow(output) as flow:
        with term.Progress('Real work', 20, stream=output) as progress:
            progress.update(7)
            assert (flow.measured.label, flow.measured.done, flow.measured.total) == ('Real work', 7, 20)
            assert progress._rich is None
        assert flow.measured is None
        with term.task('Unknown duration', stream=output):
            assert flow.measured is None
            assert flow._display_state()[0] == 'Unknown duration'


def test_progress_screen_keeps_footer_at_small_height():
    from daecore.term._console import console_for
    wizard = InstallWizard(stream=io.StringIO())
    console = console_for(wizard.stream, width=28, height=12)
    wizard.live = SimpleNamespace(console=console)
    wizard.completed = [(f'Step {i}', StepResult(str(i), 'ok'), 1.5) for i in range(12)]
    console.print(wizard._progress())
    rendered = wizard.stream.getvalue()
    assert 'stops setup' in rendered
    assert 'earlier steps completed' in rendered


def test_transcript_is_bounded_and_handles_partial_lines():
    output = Transcript()
    output.write('half')
    output.write(' line\n' + 'x' * 5000 + '\n')
    assert output.lines[0] == 'half line'
    assert len(output.lines[1]) == 4096
    output.write('row\n' * 300)
    assert len(output.lines) == 160


@pytest.mark.parametrize(('content', 'expected'), [
    ('LEFT\x1b[2J\x1b[HRIGHT', 'LEFTRIGHT'),
    ('LEFT\x1b[31mRIGHT\x1b[0m', 'LEFTRIGHT'),
    ('LEFT\u2028RIGHT', r'LEFT\u2028RIGHT'),
    ('LEFT\x85RIGHT', r'LEFT\x85RIGHT'),
    ('LEFT\x0bRIGHT', r'LEFT\x0bRIGHT'),
    ('LEFT\x00RIGHT', r'LEFT\x00RIGHT'),
    ('LEFT\x1b[', r'LEFT\x1b['),
])
def test_captured_and_failure_output_keep_literal_text_without_child_controls(content, expected):
    from daecore.term._console import console_for

    wizard = InstallWizard(stream=io.StringIO())
    wizard.transcript.write(content)
    assert wizard.transcript.snapshot() == (expected,)
    wizard.transcript.write('\n')
    assert wizard.transcript.snapshot() == (expected,)
    # Raw captured lines stay off the progress screen.
    console_for(wizard.stream, width=100).print(wizard._progress())
    assert expected not in wizard.stream.getvalue()
    wizard.stream.seek(0)
    wizard.stream.truncate()
    wizard.failure_details()
    assert wizard.stream.getvalue() == expected + '\n'


def test_a_failure_shows_each_reported_problem_once_and_nothing_else():
    wizard = InstallWizard(stream=io.StringIO())
    refusal = ("  ✗ This device does not have enough memory for Daecore's models\n"
               '    the models need about 1.9 GiB and this device has 1.0 GiB; nothing was downloaded\n')
    wizard.transcript.write('Context\n  scope  this user account\n' + refusal + '  plan summary line\n'
                            + refusal + '✗ Failed · 0.4s\n')
    assert wizard.failure_problems() is True
    assert wizard.stream.getvalue() == refusal + '✗ Failed · 0.4s\n'


def test_shutdown_drains_child_output_written_after_an_empty_read(monkeypatch):
    import os
    import subprocess
    import sys
    import threading

    from daecore.setup.bootstrap import wizard as module

    # Pause the real reader after its empty syscall, then let a real child write
    # and exit before shutdown wakes it. No read result or output is simulated.
    ready, release = threading.Event(), threading.Event()
    stopped, timed_out = threading.Event(), threading.Event()

    def read(descriptor, length):
        try:
            return os.read(descriptor, length)
        except BlockingIOError:
            if not ready.is_set():
                ready.set()
                if not release.wait(10):
                    raise TimeoutError('reader was not released') from None
            raise

    def unlock():
        if not stopped.wait(10):
            timed_out.set()
        release.set()

    # Local adapters expose the real shutdown signal without changing threading
    # or subprocess behavior globally. Every OS operation still executes.
    monkeypatch.setattr(module, 'os', SimpleNamespace(
        pipe=os.pipe, set_blocking=os.set_blocking, read=read, close=os.close))
    monkeypatch.setattr(module, 'threading', SimpleNamespace(
        Event=lambda: stopped, Thread=threading.Thread, Lock=threading.Lock))
    helper = threading.Thread(target=unlock)
    try:
        helper.start()
        output = Transcript()
        with output.process_output():
            assert ready.wait(5)
            with subprocess.Popen([sys.executable, '-X', 'utf8', '-c',
                    'print("FINAL_BUFFERED_LINE", flush=True)'], stdin=subprocess.DEVNULL,
                    stdout=output, stderr=output) as child:
                assert child.wait(timeout=5) == 0
    finally:
        release.set()
        helper.join(timeout=5)
    assert not helper.is_alive()
    assert not timed_out.is_set()
    assert 'FINAL_BUFFERED_LINE' in output.snapshot()


@pytest.mark.parametrize('exit_code', [0, 7])
@pytest.mark.parametrize('handshake', [False, True])
def test_real_child_output_reaches_the_wizard_before_exit_and_survives_failure(exit_code, handshake):
    import os
    import subprocess
    import sys
    import time

    from daecore.subprocesses import console_handoff_kwargs

    wizard = InstallWizard(stream=TerminalBuffer())
    before = sys.stdout, sys.stderr
    with wizard.display():
        descriptor = wizard.transcript.fileno()
        options = console_handoff_kwargs()
        options['stdin'] = subprocess.PIPE  # real handshake; no timing-based child lifetime
        with subprocess.Popen([sys.executable, '-X', 'utf8', '-c',
                'import sys; print("Preparing · café", flush=True); '
                'print("Worker detail", file=sys.stderr, flush=True); '
                + ('sys.stdin.read(1); ' if handshake else '')
                + f'raise SystemExit({exit_code})'], **options) as child:
            try:
                if handshake:
                    deadline = time.monotonic() + 5
                    while 'Worker detail' not in wizard.transcript.snapshot() and time.monotonic() < deadline:
                        time.sleep(.01)
                    assert child.poll() is None
                    assert 'Preparing · café' in wizard.transcript.snapshot()
                    assert 'Worker detail' in wizard.transcript.snapshot()
                    child.stdin.write(b'x')
                    child.stdin.flush()
                assert child.wait(timeout=5) == exit_code
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
    assert (sys.stdout, sys.stderr) == before
    assert 'Preparing · café' in wizard.transcript.snapshot()
    assert 'Worker detail' in wizard.transcript.snapshot()
    with pytest.raises(OSError):
        os.fstat(descriptor)
    wizard.failure_details()
    assert 'Worker detail' in wizard.stream.getvalue()


@pytest.mark.parametrize('boundary', ['mode', 'thread'])
def test_child_output_startup_failure_releases_both_pipe_handles(monkeypatch, boundary):
    import os
    import threading

    output = Transcript()
    pipe = os.pipe()
    monkeypatch.setattr('daecore.setup.bootstrap.wizard.os.pipe', lambda: pipe)
    def refuse(*_args, **_kwargs):
        raise OSError('output startup refused')
    if boundary == 'mode':
        monkeypatch.setattr(os, 'set_blocking', refuse)
    else:
        monkeypatch.setattr(threading.Thread, 'start', refuse)
    with pytest.raises(OSError, match='output startup refused'):
        with output.process_output():
            pytest.fail('startup failure reached the body')
    for descriptor in pipe:
        with pytest.raises(OSError):
            os.fstat(descriptor)
    with pytest.raises(io.UnsupportedOperation):
        output.fileno()


@pytest.mark.parametrize('choice_page', [False, True])
@pytest.mark.parametrize('wrapped', [False, True])
def test_every_detail_remains_reachable_in_a_short_narrow_screen(monkeypatch, choice_page, wrapped):
    import prompt_toolkit.application

    raw = TerminalBuffer()
    size = Size(rows=14, columns=40)
    markers = {f'ROUTE{i:02d}' for i in range(20)}
    detail = (' ' if wrapped else '\n').join(f'ROUTE{i:02d} ' + 'x' * 42 for i in range(20))
    frames = []
    real_application = prompt_toolkit.application.Application
    with create_pipe_input() as pipe:
        def application(**kwargs):
            app = real_application(**kwargs)
            def rendered(sender):
                screen = sender.renderer._last_screen
                if screen is None:
                    return
                frames.append(''.join(screen.data_buffer[y][x].char
                                      for y in range(size.rows) for x in range(size.columns - 1)).replace(' ', ''))
                seen = {marker for marker in markers if any(marker in frame for frame in frames)}
                # A bounded real keyboard drill; a stuck viewport fails below.
                pipe.send_text('\r' if seen == markers or len(frames) >= 70 else '\x1b[6~')
            app.after_render += rendered
            return app
        monkeypatch.setattr(prompt_toolkit.application, 'Application', application)
        wizard = InstallWizard(stream=raw, input=pipe, output=Vt100_Output(raw, lambda: size))
        answer = wizard.page(2, 'Review all paths', [] if choice_page else [detail],
                             [('source', 'Selected memory source', detail, True)] if choice_page else ())
    assert {marker for marker in markers if any(marker in frame for frame in frames)} == markers
    assert answer == ({'source'} if choice_page else set())
    assert '\x1b[?1049l' in raw.getvalue()


def test_approval_discloses_retired_removal_and_relay_publication(monkeypatch, tmp_path):
    from daecore.setup.merge.types import MergeAction, MergePlan

    pages = []
    wizard = InstallWizard(stream=io.StringIO())
    monkeypatch.setattr(wizard, 'page', lambda _number, _title, page, **kw: pages.append(page))
    items = [SimpleNamespace(target_path=tmp_path / name, retires=object(), merge_plan=MergePlan(
        action=MergeAction.STALE_REFRESH, target_path=tmp_path / name, payload=payload,
        rationale='No longer installed: obsolete Daecore guidance.'))
        for name, payload in [('owned.md', None), ('shared.md', 'Keep user content')]]
    plan = SimpleNamespace(
        options=SimpleNamespace(refresh_templates=False, skip=()),
        accelerator=SimpleNamespace(label='CPU', notice=None),
        runtime_config=SimpleNamespace(config=SimpleNamespace(embedder_model='embedding', reranker_model='reranker')),
        setup=SimpleNamespace(advisories=(), host_plans=[SimpleNamespace(
            host='shared', enabled=True, planning_error=None, items=items)],
            relay=SimpleNamespace(needs_write=True, destination=tmp_path / 'relay.py')),
        native_memory=SimpleNamespace(selected=(), undecided=(), error=None), refresh=None,
        fs=SimpleNamespace(finding=None), orphan_manifest=None,
    )
    assert wizard.approve(plan) == (True, 0)
    # A removal is not what "connect my agents" suggests, so it shows without a key press.
    always = '\n'.join(pages[0].paragraphs)
    assert f'Remove owned file: {tmp_path / "owned.md"}' in always
    assert f'Remove retired Daecore configuration: {tmp_path / "shared.md"}' in always
    assert always.count('No longer installed: obsolete Daecore guidance.') == 2
    # Every file, the ordinary ones included, is one key away before approval.
    every = '\n'.join(pages[0].details)
    assert f'Create or update: {tmp_path / "relay.py"}' in every
    assert f'Remove owned file: {tmp_path / "owned.md"}' in every
    assert 'Update:' not in always + every
    assert pages[0].lead == 'Nothing changes until you press enter.'


def test_back_rebuilds_the_actual_plan_before_the_only_apply(install_project, monkeypatch):
    import prompt_toolkit.application

    from daecore.setup import bootstrap
    from daecore.setup.bootstrap.types import InstallOptions, InstallResult
    from daecore.setup.hosts import HOST_KEYS
    from tests._helpers.install_commands import unreachable_install_commands

    monkeypatch.setattr('daecore.setup.detection.detect_all', lambda: {
        key: SimpleNamespace(detected=key == 'codex', note='fixture detection') for key in HOST_KEYS})
    raw = TerminalBuffer()
    real_application = prompt_toolkit.application.Application
    visits = []
    applied = []
    with create_pipe_input() as pipe:
        wizard = InstallWizard(stream=raw, input=pipe,
                               output=Vt100_Output(raw, lambda: Size(rows=25, columns=90)))

        def application(**kwargs):
            app = real_application(**kwargs)
            page = wizard.visited[-1]
            visits.append(page)
            # Back on the agents page, the agent with settings found is the first row;
            # the row below it is the first one without, which this run adds.
            keys = '\x1b' if visits == [0, 1, 3] else '\x1b[B \r' if visits == [0, 1, 3, 1] else '\r'
            def rendered(sender):
                app.after_render -= rendered
                pipe.send_text(keys)
            app.after_render += rendered
            return app

        def apply(plan, **kwargs):
            applied.append(plan)
            assert visits == [0, 1, 3, 1, 3]
            assert set(plan.setup_hosts) == {'codex', HOST_KEYS[0]}
            return InstallResult(4)

        monkeypatch.setattr(prompt_toolkit.application, 'Application', application)
        monkeypatch.setattr('daecore.inference.system.system_details', lambda _: ('System: fixture',))
        monkeypatch.setattr(bootstrap, 'apply_install', apply)
        options = InstallOptions(skip=frozenset({'refresh', 'doctor'}), yes=False,
                                 refresh_templates=False, host=(), interactive_host_selection=True,
                                 commands=unreachable_install_commands())
        monkeypatch.setattr('daecore.setup.bootstrap.wizard.available', lambda _: True)
        monkeypatch.setattr('daecore.setup.bootstrap.wizard.InstallWizard', lambda: wizard)
        assert bootstrap.run_install(options) == 4
    assert len(applied) == 1
    assert '\x1b[?1049l' in raw.getvalue()


def test_no_color_keeps_the_animation_free_text_workflow(monkeypatch):
    from daecore.setup.bootstrap import wizard as ui

    monkeypatch.setattr(ui.sys, 'stdin', TerminalBuffer())
    monkeypatch.setattr(ui.sys, 'stdout', TerminalBuffer())
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.delenv('NO_COLOR', raising=False)
    options = SimpleNamespace(yes=False)
    assert ui.available(options)
    monkeypatch.setenv('NO_COLOR', '1')
    assert not ui.available(options)


def test_a_preflight_refusal_replays_a_failed_verdict(install_project, monkeypatch):
    """A refused preparation exits 1; the replayed verdict must not say Cancelled."""
    from daecore.setup import bootstrap
    from daecore.setup.bootstrap.types import InstallOptions, InstallPreparationError
    from tests._helpers.install_commands import unreachable_install_commands

    def refuse(_opts, **_kwargs):
        raise InstallPreparationError(1)

    wizard = InstallWizard(stream=TerminalBuffer())
    monkeypatch.setattr(bootstrap, 'prepare_install', refuse)
    monkeypatch.setattr('daecore.setup.bootstrap.wizard.available', lambda _: True)
    monkeypatch.setattr('daecore.setup.bootstrap.wizard.InstallWizard', lambda: wizard)
    options = InstallOptions(skip=frozenset(), yes=False, refresh_templates=False, host=('codex',),
                             commands=unreachable_install_commands())

    assert bootstrap.run_install(options) == 1
    replay = wizard.stream.getvalue()
    assert 'Setup did not finish' in replay
    assert 'Cancelled' not in replay


def test_a_failure_with_a_receipt_shows_its_verdict_once(install_project, monkeypatch, capsys):
    """The receipt closes with the verdict, so the problems shown above it leave the flow's own out."""
    import sys

    from daecore.setup import bootstrap
    from daecore.setup.bootstrap.types import InstallOptions, InstallResult
    from tests._helpers.install_commands import unreachable_install_commands

    wizard = InstallWizard(stream=TerminalBuffer())
    options = InstallOptions(skip=frozenset(), yes=False, refresh_templates=False, host=('codex',),
                             commands=unreachable_install_commands())
    plan = SimpleNamespace(options=options, setup_hosts=(), native_memory=SimpleNamespace(selected=()),
                           close=lambda: None)

    def fail_without_a_cause_on_the_receipt(_plan, *, flow, on_step):
        term.step('fail', 'Agent connections', detail='the configuration file is locked', stream=sys.stdout)
        flow.finish('failed', title='Setup did not finish', detail='readiness was not established')
        return InstallResult(1, steps=(StepResult('setup', 'failed'),))

    monkeypatch.setattr(bootstrap, 'prepare_install', lambda _opts, **_kwargs: plan)
    monkeypatch.setattr(wizard, 'approve', lambda _plan: (True, 0))
    monkeypatch.setattr(bootstrap, 'apply_install', fail_without_a_cause_on_the_receipt)
    monkeypatch.setattr('daecore.setup.bootstrap.wizard.available', lambda _: True)
    monkeypatch.setattr('daecore.setup.bootstrap.wizard.InstallWizard', lambda: wizard)

    assert bootstrap.run_install(options) == 1
    shown = wizard.stream.getvalue() + capsys.readouterr().out
    assert shown.count('the configuration file is locked') == 1
    assert shown.count('Setup did not finish') == 1


def test_display_restores_streams_when_work_raises():
    import sys
    stdout, stderr = sys.stdout, sys.stderr
    wizard = InstallWizard(stream=TerminalBuffer())
    with pytest.raises(RuntimeError, match='actual failure'):
        with wizard.display():
            assert sys.stdout is wizard.transcript
            raise RuntimeError('actual failure')
    assert sys.stdout is stdout and sys.stderr is stderr
    assert wizard.live is None
    assert '\x1b[?1049l' in wizard.stream.getvalue()
