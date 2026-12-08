"""Full-screen review and progress for the interactive installation path.

Only rendering runs on a refresh thread. Planning and application stay on the
calling thread, so Ctrl-C unwinds their existing ownership and recovery guards.
"""
from __future__ import annotations

import io
import os
import re
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout

from daecore import term
from daecore.setup.bootstrap.types import InstallBack
from daecore.term.lifecycle import LifecycleFlow
from daecore.term.wizard import literal_transcript_line


def available(opts) -> bool:
    """Pipes, unattended approvals, dumb terminals and NO_COLOR keep the text workflow."""
    return (not opts.yes and sys.stdin.isatty() and sys.stdout.isatty() and term.use_unicode(sys.stdout)
            and term.use_color(sys.stdout) and os.environ.get('TERM', '').lower() != 'dumb')


class Transcript(io.TextIOBase):
    """Bound Python and child output without lending either the terminal screen."""
    encoding = 'utf-8'

    def __init__(self):
        self.lines = deque(maxlen=160)
        self.pending = ''
        self._lock = threading.Lock()
        self._child_fd = None

    def write(self, value):
        with self._lock:
            lines = re.split(r'\r\n|\r|\n', self.pending + value)
            self.lines.extend(literal_transcript_line(line[-4096:]) for line in lines[:-1])
            self.pending = lines[-1][-4096:]
        return len(value)

    def snapshot(self):
        with self._lock:
            return (*self.lines, *((literal_transcript_line(self.pending),) if self.pending else ()))

    def fileno(self):
        if self._child_fd is None:
            raise io.UnsupportedOperation('child output is not open')
        return self._child_fd

    @contextmanager
    def process_output(self):
        """Drain inherited child pipes while keeping one bounded screen owner."""
        import codecs

        read_fd, self._child_fd = os.pipe()
        stopped = threading.Event()

        def pump():
            decoder = io.IncrementalNewlineDecoder(
                codecs.getincrementaldecoder('utf-8')(errors='replace'), translate=True,
            )
            try:
                # Normal reads run until the owner closes. Shutdown drains at
                # most 1 MiB, so a stray inherited writer cannot hold the UI open.
                draining = 0
                while draining < 16:
                    closing = stopped.is_set()
                    try:
                        data = os.read(read_fd, 65536)
                    except BlockingIOError:
                        if closing:
                            break
                        stopped.wait(.025)
                        continue
                    if not data:
                        break
                    self.write(decoder.decode(data))
                    draining += int(closing)
                if draining == 16:
                    self.write('\nChild output reached the shutdown capture limit.\n')
                self.write(decoder.decode(b'', final=True))
            finally:
                os.close(read_fd)

        reader = threading.Thread(target=pump, name='daecore-wizard-output', daemon=True)
        try:
            os.set_blocking(read_fd, False)
            reader.start()
            yield
        finally:
            os.close(self._child_fd)
            self._child_fd = None
            stopped.set()
            if reader.ident is None:
                os.close(read_fd)
            else:
                reader.join()


class WizardFlow(LifecycleFlow):
    def __init__(self, stream):
        super().__init__('Daecore installation', stream=stream)
        self.measured = None

    def _set_live_state(self, *, reset_clock=False):
        if reset_clock:
            self.measured = None

    def _update_progress(self, event):
        self.measured = event
        return True


class InstallWizard:
    def __init__(self, *, stream=None, input=None, output=None):
        self.stream = stream or sys.stdout
        self.input, self.output = input, output
        self.transcript = Transcript()
        self.flow = WizardFlow(self.transcript)
        self.live = None
        self.resume = 0
        self.choices = {}
        self.visited = []
        self.completed = []
        self.current = 'Verifying installation requirements'
        self.began = self.started = time.monotonic()
        self.result = None
        self.plan = None

    @contextmanager
    def display(self):
        from daecore.term.wizard import progress_screen

        self.live = progress_screen(self.stream, self._progress)
        try:
            with self.transcript.process_output(), redirect_stdout(self.transcript), redirect_stderr(self.transcript), self.flow:
                with self.live:
                    yield self.flow
        finally:
            self.live = None

    def _progress(self):
        from daecore.term.capabilities import term_width
        from daecore.term.wizard import progress_frame

        if self.live is not None:
            self.live.console.width = max(1, term_width(self.stream) - 1)
        return progress_frame(title=self.current, elapsed=time.monotonic() - self.started,
                              measured_work=self.flow.measured, activity=self.flow._display_state(),
                              output=self.transcript.snapshot()[-2:],
                              completed=self.completed, height=self.live.console.height if self.live else 24,
                              stream=self.transcript)

    def step(self, label, result=None):
        if result is None:
            self.current, self.started = label, time.monotonic()
            self.flow.measured = None
        else:
            self.completed.append((label, result))

    def page(self, number, title, paragraphs, choices=(), *, install=False):
        """Review literal data with scrolling; no choice changes on resize."""
        if number < self.resume:
            return self.choices.get(number)
        self.visited = [page for page in self.visited if page < number] + [number]
        from prompt_toolkit.application import Application
        from prompt_toolkit.data_structures import Point
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import HSplit, Layout, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.layout.margins import ScrollbarMargin
        from prompt_toolkit.output.defaults import create_output
        from prompt_toolkit.styles import Style
        from prompt_toolkit.utils import get_cwidth

        selected = set(self.choices.get(number, {key for key, _, _, checked in choices if checked}))
        cursor = 0
        scroll = None
        cursor_rows = []
        def body():
            cursor_rows.clear()
            result = [('bold', title + '\n\n')]
            for paragraph in paragraphs:
                result.append(('', paragraph + '\n\n'))
            line = ''.join(text for _, text in result).count('\n')
            for index, (key, label, detail, _) in enumerate(choices):
                cursor_rows.append(line)
                mark = '[x]' if key in selected else '[ ]'
                result.append(('class:focus' if index == cursor else '', f'{mark} {label}\n'))
                result.append(('class:dim', f'    {detail}\n\n'))
                line += label.count('\n') + detail.count('\n') + 3
            return result

        control = FormattedTextControl(body, focusable=True,
            get_cursor_position=lambda: scroll or Point(0, cursor_rows[cursor] if cursor_rows else 0))

        def scroll_rows(delta):
            nonlocal cursor, scroll
            # Use rendered cell widths, including long wrapped path lines.
            # Moving only by choice or logical line can leave their middle
            # unreachable when one entry is taller than the whole viewport.
            width = max(1, app.output.get_size().columns - 1)
            positions = []
            for row, line in enumerate(''.join(text for _, text in body()).split('\n')):
                positions.append(Point(0, row))
                cells = 0
                for column, char in enumerate(line):
                    size = get_cwidth(char)
                    if cells + size > width:
                        # PTK measures text *before* the cursor. Put it inside
                        # the wrapped row so its first cell is not mistaken
                        # for the end of the preceding row.
                        positions.append(Point(column + 1, row))
                        cells = 0
                    cells += size
            current = scroll or Point(0, cursor_rows[cursor] if cursor_rows else 0)
            index = max(i for i, point in enumerate(positions) if (point.y, point.x) <= (current.y, current.x))
            next_index = min(max(0, index + delta), len(positions) - 1)
            if positions[next_index].y != current.y:
                same_line = [i for i, point in enumerate(positions) if point.y == current.y]
                edge = same_line[-1] if delta > 0 else same_line[0]
                if edge != index:
                    next_index = edge  # expose the wrapped tail before leaving its logical line
            scroll = positions[next_index]
            if choices:
                cursor = max((i for i, row in enumerate(cursor_rows) if row <= scroll.y), default=0)

        keys = KeyBindings()
        @keys.add('up')
        @keys.add('down')
        def move(event):
            nonlocal cursor, scroll
            delta = -1 if event.key_sequence[0].key == 'up' else 1
            if choices:
                cursor = min(max(0, cursor + delta), len(choices) - 1)
                scroll = None
            else:
                scroll_rows(delta)
        @keys.add(' ')
        def toggle(event):
            if choices:
                key = choices[cursor][0]
                selected.remove(key) if key in selected else selected.add(key)
        @keys.add('pagedown')
        @keys.add('pageup')
        def page_scroll(event):
            delta = -1 if event.key_sequence[0].key == 'pageup' else 1
            height = view.render_info.window_height if view.render_info else 8
            scroll_rows(delta * max(1, height - 1))
        @keys.add('enter')
        def accept(event):
            self.choices[number] = selected
            self.resume = number + 1
            event.app.exit(result=selected)
        @keys.add('escape')
        def back(event):
            self.choices[number] = selected
            self.resume = self.visited[-2] if len(self.visited) > 1 else 0
            event.app.exit(exception=InstallBack())
        @keys.add('c-c')
        def cancel(event):
            event.app.exit(exception=KeyboardInterrupt())
        hints = ['PgUp/PgDn Scroll', 'Enter Set up' if install else 'Enter Continue', 'Esc Back', 'Ctrl-C Cancel']
        if choices:
            hints[:0] = ['↑↓ Move', 'Space Select']
        from daecore.term.wizard import key_hints

        def footer():
            return key_hints(hints, max(1, app.output.get_size().columns - 1))

        view = Window(control, wrap_lines=True, right_margins=[ScrollbarMargin(display_arrows=True)])
        layout = HSplit([
            Window(FormattedTextControl('  Daecore  ·  Installation'), height=2, style='class:brand'),
            view,
            Window(FormattedTextControl(footer), wrap_lines=True, dont_extend_height=True, style='class:dim'),
        ])
        # Weight and dimming only, so the wizard follows the terminal's theme.
        styles = {'brand': 'bold', 'focus': 'bold', 'dim': 'dim'}
        app = Application(layout=Layout(layout, control), key_bindings=keys, full_screen=True,
                          style=Style.from_dict(styles if term.use_color(self.stream) else {}),
                          input=self.input, output=self.output or create_output(stdout=self.stream))
        if self.live is not None:
            self.live.stop()
        try:
            return app.run()
        finally:
            if self.live is not None:
                self.live.start()

    def system(self, acceleration, memory_notice, model_memory=None):
        from daecore.inference.system import system_details
        from daecore.paths import home

        if self.resume > 0:
            return
        rows = system_details(acceleration.hardware)
        if model_memory is not None and model_memory.low_now:
            rows = (*rows, 'Free memory is low for the model check: the models need about '
                    f'{term.format_bytes(model_memory.needed_bytes)} and '
                    f'{term.format_bytes(model_memory.free_bytes)} is free now. Close other programs, '
                    'or continue: setup waits for memory at the check.')
        self.page(0, 'Your system', [*rows,
            f'Execution profile: {acceleration.label or "Not selected"}\n{acceleration.selection_reason}',
            f'Local data: {home()}\nEnglish-focused retrieval.',
            memory_notice,
            'Installation applies to this user account. It does not add the current folder as a workspace.',
            'The runtime and models must pass verification before installation is complete.'])

    def hosts(self, signals):
        from daecore.setup.hosts import HOST_INTEGRATIONS

        selected = self.page(1, 'Connect your agents', [
            'Daecore works with any compatible MCP agent. These optional helpers prepare the connection and instructions.',
            'You can select an agent that was not detected. Its configuration is prepared; the agent itself is not installed.',
            'Other agents can connect using daecore setup --guide.'],
            [(host.key, host.title, signals[host.key].note, signals[host.key].detected) for host in HOST_INTEGRATIONS])
        return {key: key in selected for key in signals}

    def memory(self, sources):
        from daecore.memory.native_providers import provider_for_kind
        from daecore.setup.bootstrap.native_memory import source_groups

        groups = source_groups(sources)
        selected = self.page(2, 'Connect detected memory sources', [
            'Selected memory becomes available through Daecore to your connected agents. Original files stay in place.',
            'These sources are separate from agent connections. Existing consent stays in effect.'],
            [(group[0].consent_key, provider_for_kind(group[0].kind).display_name,
              '\n    '.join(f"{term.count(len(source.files), 'file')} · {source.path}" for source in group), True) for group in groups])
        return [source for group in groups if group[0].consent_key in selected for source in group]

    def approve(self, plan):
        from daecore.setup.bootstrap.planning import install_review
        from daecore.setup.hosts import HOST_INTEGRATIONS
        from daecore.setup.merge.types import MergeAction

        labels = {host.key: host.title for host in HOST_INTEGRATIONS}
        labels['shared'] = 'Setup guidance for any agent'
        actions = {MergeAction.CREATE: 'Create', MergeAction.MERGE_SECTION: 'Configure',
                   MergeAction.MERGE_KEYS: 'Configure', MergeAction.STALE_REFRESH: 'Update',
                   MergeAction.CUSTOMIZED: ('Replace unmarked content' if plan.options.refresh_templates
                                            else 'Keep unmarked content'), MergeAction.NOOP: 'Already current',
                   MergeAction.ORPHAN_FILE_NO_MARKER: 'Refuse: ownership is unproven',
                   MergeAction.AWAITS_HOST_FILE: 'Wait: the host has not created this file'}
        self.plan = plan
        details = ['Review the exact changes below. Enter starts installation; Esc returns to your selections.']
        details.append(f'Models: {plan.runtime_config.config.embedder_model}\nReranker: {plan.runtime_config.config.reranker_model}')
        details.append(f'Execution profile: {plan.accelerator.label or "Skipped"}\n{plan.accelerator.notice or ""}')
        if plan.setup is not None:
            details.extend(plan.setup.advisories)
            for host in plan.setup.host_plans:
                if host.enabled:
                    if host.planning_error:
                        details.append(f'{host.host}: {host.planning_error}')
                    rows = []
                    for item in host.items:
                        action = actions[item.merge_plan.action]
                        if item.retires is not None:
                            action = 'Remove owned file' if item.merge_plan.payload is None else 'Remove retired Daecore configuration'
                        rows.append(f'{action}: {item.target_path}')
                        if item.retires is not None:
                            rows.append(item.merge_plan.rationale)
                    details.append(labels.get(host.host, host.host) + '\n' + '\n'.join(rows))
            if plan.setup.relay.needs_write:
                details.append('Local MCP connection\nCreate or update: ' + str(plan.setup.relay.destination))
        details.append('Agent memory\n' + ('\n'.join(
            str(source.path) + ('' if source.readable else ' (unavailable; connection retained)')
            for source in plan.native_memory.selected) or 'No sources selected'))
        if plan.native_memory.error:
            details.append('Memory discovery unavailable: ' + plan.native_memory.error)
        if plan.refresh is not None:
            details.append('Existing workspace indexes\n' + plan.refresh.detail)
        if lines := install_review(plan):
            details.append('Document review\n' + '\n'.join(lines))
        if plan.fs.finding is not None:
            details.append('Filesystem acknowledgement\n' + str(plan.fs.finding))
        if plan.orphan_manifest is not None:
            details.append('Retained memories from an earlier installation will be preserved. '
                           'Recovery remains pending until the final live verification passes.')
        if plan.options.skip:
            details.append('Skipped: ' + ', '.join(sorted(plan.options.skip)) + '\nReadiness will be incomplete.')
        self.page(3, 'Review installation', details, install=True)
        return True, 0

    def failure_details(self):
        for line in self.transcript.snapshot():
            self.stream.write(line + '\n')


__all__ = ['InstallWizard', 'available']
