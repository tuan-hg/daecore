"""Full-screen review and progress for the interactive installation path.

Only rendering runs on a refresh thread. Planning and application stay on the
calling thread, so Ctrl-C unwinds their existing ownership and recovery guards.
"""
from __future__ import annotations

import io
import os
import re
import sys
import textwrap
import threading
import time
from collections import deque
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass

from daecore import term
from daecore.setup.bootstrap.types import InstallBack
from daecore.term.lifecycle import LifecycleFlow
from daecore.term.wizard import literal_transcript_line

STEPS = ('Device', 'Agents', 'Memory', 'Review')


@dataclass(frozen=True)
class Page:
    """What a wizard page shows under its title. ``lead`` is the one sentence
    that guides the page. ``sections`` are aligned rows, each section a
    heading (or None) and its ``(label, value, aside)`` rows. ``paragraphs``
    are shown as written. ``warning`` is a title and its lines under a
    caution mark. ``notes`` follow the choices, dim. ``details`` stay hidden
    until the page's detail key is pressed."""

    lead: str | None = None
    sections: tuple = ()
    paragraphs: tuple = ()
    warning: tuple | None = None
    notes: tuple = ()
    details: tuple = ()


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
        self.current = 'Checking this device'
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
        now = time.monotonic()
        total = len(self.plan.nodes) if self.plan is not None and getattr(self.plan, 'nodes', None) else None
        return progress_frame(title=self.current, elapsed=now - self.started,
                              measured_work=self.flow.measured, activity=self.flow._display_state(),
                              completed=self.completed, height=self.live.console.height if self.live else 24,
                              stream=self.transcript, total_elapsed=now - self.began,
                              steps=(min(len(self.completed) + 1, total), total) if total else None)

    def step(self, label, result=None):
        if result is None:
            self.current, self.started = label, time.monotonic()
            self.flow.measured = None
        else:
            self.completed.append((label, result, time.monotonic() - self.started))
            self.started = time.monotonic()

    def page(self, number, title, content, choices=(), *, install=False, remeasure=None):
        """Show one page and return its selected choices. ``content`` is a
        :class:`Page`, or plain paragraphs. A choice is ``(key, label, note,
        checked)`` with optional extra lines shown beneath it. Every line
        stays reachable by scrolling, and no choice changes on resize."""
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

        from daecore.term.wizard import key_hints, step_line

        page = content if isinstance(content, Page) else Page(paragraphs=tuple(content))
        selected = set(self.choices.get(number, {choice[0] for choice in choices if choice[3]}))
        cursor = 0
        scroll = None
        expanded = False
        cursor_rows = []
        gutter = 2

        def body():
            cursor_rows.clear()
            result = []

            def put(style, text):
                result.append((style, text))

            def prose(text, indent=''):
                # Break sentences between words; a path or other long token
                # has no space to break at and is left to the window.
                room = max(20, columns() - gutter - 2 - len(indent))
                return '\n'.join(indent + row for part in text.split('\n') for row in (textwrap.wrap(
                    part, room, break_long_words=False, break_on_hyphens=False) or ['']))

            put('class:title', title + '\n')
            if page.lead:
                put('class:dim', prose(page.lead) + '\n')
            put('', '\n')
            width = max((len(label) for _heading, rows in page.sections for label, _value, _aside in rows),
                        default=0) + 3
            for heading, rows in page.sections:
                if heading:
                    put('class:title', heading + '\n\n')
                for label, value, aside in rows:
                    put('class:dim', '  ' + label.ljust(width))
                    put('', str(value))
                    if aside:
                        put('class:dim', f' · {aside}')
                    put('', '\n')
                put('', '\n')
            for paragraph in page.paragraphs:
                put('', paragraph + '\n\n')
            if page.warning:
                put('class:warn', '  ▲ ')
                put('class:title', page.warning[0] + '\n')
                for line in page.warning[1:]:
                    put('', prose(line, '    ') + '\n')
                put('', '\n')
            line = ''.join(text for _style, text in result).count('\n')
            label_width = max((len(choice[1]) for choice in choices), default=0) + 3
            for index, choice in enumerate(choices):
                key, label, note = choice[0], choice[1], choice[2]
                extra = tuple(choice[4]) if len(choice) > 4 else ()
                inline = note and '\n' not in note and len(note) <= 44
                if note and not inline:
                    extra = (*note.split('\n'), *extra)
                cursor_rows.append(line)
                focused = index == cursor
                put('class:focus', '› ' if focused else '  ')
                put('class:mark' if key in selected else 'class:dim', '● ' if key in selected else '○ ')
                put('class:focus' if focused else '', label.ljust(label_width) if inline else label)
                if inline:
                    put('class:dim', note)
                put('', '\n')
                for row in extra:
                    put('class:dim', '      ' + row + '\n')
                line += 1 + len(extra)
            if choices:
                put('', '\n')
            for note in page.notes:
                put('class:dim', prose(note) + '\n')
            if expanded:
                if page.notes:
                    put('', '\n')
                for block in page.details:
                    heading, _newline, rest = block.partition('\n')
                    put('class:title', heading + '\n')
                    put('', rest + '\n\n' if rest else '\n')
            return result

        # The cursor position only steers scrolling. The terminal's caret stays
        # hidden: the `›` mark and bold label are the one sign of focus, and a
        # caret would jump to the top whenever the page scrolls to reveal text.
        control = FormattedTextControl(body, focusable=True, show_cursor=False,
            get_cursor_position=lambda: scroll or Point(0, cursor_rows[cursor] if cursor_rows else 0))

        def screen_rows():
            """Where each row the window draws begins, wrapped rows included."""
            # Use rendered cell widths, including long wrapped path lines.
            # Moving only by choice or logical line can leave their middle
            # unreachable when one entry is taller than the whole viewport.
            width = max(1, app.output.get_size().columns - 1 - gutter)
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
            return positions

        def scroll_rows(delta):
            nonlocal cursor, scroll
            positions = screen_rows()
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
        @keys.add('d')
        def show_details(event):
            nonlocal expanded
            if page.details:
                expanded = not expanded
        @keys.add('r')
        def measure_again(event):
            nonlocal page
            if remeasure is not None:
                page = remeasure()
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

        def hints():
            shown = [('↑↓', 'move'), ('space', 'select')] if choices else []
            shown.append(('enter', 'set up' if install else 'continue'))
            if remeasure is not None:
                shown.append(('r', 'measure again'))
            if page.details:
                shown.append(('d', 'hide the files' if expanded else 'show every file'))
            if taller():
                shown.append(('pgup/pgdn', 'scroll'))
            return [*shown, ('esc', 'back'), ('ctrl-c', 'cancel')]

        def columns():
            return max(1, app.output.get_size().columns - 1)

        def taller():
            """Whether the page holds more rows than the window shows, so it scrolls."""
            info = view.render_info
            return info is not None and len(screen_rows()) > info.window_height

        def indent(_line, _wrap):
            return [('', ' ' * gutter)]

        class QuietScrollbar(ScrollbarMargin):
            """The scrollbar keeps its column and is drawn only when the page
            scrolls, so the text never moves when it appears."""

            def create_margin(self, window_render_info, width, height):
                return super().create_margin(window_render_info, width, height) if taller() else []

        view = Window(control, wrap_lines=True, get_line_prefix=indent,
                      right_margins=[QuietScrollbar(display_arrows=True)])
        layout = HSplit([
            Window(FormattedTextControl(lambda: step_line(STEPS, number, columns())), dont_extend_height=True),
            view,
            Window(FormattedTextControl(lambda: key_hints(hints(), columns() - gutter)),
                   wrap_lines=True, dont_extend_height=True, get_line_prefix=indent),
        ])
        # Weight and dimming only, so the wizard follows the terminal's theme;
        # colour stays on the caution mark.
        styles = {'brand': 'bold', 'title': 'bold', 'focus': 'bold', 'key': 'bold', 'step': 'bold',
                  'mark': 'bold', 'dim': 'dim', 'warn': 'ansiyellow'}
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

    def system(self, acceleration, memory_notice, model_memory=None, remeasure=None):
        """The first page: what setup found on this device and how Daecore
        will run on it. ``remeasure`` reads the models' memory need again."""
        from daecore.inference.system import system_details
        from daecore.paths import home

        if self.resume > 0:
            return
        facts = tuple((label, value, None) for label, _colon, value in
                      (row.partition(': ') for row in system_details(acceleration.hardware)))
        run = (('Search', acceleration.label or 'Not selected', acceleration.selection_reason or None),
               ('Folder', str(home()), None),
               ('Language', 'English-focused search', None))

        def device(memory):
            warning = None
            if memory is not None and memory.low_now:
                warning = ('Free memory is low for the model check',
                           f'The models need about {term.format_bytes(memory.needed_bytes)}; '
                           f'{term.format_bytes(memory.free_bytes)} is free now.',
                           'Close other programs, then measure again. You can also continue:',
                           'setup waits for memory at the check.')
            return Page(lead='Setup applies to your user account and adds no workspace.',
                        sections=((None, facts), ('How Daecore will run', run)),
                        warning=warning, notes=(memory_notice,) if memory_notice else ())

        watched = remeasure is not None and model_memory is not None and model_memory.low_now
        self.page(0, 'This device', device(model_memory),
                  remeasure=(lambda: device(remeasure())) if watched else None)

    def hosts(self, signals):
        from daecore.setup.hosts import HOST_INTEGRATIONS

        selected = self.page(1, 'Connect your agents', Page(
            lead='Daecore prepares the connection and instructions for each agent you select.',
            notes=('An agent with no settings found gets its configuration prepared; the agent itself is not installed.',
                   'Any other MCP agent can connect later: daecore setup --guide')),
            # Agents whose settings were found come first; the rest keep their order.
            [(host.key, host.title, signals[host.key].note, signals[host.key].detected)
             for host in sorted(HOST_INTEGRATIONS, key=lambda host: not signals[host.key].detected)])
        return {key: key in selected for key in signals}

    def memory(self, sources):
        from daecore.memory.native_providers import provider_for_kind
        from daecore.setup.bootstrap.native_memory import source_groups

        groups = source_groups(sources)
        selected = self.page(2, 'Share existing agent memory', Page(
            lead='Daecore copies the memory you select and keeps it in sync. Your files stay in place.',
            notes=('These sources are separate from agent connections. Existing consent stays in effect.',)),
            [(group[0].consent_key, provider_for_kind(group[0].kind).display_name,
              f"{term.count(sum(len(source.files) for source in group), 'file')} · {term.count(len(group), 'folder')}",
              True, tuple(str(source.path) for source in group)) for group in groups])
        return [source for group in groups if group[0].consent_key in selected for source in group]

    def approve(self, plan):
        """The last page: a short summary, everything unusual in full, and
        every file one key away. Enter starts setup."""
        from daecore.paths import home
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
        # What a person would not expect from "connect my agents": these always show.
        unusual = {MergeAction.CUSTOMIZED, MergeAction.ORPHAN_FILE_NO_MARKER, MergeAction.AWAITS_HOST_FILE}
        self.plan = plan
        attention, details, agents, changes = [], [], [], 0
        details.append(f'Models\n{plan.runtime_config.config.embedder_model}\n{plan.runtime_config.config.reranker_model}')
        if plan.accelerator.notice:
            details.append(f'Search: {plan.accelerator.label or "Skipped"}\n{plan.accelerator.notice}')
        if plan.setup is not None:
            attention.extend(plan.setup.advisories)
            for host in plan.setup.host_plans:
                if not host.enabled:
                    continue
                name = labels.get(host.host, host.host)
                if host.host in labels and host.host != 'shared':
                    agents.append(name)
                if host.planning_error:
                    attention.append(f'{name}: {host.planning_error}')
                rows, flagged = [], []
                for item in host.items:
                    action = actions[item.merge_plan.action]
                    if item.retires is not None:
                        action = 'Remove owned file' if item.merge_plan.payload is None else 'Remove retired Daecore configuration'
                    lines = [f'{action}: {item.target_path}']
                    if item.retires is not None:
                        lines.append(item.merge_plan.rationale)
                    rows.extend(lines)
                    if item.retires is not None or item.merge_plan.action in unusual:
                        flagged.extend(lines)
                    if item.merge_plan.action not in (MergeAction.NOOP, MergeAction.ORPHAN_FILE_NO_MARKER,
                                                      MergeAction.AWAITS_HOST_FILE):
                        changes += 1
                details.append(name + '\n' + '\n'.join(rows))
                if flagged:
                    attention.append(name + '\n' + '\n'.join(flagged))
            if plan.setup.relay.needs_write:
                changes += 1
                details.append('Local MCP connection\nCreate or update: ' + str(plan.setup.relay.destination))
        sources = plan.native_memory.selected
        if sources:
            details.append('Agent memory\n' + '\n'.join(str(source.path) for source in sources))
        unavailable = [str(source.path) for source in sources if not source.readable]
        if unavailable:
            attention.append('Agent memory that cannot be read now (its connection is kept)\n' + '\n'.join(unavailable))
        if plan.native_memory.error:
            attention.append('Memory discovery unavailable: ' + plan.native_memory.error)
        if plan.refresh is not None:
            details.append('Existing workspace indexes\n' + plan.refresh.detail)
        if lines := install_review(plan):
            attention.append('Document review\n' + '\n'.join(lines))
        if plan.fs.finding is not None:
            attention.append('Filesystem acknowledgement\n' + str(plan.fs.finding))
        if plan.orphan_manifest is not None:
            attention.append('Retained memories from an earlier installation will be preserved. '
                             'Recovery remains pending until the final live verification passes.')
        if plan.options.skip:
            attention.append('Skipped: ' + ', '.join(sorted(plan.options.skip)) + '\nReadiness will be incomplete.')
        summary = (
            ('Search', plan.accelerator.label or 'Skipped', None),
            ('Models', 'Embedding model and reranker', None),
            ('Agents', ', '.join(agents) or 'None selected',
             term.count(changes, 'file') + ' to change' if changes else None),
            ('Agent memory', term.count(len(sources), 'folder') if sources else 'None selected',
             term.count(sum(len(getattr(source, 'files', ())) for source in sources), 'file') if sources else None),
            ('Folder', str(home()), None),
        )
        self.page(3, 'Review', Page(lead='Nothing changes until you press enter.', sections=((None, summary),),
                                    paragraphs=tuple(attention), details=tuple(details)), install=True)
        return True, 0

    def failure_details(self):
        """Everything setup captured, for a crash: nothing else explains one."""
        for line in self.transcript.snapshot():
            self.stream.write(line + '\n')

    def failure_problems(self, *, verdict: bool = True):
        """The problems setup reported, without the rest of its captured
        output: each failed row with the lines beneath it, once. A refusal
        before the plan has no receipt, so these rows, with the flow's own
        flush-left verdict, are its only account. ``verdict=False`` leaves
        that verdict out, for a run whose receipt closes with it."""
        blocks, block = [], None
        for line in self.transcript.snapshot():
            text = line.lstrip()
            indent = len(line) - len(text)
            if text.startswith(('✗ ', 'x ')):
                block = [indent, [line]]
                blocks.append(block)
            elif block is not None and text and indent > block[0]:
                block[1].append(line)
            else:
                block = None
        shown = []
        for indent, lines in blocks:
            if (verdict or indent) and lines not in shown:
                shown.append(lines)
                self.stream.write('\n'.join(lines) + '\n')
        return bool(shown)


__all__ = ['InstallWizard', 'available']
