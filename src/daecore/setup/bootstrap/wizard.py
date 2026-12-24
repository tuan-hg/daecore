"""Full-screen review and progress for the interactive installation path.

Only rendering runs on a refresh thread. Planning and application stay on the
calling thread, so Ctrl-C unwinds their existing ownership and recovery guards.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass

from daecore import term
from daecore.setup.bootstrap.transcript import Transcript, reported_problems
from daecore.setup.bootstrap.types import InstallBack
from daecore.setup.bootstrap.words import STEPS as STEP_WORDS
from daecore.setup.bootstrap.words import finished, planned_device, step_name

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


class InstallWizard:
    def __init__(self, *, stream=None, input=None, output=None):
        from daecore.term.wizard import StepRow

        self.stream = stream or sys.stdout
        self.input, self.output = input, output
        self.transcript = Transcript()
        self.flow = term.lifecycle('Daecore installation', stream=self.transcript)
        # The runtime that Setup switches to does part of the work in a process of its own.
        self.transcript.on_progress = self.flow.show_elsewhere
        self.live = None
        # The one screen that every page and the progress draw on, while it is open.
        self.screen = self.stream
        self.resume = 0
        self.choices = {}
        self.visited = []
        self.completed = []
        self.current = 'Checking this device'
        self.began = self.started = time.monotonic()
        self.row = StepRow(self.stream, since=self.began)
        self.result = None
        self.plan = None

    @contextmanager
    def display(self):
        from daecore.term.wizard import OwnScreen, progress_screen

        with OwnScreen(self.stream) as self.screen:
            self.live = progress_screen(self.screen, self._progress)
            try:
                with (self.transcript.process_output(), redirect_stdout(self.transcript),
                      redirect_stderr(self.transcript), self.flow, self.live):
                    yield self.flow
            finally:
                self.live, self.screen = None, self.stream
                self.row.rest()

    def _progress(self):
        from daecore.term.capabilities import term_width
        from daecore.term.formatting import fmt_clock
        from daecore.term.wizard import finished_steps, progress_frame

        if self.live is not None:
            self.live.console.width = max(1, term_width(self.stream) - 1)
        height = self.live.console.height if self.live else 24
        total = len(self.plan.shown_steps) if self.plan is not None else 0
        step = f'step {min(len(self.completed) + 1, total)} of {total}' if total else None
        rows = finished_steps(self.completed, limit=max(1, height - 10), stream=self.stream)
        return progress_frame([*rows, self.row.draw(self.current, self.flow.nested, began=self.started)],
                              place=' · '.join(filter(None, (step, fmt_clock(time.monotonic() - self.began)))))

    def step(self, name, result=None):
        """Show which step of the plan runs, or how one ended."""
        # A process that ended early cannot take its last row back.
        self.flow.show_elsewhere(None)
        self.started = time.monotonic()
        if result is None:
            self.current = STEP_WORDS[name].running
        else:
            self.completed.append((finished(name) if result.status == 'ok' else step_name(name), result, result.seconds))

    def page(self, number, title, content, choices=(), *, install=False, remeasure=None):
        """Show one page and return its selected choices. ``content`` is a
        :class:`Page`, or plain paragraphs. A choice is ``(key, label, note,
        checked)`` with optional extra lines shown beneath it. Every line
        stays reachable by scrolling, and no choice changes on resize."""
        if number < self.resume:
            return self.choices.get(number)
        self.visited = [page for page in self.visited if page < number] + [number]
        from daecore.setup.bootstrap.wizard_page import PageView
        from daecore.term.wizard import step_line

        view = PageView(title, content if isinstance(content, Page) else Page(paragraphs=tuple(content)), choices,
                        selected=self.choices.get(number), install=install, remeasure=remeasure)
        if self.live is not None:
            self.live.stop()
            self.row.rest()
        try:
            view.run(lambda columns: step_line(STEPS, number, columns),
                     stream=self.screen, input=self.input, output=self.output)
            self.resume = number + 1
        except InstallBack:
            self.resume = self.visited[-2] if len(self.visited) > 1 else 0
            raise
        finally:
            self.choices[number] = view.selected
            if self.live is not None:
                self.live.start()
        return view.selected

    def system(self, acceleration, memory_notice, model_memory=None, remeasure=None, downloads=None):
        """The first page: what setup found on this device and how Daecore
        will run on it. ``remeasure`` reads the models' memory need again."""
        from daecore.inference.system import system_details
        from daecore.paths import home
        from daecore.setup.bootstrap.review import LANGUAGE

        if self.resume > 0:
            return
        facts = tuple((label, value, None) for label, _colon, value in
                      (row.partition(': ') for row in system_details(acceleration.hardware)))
        size = downloads.row() if downloads is not None else None
        run = (('Search', *planned_device(acceleration)), ('Folder', str(home()), None),
               *((('Download', *size),) if size else ()), (*LANGUAGE, None))

        def device(memory):
            return Page(lead='Daecore will run here, for your user account only. You add your folders later.',
                        sections=((None, facts), ('How Daecore will run', run)),
                        warning=_low_memory(memory), notes=(memory_notice,) if memory_notice else ())

        watched = remeasure is not None and model_memory is not None and model_memory.low_now
        self.page(0, 'This device', device(model_memory),
                  remeasure=(lambda: device(remeasure())) if watched else None)

    def hosts(self, signals):
        from daecore.setup.hosts import HOST_INTEGRATIONS

        selected = self.page(1, 'Connect your agents', Page(
            lead='Daecore prepares the connection and instructions for each agent you select.',
            notes=('For an agent without settings, Daecore prepares them. It does not install the agent.',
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
            notes=('Only new sources are listed. Choices you made before stay the same.',)),
            [(group[0].consent_key, provider_for_kind(group[0].kind).display_name,
              f"{term.count(sum(len(source.files) for source in group), 'file')} · {term.count(len(group), 'folder')}",
              True, tuple(str(source.path) for source in group)) for group in groups])
        return [source for group in groups if group[0].consent_key in selected for source in group]

    def approve(self, plan):
        """The last page: a short summary, everything unusual in full, and
        every file one key away. Enter starts setup."""
        from daecore.setup.bootstrap.review import setup_review

        self.plan = plan
        review = setup_review(plan)
        self.page(3, 'Review', Page(lead='Nothing changes until you press enter.', sections=((None, review.summary),),
                                    paragraphs=review.attention, details=review.details), install=True)
        # The time a person spends reading is not the time that Setup takes.
        self.began = self.started = time.monotonic()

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
        shown = [lines for indent, lines in reported_problems(self.transcript.snapshot()) if verdict or indent]
        for lines in shown:
            self.stream.write('\n'.join(lines) + '\n')
        return bool(shown)


def _low_memory(memory) -> tuple | None:
    """The first page's warning when the models may not fit in memory now."""
    if memory is None or not memory.low_now:
        return None
    return ('Free memory is low for the model check',
            f'The models need about {term.format_bytes(memory.needed_bytes)}; '
            f'{term.format_bytes(memory.free_bytes)} is free now.',
            'Close other programs, then measure again. You can also continue:',
            'setup waits for memory at the check.')


__all__ = ['InstallWizard', 'available']
