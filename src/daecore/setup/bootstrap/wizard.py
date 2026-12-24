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
from daecore.term.lifecycle import LifecycleFlow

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
        from daecore.setup.bootstrap.wizard_page import PageView
        from daecore.term.wizard import step_line

        view = PageView(title, content if isinstance(content, Page) else Page(paragraphs=tuple(content)), choices,
                        selected=self.choices.get(number), install=install, remeasure=remeasure)
        if self.live is not None:
            self.live.stop()
        try:
            view.run(lambda columns: step_line(STEPS, number, columns),
                     stream=self.stream, input=self.input, output=self.output)
            self.resume = number + 1
        except InstallBack:
            self.resume = self.visited[-2] if len(self.visited) > 1 else 0
            raise
        finally:
            self.choices[number] = view.selected
            if self.live is not None:
                self.live.start()
        return view.selected

    def system(self, acceleration, memory_notice, model_memory=None, remeasure=None):
        """The first page: what setup found on this device and how Daecore
        will run on it. ``remeasure`` reads the models' memory need again."""
        from daecore.inference.system import system_details
        from daecore.paths import home
        from daecore.setup.bootstrap.review import LANGUAGE

        if self.resume > 0:
            return
        facts = tuple((label, value, None) for label, _colon, value in
                      (row.partition(': ') for row in system_details(acceleration.hardware)))
        run = (('Search', acceleration.label or 'Not selected', acceleration.selection_reason or None),
               ('Folder', str(home()), None),
               (*LANGUAGE, None))

        def device(memory):
            return Page(lead='Setup applies to your user account and adds no workspace.',
                        sections=((None, facts), ('How Daecore will run', run)),
                        warning=_low_memory(memory), notes=(memory_notice,) if memory_notice else ())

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
        from daecore.setup.bootstrap.review import setup_review

        self.plan = plan
        review = setup_review(plan)
        self.page(3, 'Review', Page(lead='Nothing changes until you press enter.', sections=((None, review.summary),),
                                    paragraphs=review.attention, details=review.details), install=True)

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
