"""What setup changes in agent apps, as its reviews and verdicts say it.

Full setup's review and a focused setup's review (``--host``, ``--refresh-templates``, ``--plan``) read this
owner for the agents part: which agents, how many files change, everything unusual in full, and every file.
Their verdicts and receipts take the next step for each agent from here too.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from daecore import term
from daecore.setup.hosts import HOST_INTEGRATIONS, host_sandboxes
from daecore.setup.merge.types import MergeAction

_TITLES = {host.key: host.title for host in HOST_INTEGRATIONS}
_ACTIONS = {MergeAction.CREATE: 'Create', MergeAction.MERGE_SECTION: 'Configure',
            MergeAction.MERGE_KEYS: 'Configure', MergeAction.STALE_REFRESH: 'Update',
            MergeAction.NOOP: 'Already current', MergeAction.ORPHAN_FILE_NO_MARKER: 'Refuse: ownership is unproven',
            MergeAction.AWAITS_HOST_FILE: 'Wait: the host has not created this file'}
# What a person would not expect from "connect my agents": these always show.
_UNUSUAL = {MergeAction.CUSTOMIZED, MergeAction.ORPHAN_FILE_NO_MARKER, MergeAction.AWAITS_HOST_FILE}
_GUIDANCE = 'Setup guidance for any agent'


@dataclass(frozen=True)
class ConnectionReview:
    """``agents`` are the titles of the agent apps a plan connects; ``guidance`` says whether it writes the
    setup guidance any agent can read; ``changes`` counts the files it writes; ``attention`` and ``details`` are
    paragraphs whose first line names what follows."""

    agents: tuple[str, ...]
    guidance: bool
    changes: int
    attention: tuple[str, ...]
    details: tuple[str, ...]

    @property
    def row(self) -> tuple[str, str, str | None]:
        """The review's ``Agents`` row: the agents, and how many files change."""
        return ('Agents', ', '.join(self.agents) or (_GUIDANCE if self.guidance else 'None selected'),
                term.count(self.changes, 'file') + ' to change' if self.changes else None)


def title(host: str) -> str:
    """An agent app's name as a person knows it."""
    return _GUIDANCE if host == 'shared' else _TITLES.get(host, host)


def joined(names) -> str:
    """Names as a sentence lists them: ``A``, ``A and B``, ``A, B and C``."""
    names = list(names)
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def action_words(item, *, refresh_templates: bool) -> str:
    """What setup does to one file, in the review's words."""
    if item.retires is not None:
        return 'Remove owned file' if item.merge_plan.payload is None else 'Remove retired Daecore configuration'
    if item.merge_plan.action is MergeAction.CUSTOMIZED:
        return 'Replace unmarked content' if refresh_templates else 'Keep unmarked content'
    return _ACTIONS[item.merge_plan.action]


def new_session(host: str) -> str:
    """What makes an agent app load changed configuration."""
    return f'start a new {title(host)} session'


def start_once(host: str) -> str:
    """What lets setup finish an agent app that has not created its own files yet."""
    return f'start {title(host)} once, then rerun `daecore setup --host {host}`'


def replace_edits(host: str) -> str:
    """What replaces content a person edited at Daecore's entry, which setup keeps unless asked."""
    return f'run `daecore setup --host {host} --refresh-templates`'


def _sandbox_notes(
    plans,
    *,
    platform: str = os.name,
) -> list[tuple[str, str]]:
    """One ``(label, note)`` per selected host whose sandbox this platform recognises.

    A host that runs commands under its own sandbox account reaches the
    daemon through the read access that account holds on the Daecore home.
    Health and Doctor report that access as the host's sandbox once the host
    is managed, so setup says so rather than leaving the operator to find
    access they never granted.
    """
    selected = [plan.host for plan in plans if plan.enabled]
    return [
        (
            sandbox.label,
            f'Commands run inside the {sandbox.label} use the local {sandbox.principal} group, which can read '
            f'the Daecore folder. Health and Doctor report that access as the {sandbox.label}, not as exposure.',
        )
        for sandbox in host_sandboxes(selected, platform=platform)
    ]


def connection_review(setup_plan, *, refresh_templates: bool) -> ConnectionReview:
    """The agents part of a setup review: everything unusual in full, and every file."""
    attention = [*setup_plan.advisories]
    attention.extend(f'{label}\n{note}' for label, note in _sandbox_notes(setup_plan.host_plans))
    details, agents, changes = [], [], 0
    for host in setup_plan.host_plans:
        if not host.enabled:
            continue
        name = title(host.host)
        if host.host in _TITLES:
            agents.append(name)
        if host.planning_error:
            attention.append(f'{name}: {host.planning_error}')
        rows, flagged = [], []
        for item in host.items:
            lines = [f'{action_words(item, refresh_templates=refresh_templates)}: {item.target_path}']
            if item.retires is not None:
                lines.append(item.merge_plan.rationale)
            rows.extend(lines)
            if item.retires is not None or item.merge_plan.action in _UNUSUAL:
                flagged.extend(lines)
            # A file edited by hand is kept unless the run replaces it.
            if item.merge_plan.is_writable or (refresh_templates and item.merge_plan.action is MergeAction.CUSTOMIZED):
                changes += 1
        details.append(name + '\n' + '\n'.join(rows))
        if flagged:
            attention.append(name + '\n' + '\n'.join(flagged))
    relay = setup_plan.relay
    if relay is not None and relay.needs_write:
        changes += 1
        details.append('Local MCP connection\nCreate or update: ' + str(relay.destination))
    guidance = any(host.enabled and host.host == 'shared' for host in setup_plan.host_plans)
    return ConnectionReview(tuple(agents), guidance, changes, tuple(attention), tuple(details))


def show_review(rows, attention, *, stream=None) -> None:
    """A review in plain output: rows of ``(label, value, extra)`` without a heading, then each paragraph that
    needs attention, set apart, and a blank line before the steps that follow. The wizard lists every file behind
    a key; plain output has no key, so it shows what the wizard shows before that key is pressed."""
    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    term.panel('', [(label, f'{value} {dot} {extra}' if extra else value) for label, value, extra in rows],
               stream=stream)
    for paragraph in attention:
        term.emit_line('', stream=stream)
        for line in paragraph.split('\n'):
            term.paragraph(line, indent=2, copy=True, stream=stream)
    term.emit_line('', stream=stream)


def print_connection_review(setup_plan) -> None:
    """A focused setup's review: the agents it connects and the files it changes, then everything unusual."""
    from daecore.paths import home

    review = connection_review(setup_plan, refresh_templates=setup_plan.options.refresh_templates)
    show_review((review.row, ('Folder', str(home()), None)), review.attention)


__all__ = ['ConnectionReview', 'action_words', 'connection_review', 'joined', 'new_session',
           'print_connection_review', 'replace_edits', 'show_review', 'start_once', 'title']
