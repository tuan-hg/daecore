"""What one setup will do, as its review shows it before approval.

The wizard's Review page and the text path's review read the same owner: a short summary, everything a
person would not expect in full, and every file the setup changes.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from daecore import term

# How Daecore searches, named where setup says how it will run: the wizard's Device page and the text path's
# review.
LANGUAGE = ('Language', 'English-focused search')


@dataclass(frozen=True)
class SetupReview:
    """``summary`` rows are ``(label, value, extra)``; ``attention`` and ``details`` are paragraphs whose first
    line names what follows."""

    summary: tuple[tuple[str, str, str | None], ...]
    attention: tuple[str, ...]
    details: tuple[str, ...]


def setup_review(plan) -> SetupReview:
    """The review of ``plan``: a short summary, everything unusual in full, and every file."""
    from daecore.paths import home
    from daecore.setup._planning import host_sandbox_notes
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
    attention, details, agents, changes = [], [], [], 0
    details.append(f'Models\n{plan.runtime_config.config.embedder_model}\n{plan.runtime_config.config.reranker_model}')
    if plan.accelerator.notice:
        details.append(f'Search: {plan.accelerator.label or "Skipped"}\n{plan.accelerator.notice}')
    if plan.setup is not None:
        attention.extend(plan.setup.advisories)
        attention.extend(f'{label}\n{note}' for label, note in host_sandbox_notes(plan.setup.host_plans))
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
    return SetupReview(summary, tuple(attention), tuple(details))


def print_review(plan) -> None:
    """The text path's review: the wizard's summary, with the language its Device page names, then each unusual
    item in full. The wizard lists every file behind a key; this path has no key, so it shows what the wizard
    shows before that key is pressed."""
    review = setup_review(plan)
    dot = term.glyph('·', sys.stdout)
    rows = [(label, f'{value} {dot} {aside}' if aside else value) for label, value, aside in review.summary]
    term.panel('', [*rows, LANGUAGE], stream=sys.stdout)
    for paragraph in review.attention:
        term.emit_line('', stream=sys.stdout)
        for line in paragraph.split('\n'):
            term.paragraph(line, indent=2, copy=True, stream=sys.stdout)


__all__ = ['LANGUAGE', 'SetupReview', 'print_review', 'setup_review']
