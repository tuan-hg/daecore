"""What one setup will do, as its review shows it before approval.

The wizard's Review page and the text path's review read the same owner: a short summary, everything a
person would not expect in full, and every file the setup changes. The agents part comes from
:mod:`daecore.setup.review`, which a focused setup's review reads too.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore import term
from daecore.setup.bootstrap.words import planned_device, step_name

AGENT_MEMORY = 'Agent memory'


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
    from daecore.setup.bootstrap._index_plan import index_review
    from daecore.setup.review import connection_review

    attention, details = [], []
    details.append(f'Models\n{plan.runtime_config.config.embedder_model}\n{plan.runtime_config.config.reranker_model}')
    if plan.accelerator.notice:
        details.append(f'Search: {plan.accelerator.label or "Skipped"}\n{plan.accelerator.notice}')
    agents = ('Agents', 'None selected', None)
    if plan.setup is not None:
        connections = connection_review(plan.setup, refresh_templates=plan.options.refresh_templates)
        agents = connections.row
        attention.extend(connections.attention)
        details.extend(connections.details)
    sources = plan.native_memory.selected
    if sources:
        details.append('Agent memory\n' + '\n'.join(str(source.path) for source in sources))
    unavailable = [str(source.path) for source in sources if not source.readable]
    if unavailable:
        attention.append('Agent memory that cannot be read now (its connection is kept)\n' + '\n'.join(unavailable))
    if undecided := plan.native_memory.undecided:
        attention.append(_undecided(undecided, unattended_by_yes=plan.options.yes))
    if plan.native_memory.damage is not None:
        attention.append('Agent memory connections\n' + _damaged_connections(plan.native_memory))
    if plan.native_memory.error:
        attention.append('Memory discovery unavailable: ' + plan.native_memory.error)
    if plan.refresh is not None:
        details.append('Existing workspace indexes\n' + plan.refresh.detail)
    if lines := index_review(plan):
        attention.append('Document review\n' + '\n'.join(lines))
    if plan.fs.finding is not None:
        attention.append('Filesystem acknowledgement\n' + str(plan.fs.finding))
    if plan.orphan_manifest is not None:
        attention.append('Retained memories from an earlier installation will be preserved. '
                         'Recovery remains pending until the final live verification passes.')
    if plan.options.skip:
        from daecore.setup import STEP_NAMES
        from daecore.setup.review import joined

        skipped = joined(step_name(name) for name in STEP_NAMES if name in plan.options.skip)
        attention.append(f'Skipped\n{skipped}. Setup finishes in part: it does not start Daecore.')
    device, why = planned_device(plan.accelerator)
    size = plan.downloads
    summary = (
        ('Search', device, f'{term.format_bytes(size.gpu)} to download' if size.gpu else why),
        ('Models', 'Embedding model and reranker', f'{term.format_bytes(size.models)} to download' if size.models else None),
        agents,
        (AGENT_MEMORY, term.count(len(sources), 'folder') if sources else 'None selected',
         term.count(sum(len(getattr(source, 'files', ())) for source in sources), 'file') if sources else None),
        ('Folder', str(home()), None),
    )
    return SetupReview(summary, tuple(attention), tuple(details))


def _damaged_connections(memory) -> str:
    """What Setup does about the damaged file that records which memory folders were connected."""
    what = memory.damage[0].upper() + memory.damage[1:]
    if memory.replaces_damaged:
        return f'{what}. Setup saves your new choices and keeps a copy of the damaged file beside them.'
    return f'{what}. Run `daecore setup` in a terminal to choose them again.'


def _undecided(sources, *, unattended_by_yes: bool) -> str:
    """The agent memory an unattended run found and left alone, and how to connect it."""
    from collections import Counter

    from daecore.memory.native_providers import provider_for_kind
    from daecore.setup.review import joined

    apps = Counter(provider_for_kind(source.kind).display_name for source in sources)
    found = joined(term.count(count, f'{app} folder') for app, count in apps.items())
    why = '--yes connects only agent memory chosen before' if unattended_by_yes else 'Setup asks only in a terminal'
    return f'Agent memory not connected\nFound {found}. {why}; add --confirm-detected to connect them.'


def print_review(plan) -> None:
    """The text path's review: the wizard's summary, then each unusual item in full."""
    from daecore.setup.review import show_review

    review = setup_review(plan)
    # The wizard lists the agent memory folders behind a key; plain output names each one under its row.
    folders = tuple(str(source.path) for source in plan.native_memory.selected)
    rows = [(label, (value, *folders) if label == AGENT_MEMORY and folders else value, extra)
            for label, value, extra in review.summary]
    show_review(rows, review.attention)


__all__ = ['SetupReview', 'print_review', 'setup_review']
