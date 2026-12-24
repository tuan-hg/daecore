"""The status screen: every block in reading order."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli.commands.status.activity import agent_rows, render_tool_errors
from daecore.cli.commands.status.attention import (
    render_attention,
    render_closing,
    render_settings,
    render_work,
)
from daecore.cli.commands.status.details import render_details
from daecore.cli.commands.status.installation import render_installation
from daecore.cli.commands.status.inventory import render_memory, render_workspaces
from daecore.cli.commands.status.models import render_models
from daecore.cli.commands.status.resources import render_retained_note, resource_rows


def _render_background(snapshot, stream) -> None:
    """What last failed or is still pending outside any command."""
    from daecore.cli.source_output import render_watcher

    render_watcher(snapshot.live_updates, pending_unknown=False, stream=stream)
    failed = snapshot.background_tasks['failed_tasks']
    if failed:
        term.panel('Background tasks', [(name.replace('_', ' ').capitalize(), 'last run failed; automatic retry planned')
                                        for name in failed], stream=stream)


def _render_verbose(snapshot, dot, stream) -> None:
    from daecore.resources.artifacts import render_retained

    render_details(snapshot, dot, stream)
    render_retained(snapshot.resources.get('artifacts', {}), stream=stream)


def render_status(snapshot, *, verbose=False, stream=None):
    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    term.header('Daecore ' + (term.version(snapshot.version) if snapshot.version else 'status'),
                snapshot.daecore_home if verbose else None, stream=stream)
    render_installation(snapshot, dot, verbose=verbose, stream=stream)
    term.panel('Resources', resource_rows(snapshot, dot), stream=stream)
    if not verbose:
        render_retained_note(snapshot.resources.get('artifacts') or {}, stream)
    term.panel('Agents', agent_rows(snapshot, dot, verbose=verbose), stream=stream)
    render_tool_errors(snapshot.tool_usage, dot, verbose=verbose, stream=stream)
    if verbose and snapshot.models:
        render_models(snapshot, dot, stream)
    render_memory(snapshot, dot, verbose=verbose, stream=stream)
    render_workspaces(snapshot, dot, verbose=verbose, stream=stream)
    if verbose:
        _render_verbose(snapshot, dot, stream)
    if snapshot.runtime.rollback_error:
        # No command here: updating the version already installed does not touch the record.
        term.step('warn', 'Rollback evidence unavailable', stream=stream,
                  detail=f'{snapshot.runtime.rollback_error}; model cleanup paused until you install a newer version')
    render_work(snapshot, stream)
    render_settings(snapshot.settings, stream)
    _render_background(snapshot, stream)
    render_attention(snapshot, stream)
    render_closing(snapshot, dot, stream)
