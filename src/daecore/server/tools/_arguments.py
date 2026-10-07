"""Argument descriptions that several tools publish in their input schemas.

A tool's description says what it is for and what it returns; its schema says
what each argument means and which values it takes. Hosts cut long tool
descriptions (Claude Code at 2,048 characters by default), so argument detail
lives beside the argument instead of competing for that space.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

Workspaces = Annotated[str | list[str], Field(description=(
    "Whose source documents count: `current` (default: the request's own workspace, which the reply names "
    "in `workspace`), `all`, or a list of "
    "exact workspace names. Broaden only for a reason in the task. Saved and imported memory are "
    "installation-global whatever this says."
))]

Model = Annotated[str | None, Field(description=(
    'The exact model ID making this change. Check available current-request or active-session model '
    'metadata before using null; use null only when that evidence is unavailable or ambiguous. '
    'Do not infer it from the host name, a default setting, or another agent. '
    'Required. A supported host may attach call-bound model evidence; both it and your declaration '
    'are retained as provenance, never treated as verified identity.'
))]

Citations = Annotated[list[dict] | None, Field(description=(
    'Evidence this text rests on: objects with `target_id` (a `mem_`, `imp_`, `corp_` or `doc_` id a read '
    'tool returned) and optional `source_quote` (words occurring exactly once in this text) and '
    "`target_quote` (unambiguous source words, without added display titles). Without a target quote, "
    '`mem_` cites its body, `corp_` or `imp_` its containing section, and `doc_` a heading subtree or whole file. '
    'A citation is a link, '
    'never proof; up to 32.'
))]

__all__ = ['Citations', 'Model', 'Workspaces']
