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
    "in `workspace`), `all`, or a list of exact workspace names. Broaden only for a reason in the task; an "
    "empty result alone is not one. Saved and imported memory are installation-global whatever this says."
))]

Model = Annotated[str | None, Field(description=(
    'Required: the exact ID of the model making this change. Check current-request or session model '
    'metadata first; pass null only when that evidence is missing or ambiguous, never a guess from the '
    'host name, a default setting or another agent. A supported host may attach call-bound model '
    'evidence; both are kept as provenance, never treated as verified identity.'
))]

Citations = Annotated[list[dict] | None, Field(description=(
    'Evidence this text rests on, up to 32 objects: `target_id` (a `mem_`, `imp_`, `corp_` or `doc_` id a '
    'read tool returned), optional `source_quote` (words occurring exactly once in this text) and optional '
    '`target_quote` (unambiguous source words, without added display titles). Without a target quote, `mem_` '
    'cites its body, `corp_` or `imp_` its containing section, and `doc_` a heading subtree or whole file. A '
    'records file (CSV, JSON, JSONL, NDJSON or log) is cited whole and takes no target quote. A citation is a '
    'link, never proof.'
))]

__all__ = ['Citations', 'Model', 'Workspaces']
