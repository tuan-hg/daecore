"""Agent-facing evidence and explain helpers for Daecore."""
from __future__ import annotations

from daecore.agentic.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    attach_evidence,
    content_hash,
    evidence_for_result,
    format_evidence_line,
)
from daecore.agentic.explain import explain_query
from daecore.agentic.rendering import render_explain_markdown

__all__ = [
    'EVIDENCE_SCHEMA_VERSION',
    'attach_evidence',
    'content_hash',
    'evidence_for_result',
    'explain_query',
    'format_evidence_line',
    'render_explain_markdown',
]
