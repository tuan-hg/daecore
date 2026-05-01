"""Agent-facing maintenance and evidence helpers for Daecore.

This package is intentionally side-effect-light. Default operations return
structured reports; only ``write_safe_artifacts`` writes files, and those files
are generated artifacts rather than canonical source-memory docs.
"""
from __future__ import annotations

from daecore.agentic.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    attach_evidence,
    content_hash,
    evidence_for_result,
    format_evidence_line,
)
from daecore.agentic.explain import explain_query
from daecore.agentic.maintenance import (
    MAINTENANCE_SCHEMA_VERSION,
    maintenance_report,
    write_safe_artifacts,
)
from daecore.agentic.rendering import render_explain_markdown, render_maintenance_markdown

__all__ = [
    'EVIDENCE_SCHEMA_VERSION',
    'MAINTENANCE_SCHEMA_VERSION',
    'attach_evidence',
    'content_hash',
    'evidence_for_result',
    'explain_query',
    'format_evidence_line',
    'maintenance_report',
    'render_explain_markdown',
    'render_maintenance_markdown',
    'write_safe_artifacts',
]
