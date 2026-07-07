"""Situation capture — stage 1 of the Salience firing pipeline (Observe).

Builds a SituationVector from a host event payload: the active zone (derived
from the current file when not supplied), the editing tool, the prompt, recent
recalls/edits, and the session's context-window accounting. Pure — no I/O, no
store access.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SituationVector:
    """The situation a Salience inference runs against (stage-1 output).

    ``session_id`` keys the engine's in-memory per-session firing state (the
    daemon is a singleton serving concurrent sessions, so per-session counters
    are not persisted). The context-window fields drive the attention gate's
    context-pressure skip and token budget.
    """
    zone: str = 'unanchored'
    file_path: str | None = None
    code_anchors: tuple[dict[str, Any], ...] = ()
    tool: str | None = None
    prompt: str = ''
    recent_recall_ids: tuple[str, ...] = ()
    recent_edit_paths: tuple[str, ...] = ()
    session_id: str | None = None
    context_window_tokens: int = 0
    estimated_used_tokens: int = 0
    # The per-request launch directory the native-free relay stamps onto the
    # request (``params._meta.cwd``) — the workspace the MCP host spawned the
    # relay in. Captured for salience cwd-scoping; the firing-path retrieval
    # currently still resolves the active workspace from the shared pointer (the
    # cwd=None contract holds), so this is the wired data half awaiting a
    # firing-path consumer. None when no cwd was stamped.
    cwd: str | None = None


def _derive_zone(file_path: str | None) -> str:
    """Coarse v1 zone token: the leading path segment of the active file.

    Zones are a best-effort spatial coordinate; an imperfect match simply
    contributes no spatial bias (the OCI null-axis rule), so a coarse
    derivation is safe. Returns 'unanchored' when there is no file.
    """
    if not file_path:
        return 'unanchored'
    normalized = file_path.replace('\\', '/').strip('/')
    if not normalized:
        return 'unanchored'
    return normalized.split('/', 1)[0]


def build_situation(payload: dict[str, Any]) -> SituationVector:
    """Build a SituationVector from a ``/salience/evaluate`` request payload.

    Missing fields fall back to safe empties. An explicit ``zone`` in the
    payload wins; otherwise the zone is derived from ``file`` / ``file_path``.
    """
    file_path = payload.get('file') or payload.get('file_path')
    zone = payload.get('zone') or _derive_zone(file_path)
    return SituationVector(
        zone=zone or 'unanchored',
        file_path=file_path,
        code_anchors=tuple(payload.get('code_anchors') or ()),
        tool=payload.get('tool'),
        prompt=str(payload.get('prompt') or ''),
        recent_recall_ids=tuple(payload.get('recent_recall_ids') or ()),
        recent_edit_paths=tuple(payload.get('recent_edit_paths') or ()),
        session_id=payload.get('session_id'),
        context_window_tokens=int(payload.get('context_window_tokens') or 0),
        estimated_used_tokens=int(payload.get('estimated_used_tokens') or 0),
        cwd=payload.get('cwd') or None,
    )


def channel_of(situation: SituationVector) -> str:
    """The firing lane an evaluation belongs to — the key for per-channel budget
    telemetry (and, later, per-channel caps). Derived from the EVENT shape, not
    the outcome, so it also tags skips:

      - ``prompt`` — a user-prompt turn (no tool).
      - ``code``   — a file-anchored tool turn (Edit/Write/MultiEdit); the lane
                     the Memory Anchor code intake routes through.
      - ``tool``   — an NL-anchored tool turn (Bash / PowerShell / TodoWrite: a
                     command or plan digest, no file anchor).

    One function, one taxonomy: when Memory Anchors splits the code lane further,
    extend HERE — the budget/telemetry machinery never changes.
    """
    if not situation.tool:
        return 'prompt'
    if situation.file_path:
        return 'code'
    return 'tool'


__all__ = ['SituationVector', 'build_situation', 'channel_of']
