"""Scalar identities, event vocabulary, and limits for durable memory records."""
from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING

from daecore.evidence_identity import EvidenceKind, derive, mint, require_canonical_kind

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent

# An annotation is one additive note about an otherwise coherent memory. The
# note is denormalized onto the record for O(1) recall rendering and linked to
# its authoritative event by id. There is deliberately no class/kind field:
# callers explain the qualification in ``content`` and nothing in the product
# branches on a caller-supplied interpretation.
ANNOTATIONS_KEY = 'annotations'
ANNOTATIONS_STALE_KEY = 'annotations_stale'
ANNOTATIONS_ACTIVE_CAP = 4
# Existing records and transfers may retain notes written under the former
# 16-note ceiling. Keep them readable/editable and preserve the archived
# summary; admission alone limits new notes until the active count is below 4.
ANNOTATIONS_STORED_CAP = 16
# Exact secondary wording retained by history and when continuity transfer
# combines bodies differing only in line endings or a leading BOM.
# These are memory BODIES, not structural references: like
# ``content`` they are exempt from reference collection and rewriting, and the
# cap is FIFO so a hot record cannot bloat.
ALTERNATE_PHRASINGS_KEY = 'alternate_phrasings'
ALTERNATE_PHRASINGS_CAP = 32
ANNOTATION_CONTENT_MAX = 512
ANNOTATION_CITATIONS_MAX = 32
# A note is identified by its creation event and versioned by an opaque
# revision derived from its latest version event. ``client`` is the MCP
# client the host declared and ``model`` the authoring model the caller
# declared for that latest version; either is null when unknown, never a
# placeholder. The original creator lives on the creation event.
ANNOTATION_ENTRY_FIELDS = frozenset({
    'event_id', 'revision', 'content', 'citations', 'client', 'model', 'at',
})
ANNOTATION_EVENT_FIELDS = frozenset({
    'content', 'citations', 'revision', 'client', 'model', 'session',
})
ANNOTATION_EDIT_EVENT_FIELDS = frozenset({
    'annotation_event_id', 'revision', 'previous_revision', 'content', 'citations',
    'client', 'model', 'session',
})
ANNOTATION_WITHDRAW_EVENT_FIELDS = frozenset({
    'annotation_event_id', 'revision', 'previous_revision', 'client', 'model', 'session',
})
REVISION_TOKEN_WIDTH = 32

# Correction provenance denormalized onto the winner of a supersede or merge:
# the corrected ``target_id`` (a merge's ``target_ids``), the ``reason``, the
# ``correction_id`` and ``at``, so recall reads why a memory replaced another
# without scanning the event log. Forgetting a corrected memory erases its
# correction history with it; erasure then drops its id here and counts it under
# CORRECTION_FORGOTTEN_KEY, so the winner still says why it replaced a memory
# and that the memory was forgotten.
SAC_CORRECTION_PROVENANCE_KEY = '_sac_correction'
CORRECTION_FORGOTTEN_KEY = 'forgotten_targets'


def forgotten_count(provenance: object) -> int:
    """How many corrected memories erasure counted as forgotten.

    Only a positive integer is a count; anything else, including a bool, is 0
    so a damaged value never explains a missing correction or reaches a reader.
    """
    value = provenance.get(CORRECTION_FORGOTTEN_KEY) if isinstance(provenance, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

# Canonical generated-memory bodies are exact once accepted. This is a hard
# safety ceiling, not a tier-dependent truncation budget. A native-memory file
# may be larger: it is mirrored as passages, and a passage above this ceiling is
# refused on its own while the rest of the file imports.
MAX_MEMORY_CONTENT_BYTES = 200 * 1024


class MemoryEventType(str, Enum):
    """Current lifecycle and audit events for one memory revision."""

    CREATED = 'created'
    # Completed response write of this exact revision at its final
    # visible rank; the sole automatic lifecycle-credit producer. Metadata
    # carries rank, response_id, occurrence_id, and score identity. Written
    # only after transport success, never at composition.
    RETURNED = 'returned'
    # Exact-duplicate reaffirmation through `remember` — the same content-
    # addressed insight was written again, which resets the dormancy timer.
    REAFFIRMED = 'reaffirmed'
    # Nonqualifying attribution: a pending correction retry or absorption of
    # an identical native body during transfer. Retained reinforcement history
    # carries no lifecycle credit either.
    REINFORCED = 'reinforced'
    # Store format 16 still names this type, so its events table accepts it.
    # Nothing writes it since manual tier pins were removed (2026-10-13), and
    # lifecycle derivation ignores it; the next store format drops it.
    TIER_MODE_CHANGED = 'tier_mode_changed'
    # Emitted by the content migration when an original record is replaced
    # by its rewritten successor(s) — the original survives with
    # a closed validity interval and a parent link; never deleted.
    SUPERSEDED = 'superseded'
    # Emitted when a record's routing facets are re-derived from its
    # existing content (classifier re-stamp); declared types are preserved
    # as provenance so the rewrite of routing authority is audited.
    RESTAMPED = 'restamped'
    # Emitted when a free-form owned write receives its first classifier
    # stamp after the canonical commit. Classifier-owned fields only; the
    # body's updated time, authorship, citations, and lifecycle are untouched.
    CLASSIFIED = 'classified'
    # Emitted by the SAC revert primitive when a supersession is undone — the
    # target is restored from its pre-supersession
    # snapshot and any authored replacement is cycled back. Carries the
    # `correction_id` so a revert is matched to exactly one prior SUPERSEDED
    # event and is idempotent (a second revert is refused).
    CORRECTION_REVERTED = 'correction_reverted'
    # Emitted by the annotate verb — one additive note about an otherwise
    # coherent memory. The note is denormalised onto the record's metadata for
    # O(1) recall surfacing and audited here. It never changes lifecycle state.
    ANNOTATED = 'annotated'
    # One later version of a note, chained to the version it replaces by
    # revision; the note keeps its creation event as its pointer.
    ANNOTATION_EDITED = 'annotation_edited'
    # The note leaves the active set; its versions stay retained history.
    ANNOTATION_WITHDRAWN = 'annotation_withdrawn'
    SOURCE_WITHDRAWN = 'source_withdrawn'
    HOLD_CREATED = 'hold_created'
    HOLD_RELEASED = 'hold_released'
    HOLD_REVALIDATION_FAILED = 'hold_revalidation_failed'
    # One replayable change to an owned record's citation set: added and
    # removed entries, reasserted edges, the revision chain, and who asked.
    # The materialized set on the record is a projection of these events.
    CITATIONS_CHANGED = 'citations_changed'
    # Minted by the receiver when a continuity transfer publishes this
    # revision here. Creation belongs to the machine that wrote the
    # memory; arrival belongs to this one, and it is the anchor a
    # migrated revision's dormancy runs from — otherwise memory moved
    # today would land dormant on a date it never spent here.
    ARRIVED = 'arrived'


ACTIVITY_EVENT_TYPES = (
    MemoryEventType.CREATED, MemoryEventType.ANNOTATED,
    MemoryEventType.ANNOTATION_EDITED, MemoryEventType.ANNOTATION_WITHDRAWN,
    MemoryEventType.CORRECTION_REVERTED, MemoryEventType.SUPERSEDED,
    MemoryEventType.ARRIVED,
)


def is_revision_token(raw: object) -> bool:
    """Whether ``raw`` is an opaque revision token: 32 lowercase hex characters.

    A note version and a citation set both carry a revision minted by
    truncating a sha256 digest, so one rule decides whether a stored or
    supplied token is usable at all.
    """
    return (
        type(raw) is str
        and len(raw) == REVISION_TOKEN_WIDTH
        and all(char in '0123456789abcdef' for char in raw)
    )


def annotation_revision(version_event_id: str) -> str:
    """The opaque revision one note version carries: derived from its event."""
    return hashlib.sha256(f'annotation.v1\n{version_event_id}'.encode()).hexdigest()[:REVISION_TOKEN_WIDTH]


def normalize_content(content: str) -> str:
    """Ignore newline encoding and a leading BOM, preserving all other text.

    Case, indentation and spacing can change meaning. This normalization
    belongs to persisted memory identity; changing it requires a format cut.
    """
    return content.replace('\r\n', '\n').replace('\r', '\n').removeprefix('\ufeff')


def memory_id(content: str) -> str:
    """Content-addressed identity that preserves case and whitespace.

    Deliberately tier-FREE and workspace-FREE: the same insight written
    across workspaces is ONE memory that reinforces, not N fragments.
    Workspace attribution lives on `MemoryRecord.workspace_id` as provenance
    only, never narrowing identity or ranking. Tier is likewise per-revision
    lifecycle metadata and an id encoding it would orphan the record on any
    tier change.
    """
    key = 'owned-content.v2\n' + normalize_content(content)
    return derive(EvidenceKind.MEMORY, key)


def memory_event_id() -> str:
    """Mint one typed lifecycle-event identity."""
    return mint(EvidenceKind.EVENT)


def correction_revision_identity(record_id: str, content: str) -> str:
    """Stable identity for one logical memory body's correction revision."""

    require_canonical_kind(
        record_id,
        (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
        operation='correction revision identity',
    )
    payload = (
        'correction_revision.v2\n'
        + str(record_id)
        + '\n'
        + normalize_content(content)
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def latest_arrival_index(events: list[MemoryEvent], *, at: datetime | None = None) -> int | None:
    """Last received snapshot in durable append order, optionally known by ``at``.

    Transfer and reference scrubs preserve this order; amendments retain the
    event's rowid. Source timestamps can be ahead of receipt,
    so choosing the maximum timestamp would select the wrong installation.
    """
    return next((index for index in range(len(events) - 1, -1, -1)
                 if events[index].event_type is MemoryEventType.ARRIVED
                 and (at is None or events[index].created_at <= at)), None)
