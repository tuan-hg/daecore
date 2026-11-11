"""Scalar identities, event vocabulary, and limits for durable memory records."""
from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING

from daecore.evidence_identity import EvidenceKind, derive, mint, require_canonical_kind

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryEvent

# A note is one additive remark about an otherwise coherent memory, kept on
# the record as current state: an edit overwrites it and a withdrawal deletes
# it, so no version is retained. There is deliberately no class/kind field:
# callers explain the qualification in ``content`` and nothing in the product
# branches on a caller-supplied interpretation.
ANNOTATIONS_KEY = 'annotations'
# A memory holds at most four notes.
ANNOTATIONS_CAP = 4
# Exact secondary wording retained by history and when continuity transfer
# combines bodies differing only in line endings or a leading BOM.
# These are memory BODIES, not structural references: like
# ``content`` they are exempt from reference collection and rewriting, and the
# cap is FIFO so a hot record cannot bloat.
ALTERNATE_PHRASINGS_KEY = 'alternate_phrasings'
ALTERNATE_PHRASINGS_CAP = 32
ANNOTATION_CONTENT_MAX = 512
CORRECTION_REASON_MAX = 256
READOPTION_MAX_HOPS = 256
# A note is named by its own id and versioned by a revision derived from its
# current state. ``client`` is the MCP client the host declared and ``model``
# the authoring model the caller declared for its latest write; either is null
# when unknown, never a placeholder. ``at`` is when it was last written.
ANNOTATION_ENTRY_FIELDS = frozenset({'note_id', 'revision', 'content', 'client', 'model', 'at'})
NOTE_ID_PREFIX = 'note_'
NOTE_ID_HEX = 16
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
SAC_FIRST_RECORDED_KEY = '_sac_first_recorded'


def forgotten_count(provenance: object) -> int:
    """How many corrected memories erasure counted as forgotten.

    Only a positive integer is a count; anything else, including a bool, is 0
    so a damaged value never explains a missing correction or reaches a reader.
    """
    value = provenance.get(CORRECTION_FORGOTTEN_KEY) if isinstance(provenance, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def normalize_correction_reason(value: object) -> str:
    """Trim a required explanation without silently losing any of its text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError('correction_reason must be a non-empty string.')
    normalized = value.strip()
    if len(normalized) > CORRECTION_REASON_MAX:
        raise ValueError(f'correction_reason exceeds {CORRECTION_REASON_MAX} characters.')
    return normalized


# Canonical generated-memory bodies are exact once accepted. This is a hard
# safety ceiling, not a tier-dependent truncation budget. A native-memory file
# may be larger: it is mirrored as passages, and a passage above this ceiling is
# refused on its own while the rest of the file imports.
MAX_MEMORY_CONTENT_BYTES = 200 * 1024

# Event-level instants share one presentation contract. Citation and snapshot
# times remain owned by those nested values; canonical serialization stays UTC.
EVENT_HEADER_TIME_PATHS = (('created_at',), ('metadata', 'canceled_at'))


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
    # A deliberate new adoption after the entire replacement path retired.
    # It preserves the period with no current record; this is not accident undo.
    READOPTED = 'readopted'
    # Nonqualifying attribution: a pending correction retry or absorption of
    # an identical native body during transfer. Retained reinforcement history
    # carries no lifecycle credit either.
    REINFORCED = 'reinforced'
    # Retained history can name this type. Nothing writes it since manual tier
    # pins were removed (2026-10-13), and lifecycle derivation ignores it.
    TIER_MODE_CHANGED = 'tier_mode_changed'
    # One retained target of a correction or merge. Its occurrence identifies
    # the decision separately from the target's effective retirement state.
    SUPERSEDED = 'superseded'
    # A canceled decision retains structural proof but no reason or reason quotes.
    CANCELED_CORRECTION = 'canceled_correction'
    # Emitted when a record's routing facets are re-derived from its
    # existing content (classifier re-stamp); declared types are preserved
    # as provenance so the rewrite of routing authority is audited.
    RESTAMPED = 'restamped'
    # Emitted when a free-form owned write receives its first classifier
    # stamp after the canonical commit. Classifier-owned fields only; the
    # body's updated time, authorship, citations, and lifecycle are untouched.
    CLASSIFIED = 'classified'
    # Cancels one correction occurrence and restores only its owned effects.
    # The winner disposition and complete proof determine its restored state.
    # Repeating a completed undo is a replay/refusal, never a redo.
    CORRECTION_REVERTED = 'correction_reverted'
    # Retained history can name this type. Nothing writes it since an import
    # its source withdrew is deleted (2026-11-10). The stored events table
    # lists every type, so this one leaves with the store conversion that
    # removes those imports and their events.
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


# Authored assertions affect provenance, reviewed state and dependency proof.
# Their history is portable; lifecycle credit is a separate, local decision.
ASSERTION_EVENT_TYPES = frozenset({MemoryEventType.REAFFIRMED, MemoryEventType.REINFORCED, MemoryEventType.READOPTED})


def assertion_credit(metadata: dict) -> bool:
    """Read an assertion's explicit credit flag; its event kind decides eligibility."""
    credit = metadata.get('lifecycle_credit', True)
    if type(credit) is not bool:
        raise ValueError('assertion lifecycle_credit must be a boolean when present')
    return credit


ACTIVITY_EVENT_TYPES = (
    MemoryEventType.CREATED,
    MemoryEventType.CORRECTION_REVERTED, MemoryEventType.SUPERSEDED,
    MemoryEventType.ARRIVED,
    MemoryEventType.READOPTED,
)


def is_revision_token(raw: object) -> bool:
    """Whether ``raw`` is an opaque revision token: 32 lowercase hex characters.

    A note and a citation set both carry a revision minted by truncating a
    sha256 digest, so one rule decides whether a stored or supplied token is
    usable at all.
    """
    return (
        type(raw) is str
        and len(raw) == REVISION_TOKEN_WIDTH
        and all(char in '0123456789abcdef' for char in raw)
    )


def new_note_id() -> str:
    """A fresh note id: the prefix and 16 random lowercase hex characters."""
    return NOTE_ID_PREFIX + secrets.token_hex(NOTE_ID_HEX // 2)


def is_note_id(raw: object) -> bool:
    """Whether ``raw`` has the exact shape of a note id."""
    return (
        type(raw) is str
        and len(raw) == len(NOTE_ID_PREFIX) + NOTE_ID_HEX
        and raw.startswith(NOTE_ID_PREFIX)
        and all(char in '0123456789abcdef' for char in raw[len(NOTE_ID_PREFIX):])
    )


def note_revision(*, note_id: str, content: str, client: str | None, model: str | None, at: str) -> str:
    """The opaque revision a note's current state carries; any change moves it."""
    state = json.dumps({'note_id': note_id, 'content': content, 'client': client, 'model': model, 'at': at},
                       sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(f'note.v1\n{state}'.encode()).hexdigest()[:REVISION_TOKEN_WIDTH]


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
