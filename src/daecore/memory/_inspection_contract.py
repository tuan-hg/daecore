"""What every inspection lane shares: its refusals, continuation tokens and label facts."""
from __future__ import annotations

import base64
import binascii
import json
from enum import Enum
from typing import Any

_CURSOR_VERSION = 2


class StaleEvidenceReference(LookupError):
    """The reference resolves to no current record or serving occurrence.

    A recall handed out this reference against an earlier state: the source
    was edited, re-chunked, or removed since. Run recall again for a current
    reference — inspection never retargets to similar text.
    """


class InvalidContinuation(ValueError):
    """The supplied continuation token is not one this surface issued."""


class DocumentTextUnavailable(LookupError):
    """An indexed records file has passages but keeps no document text."""


class ClassificationState(str, Enum):
    """Whether a record's text is labeled by the current classifier.

    ``COMPLETE`` means a label exists for its exact text under the current
    classifier contract; ``PENDING`` means labeling has not reached it yet;
    ``UNAVAILABLE`` means no classifier is staged.
    """

    COMPLETE = "complete"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


def classification_state(*, contract: str | None, labeled: bool) -> ClassificationState:
    """Classify the read's exact input under its captured inference contract."""
    if contract is None:
        return ClassificationState.UNAVAILABLE
    return ClassificationState.COMPLETE if labeled else ClassificationState.PENDING


def label_payload(store, digest: bytes, *, contract: str | None) -> dict[str, Any]:
    """Optional labels for display; a failed read cannot invent a negative label."""
    labels = {}
    readable = contract is None
    if contract is not None and store is not None:
        try:
            labels = store.facet_labels([digest], contract=contract)
            readable = True
        except Exception:  # noqa: BLE001 -- display still returns the exact evidence with unknown labels
            pass
    label = labels.get(digest)
    return {
        'content_types': list(label.content_types) if label is not None else None,
        'facet_posteriors': dict(label.posteriors) if label is not None else None,
        'classifier_version': label.classifier_version if label is not None else None,
        'tau_version': label.tau_version if label is not None else None,
        'classification': classification_state(contract=contract, labeled=label is not None).value if readable else None,
    }


def events_cursor(reference: str, *, offset: int, classifier_installed: bool) -> str:
    """One opaque continuation token — never a set of caller-tunable offsets.

    It is bound to the record it pages, so it cannot be replayed against another one.
    """
    payload = {
        'v': _CURSOR_VERSION,
        'reference': reference,
        'events_offset': offset,
        'classifier_installed': classifier_installed,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return base64.urlsafe_b64encode(raw.encode('utf-8')).decode('ascii').rstrip('=')


def decode_cursor(cursor: str | None) -> dict[str, Any]:
    if not cursor:
        return {}
    padded = cursor + '=' * (-len(cursor) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode('ascii')))
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise InvalidContinuation(
            'continuation token is not one this surface issued; '
            'call inspect again without a cursor'
        ) from exc
    if not isinstance(payload, dict):
        raise InvalidContinuation('continuation token payload is malformed')
    # The version is CHECKED, not merely carried. An unchecked field is not a
    # version, and the day a second layout ships an old token would be read
    # under the new rules instead of refused.
    if payload.get('v') != _CURSOR_VERSION:
        raise InvalidContinuation(
            'continuation token was issued under a different pagination '
            'layout; call inspect again without a cursor'
        )
    return payload


def require_cursor_reference(page: dict[str, Any], reference: str) -> None:
    """Refuse a token issued for a different reference.

    The token carries an offset into ONE record's event list. Applied to
    another record it does not fail — it silently returns that record's events
    from an unrelated position, which reads as a complete page of evidence
    while quietly omitting everything before the offset.
    """
    issued_for = page.get('reference')
    if issued_for is not None and str(issued_for) != reference:
        raise InvalidContinuation(
            f'continuation token was issued for {str(issued_for)!r}, not '
            f'{reference!r}; call inspect again without a cursor'
        )
