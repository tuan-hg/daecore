"""What every inspection lane shares: its refusals and continuation tokens."""
from __future__ import annotations

import base64
import binascii
import json
from typing import Any

_CURSOR_VERSION = 2


class StaleEvidenceReference(LookupError):
    """The reference resolves to no current record or serving occurrence.

    A recall handed out this reference against an earlier state: the source
    was edited, re-chunked, or removed since. Run recall again for a current
    reference — inspection never retargets to similar text.
    """

    code = 'stale_id'


class DisconnectedSourceReference(StaleEvidenceReference):
    """The memory came from a native source that is disconnected, so nothing reads it until it reconnects."""

    code = 'source_disconnected'


class InvalidContinuation(ValueError):
    """The supplied continuation token is not one this surface issued."""

    code = 'invalid_cursor'


class DeliveryHistoryChanged(InvalidContinuation):
    """A delivery page was requested after its underlying rows changed."""

    code = 'cursor_stale'


def events_cursor(reference: str, *, offset: int, classifier_installed: bool) -> str:
    """One opaque continuation token — never a set of caller-tunable offsets.

    It is bound to the record it pages, so it cannot be replayed against another one.
    """
    return _cursor(reference, classifier_installed, events_offset=offset)


def delivery_cursor(reference, classifier_installed, after, binding):
    return _cursor(reference, classifier_installed, delivery_after=after, delivery_binding=binding)


def _cursor(reference, classifier_installed, **position):
    payload = {
        'v': _CURSOR_VERSION,
        'reference': reference,
        **position,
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
    if 'delivery_after' in payload or 'delivery_binding' in payload:
        from daecore.time_utils import sortable_time

        after = payload.get('delivery_after')
        if (not isinstance(after, list) or len(after) != 2 or not isinstance(after[0], str)
                or sortable_time(after[0]) != after[0] or not isinstance(payload.get('reference'), str)
                or type(after[1]) is not int or not 0 < after[1] < 2**63
                or not isinstance(payload.get('delivery_binding'), list) or 'events_offset' in payload):
            raise InvalidContinuation('invalid delivery position; call inspect again without a cursor')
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
