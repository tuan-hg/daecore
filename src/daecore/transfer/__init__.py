"""Direct, authenticated continuity transfer between two Daecore installations.

One destination creates a single-use receive request; one source validates
that request, lets its operator confirm the recipient, and streams one
coherent snapshot of its continuity over a pinned TLS 1.3 connection. The
package owns the request contract, the wire framing, the member encoding and
validation, the source snapshot, the destination staging, the journaled
publication, and its recovery. The CLI only renders and approves.
"""
from __future__ import annotations

from daecore.transfer.contracts import (
    RECEIVE_REQUEST_VERSION,
    TRANSFER_RESULT_SCHEMA_VERSION,
    TRANSFER_WIRE_VERSION,
    ReceiveRequest,
    TransferError,
    TransferOutcome,
    TransferRecoveryRequired,
    TransferRefusal,
    render_fingerprint,
)
from daecore.transfer.receiver import TransferPresentation, receive_continuity
from daecore.transfer.sender import send_continuity

__all__ = [
    'RECEIVE_REQUEST_VERSION',
    'TRANSFER_RESULT_SCHEMA_VERSION',
    'TRANSFER_WIRE_VERSION',
    'ReceiveRequest',
    'TransferError',
    'TransferOutcome',
    'TransferPresentation',
    'TransferRecoveryRequired',
    'TransferRefusal',
    'receive_continuity',
    'render_fingerprint',
    'send_continuity',
]
