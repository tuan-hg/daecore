"""Delivery receipts: the trusted acknowledgement boundary for recall.

An owned memory earns lifecycle credit for being DELIVERED — not for being
retrieved, ranked, or composed. Those are the server's own opinions about a
record, and letting them move a record's tier would make the lifecycle a
feedback loop on the retriever. Credit therefore requires evidence that a
result actually reached the caller, and that evidence is a receipt.

Shape of the mechanism:

* Issuance. A query-bearing current-state recall that delivered results and
  carries an episode identity mints one receipt. The token is a sealed,
  self-contained record of what was delivered — query, focus, identities,
  ranks, score kinds, and a digest of the response body. Self-contained is
  the point: nothing about a pending delivery is held server-side, so a
  restart between delivery and acknowledgement loses no correctness, only
  the credit for that one call.

* Attachment. The token rides out on the response's ``_meta`` under
  ``daecore/receipt``. The relay strips it before the host ever sees it and
  acknowledges it back over the same daemon session. A host that never
  learns the token cannot forge one, and a token that never leaves the
  daemon's own transport cannot be replayed from outside it.

* Acknowledgement. :func:`acknowledge` opens the token, revalidates it
  against the live epoch and clock, and settles it in one store
  transaction. The receipt id is unique in the settlement ledger, so a
  retried acknowledgement is a ``duplicate`` and nothing is written twice.

* Epoch. The epoch is durable installation state. Advancing it invalidates
  every token minted before the advance, which is how a planned shutdown
  refuses late acknowledgements it can no longer adjudicate. An unplanned
  restart leaves the epoch untouched: outstanding tokens stay valid until
  they expire on their own.

Every failure here is soft for the caller: a recall that cannot mint a
receipt still returns its evidence, and an acknowledgement that cannot
settle returns an outcome, never an exception into the response path.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
import uuid
from datetime import timedelta
from typing import Any

from daecore.memory.lifecycle import LIFECYCLE_CREDIT_RANK_MAX
from daecore.time_utils import format_time, utc_now

RECEIPT_TOKEN_PREFIX = 'dcr1:'
RECEIPT_PAYLOAD_VERSION = 1
# Result `_meta` key the relay strips and acknowledges. The `daecore/` prefix
# keeps it inside this server's namespace on a shared meta object.
RECEIPT_META_KEY = 'daecore/receipt'
RECEIPT_ACK_METHOD = 'daecore/receipt/ack'
_TOKEN_AAD = b'daecore-delivery-receipt-v1'
_NONCE_BYTES = 12

# A receipt is acknowledged by the relay on the same turn it is issued, so a
# short life is generous. The skew allowance covers the clock difference
# between minting and adjudicating within one process, not across machines.
RECEIPT_TTL_SECONDS = 120.0
RECEIPT_CLOCK_SKEW_SECONDS = 5.0

# Outstanding-token caps. Per-episode bounds one conversation's ability to
# accumulate unacknowledged credit; the global bound keeps the volatile set
# from growing without limit when a relay stops acknowledging entirely.
MAX_OUTSTANDING_PER_EPISODE = 8
MAX_OUTSTANDING_GLOBAL = 256

# Drain: acknowledgements are admitted until the outstanding set empties or
# the deadline passes, and only then does the epoch advance.

# Re-exported, not redefined: the store owns the settlement vocabulary.
from daecore.memory.lifecycle import (  # noqa: E402
    OUTCOME_COMMITTED,
    OUTCOME_DUPLICATE,
)

OUTCOME_EXPIRED = 'expired'
OUTCOME_INVALID = 'invalid'
OUTCOME_UNAVAILABLE = 'retryable_unavailable'


class ReceiptError(RuntimeError):
    """A receipt could not be sealed or opened."""


# ----------------------------------------------------------------- key state


class _KeyState:
    """Process-cached receipt key: configured explicitly or resolved once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._configured = False
        self._resolved = False
        self._key: bytes | None = None

    def configure(self, key: bytes | None) -> None:
        if key is not None and (
            not isinstance(key, bytes | bytearray) or len(key) != 32
        ):
            raise ValueError('receipt key must be exactly 32 bytes or None')
        with self._lock:
            self._configured = True
            self._key = None if key is None else bytes(key)

    def reset(self) -> None:
        with self._lock:
            self._configured = False
            self._resolved = False
            self._key = None

    def current(self) -> bytes | None:
        with self._lock:
            if self._configured or self._resolved:
                return self._key
        resolved = self._resolve()
        with self._lock:
            if not self._configured and not self._resolved:
                self._resolved = True
                self._key = resolved
            return self._key

    @staticmethod
    def _resolve() -> bytes | None:
        try:
            from daecore.security import sqlcipher_keystore
            from daecore.security.keys import derive_delivery_receipt_key

            verdict = sqlcipher_keystore.resolve_key(
                create=False,
                existing_store=True,
            )
            if verdict.key is None:
                return None
            return derive_delivery_receipt_key(verdict.key)
        except Exception:  # noqa: BLE001 — key unavailability is a soft state
            return None


_KEY_STATE = _KeyState()


def configure_receipt_key(key: bytes | None) -> None:
    """Pin the receipt key for this process (None = explicitly unavailable)."""
    _KEY_STATE.configure(key)


def reset_receipt_key() -> None:
    """Drop any configured or cached key so the next use resolves fresh."""
    _KEY_STATE.reset()


def receipt_key() -> bytes | None:
    """The process receipt key, or None when no keystore tier supplies one."""
    return _KEY_STATE.current()


def _aesgcm(key: bytes):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    if not isinstance(key, bytes | bytearray) or len(key) != 32:
        raise ReceiptError('receipt key must be exactly 32 bytes')
    return AESGCM(bytes(key))


# ---------------------------------------------------------------- token seal


def seal_receipt(payload: dict[str, Any], key: bytes) -> str:
    """Seal one receipt payload into an opaque token string."""
    try:
        body = json.dumps(
            payload, sort_keys=True, separators=(',', ':'),
        ).encode('utf-8')
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = _aesgcm(key).encrypt(nonce, body, _TOKEN_AAD)
        encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode('ascii')
        return RECEIPT_TOKEN_PREFIX + encoded
    except ReceiptError:
        raise
    except Exception as exc:  # noqa: BLE001 — normalize crypto failures
        raise ReceiptError('receipt token could not be sealed') from exc


def open_receipt(token: str, key: bytes) -> dict[str, Any]:
    """Open a sealed token, or raise :class:`ReceiptError`.

    Authentication failure and malformed input are the same outcome on
    purpose: a caller learns only that the token is unusable, never which
    part of it the daemon rejected.
    """
    if not isinstance(token, str) or not token.startswith(RECEIPT_TOKEN_PREFIX):
        raise ReceiptError('receipt token is not a Daecore receipt')
    try:
        raw = base64.urlsafe_b64decode(
            token[len(RECEIPT_TOKEN_PREFIX):].encode('ascii')
        )
        if len(raw) <= _NONCE_BYTES:
            raise ReceiptError('receipt token is truncated')
        plaintext = _aesgcm(key).decrypt(
            raw[:_NONCE_BYTES], raw[_NONCE_BYTES:], _TOKEN_AAD,
        )
        payload = json.loads(plaintext.decode('utf-8'))
    except ReceiptError:
        raise
    except Exception as exc:  # noqa: BLE001 — normalize crypto/parse failures
        raise ReceiptError('receipt token could not be opened') from exc
    if not isinstance(payload, dict):
        raise ReceiptError('receipt payload is not an object')
    return payload


def response_digest(body: str) -> str:
    """The digest a receipt binds to the response text it was issued with."""
    return hashlib.sha256((body or '').encode('utf-8')).hexdigest()


# ----------------------------------------------------------- outstanding set


class _Outstanding:
    """Volatile record of tokens minted but not yet acknowledged.

    Deliberately not durable. Its only jobs are bounding issuance and
    telling a drain when it is safe to advance the epoch; losing it on
    restart forfeits nothing but the pending credit, which the epoch and
    the token's own expiry already make unclaimable.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}

    def _expire_locked(self, now: float) -> None:
        for receipt_id in [
            key for key, entry in self._entries.items()
            if entry['expires_at_monotonic'] <= now
        ]:
            self._entries.pop(receipt_id, None)

    def admit(self, *, receipt_id: str, episode: str, epoch: int, ttl: float) -> bool:
        """Reserve a slot for one new token. False when a cap is reached."""
        now = time.monotonic()
        with self._lock:
            self._expire_locked(now)
            if len(self._entries) >= MAX_OUTSTANDING_GLOBAL:
                return False
            per_episode = sum(
                1 for entry in self._entries.values()
                if entry['episode'] == episode
            )
            if per_episode >= MAX_OUTSTANDING_PER_EPISODE:
                return False
            self._entries[receipt_id] = {
                'episode': episode,
                'epoch': int(epoch),
                'expires_at_monotonic': now + ttl,
            }
            return True

    def release(self, receipt_id: str) -> None:
        with self._lock:
            self._entries.pop(receipt_id, None)

    def pending(self) -> int:
        now = time.monotonic()
        with self._lock:
            self._expire_locked(now)
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_OUTSTANDING = _Outstanding()


def outstanding_count() -> int:
    """How many issued tokens are still unacknowledged and unexpired."""
    return _OUTSTANDING.pending()


def reset_outstanding() -> None:
    """Drop the volatile outstanding set (process teardown and tests)."""
    _OUTSTANDING.clear()


# -------------------------------------------------------------- link shaping


def delivered_links(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Project a delivered packet into settlement links, in delivered order.

    Every delivered atom becomes a link, including source projections and
    ranks past the credit cut: the occurrence is a record of what was
    delivered, not only of what earned something. ``lifecycle_credit`` here
    is the issuing side's expectation; the store revalidates it against
    live record state before granting anything.
    """
    links: list[dict[str, Any]] = []
    for index, atom in enumerate(bundle.get('items') or [], start=1):
        memory_id = str(atom.get('memory_id') or '')
        if not memory_id:
            continue
        kind = str(atom.get('kind') or 'source_projection')
        links.append({
            'memory_id': memory_id,
            'revision_identity': atom.get('revision_identity'),
            'kind': kind,
            'final_rank': index,
            'score_kind': atom.get('score_kind'),
            'lifecycle_credit': bool(
                kind == 'owned_memory' and index <= LIFECYCLE_CREDIT_RANK_MAX
            ),
        })
    return links


# ------------------------------------------------------------------ issuance


def issue_receipt(
    *,
    bundle: dict[str, Any],
    body: str,
    episode: str | None,
    requester: str | None = None,
    retrieval_identity: str | None = None,
    epoch: int,
    now=None,
) -> dict[str, Any] | None:
    """Mint one sealed receipt for a delivered packet, or None.

    None is a normal outcome, not an error: no key, no episode identity,
    nothing delivered, or the outstanding caps are full. The caller serves
    its evidence either way — a missing receipt costs credit, never
    results.
    """
    key = receipt_key()
    if key is None or not episode:
        return None
    links = delivered_links(bundle)
    if not links:
        return None
    at = now or utc_now()
    receipt_id = 'rcpt_' + uuid.uuid4().hex
    if not _OUTSTANDING.admit(
        receipt_id=receipt_id,
        episode=str(episode),
        epoch=int(epoch),
        ttl=RECEIPT_TTL_SECONDS,
    ):
        return None
    payload = {
        'v': RECEIPT_PAYLOAD_VERSION,
        'receipt_id': receipt_id,
        'epoch': int(epoch),
        'issued_at': format_time(at),
        'expires_at': format_time(
            at + timedelta(seconds=RECEIPT_TTL_SECONDS)
        ),
        'query': str(bundle.get('query') or ''),
        'focus': bundle.get('focus'),
        'episode': str(episode),
        'requester': requester,
        'retrieval_identity': retrieval_identity,
        'links': links,
        'response_digest': response_digest(body),
    }
    try:
        token = seal_receipt(payload, key)
    except ReceiptError:
        _OUTSTANDING.release(receipt_id)
        return None
    return {'receipt_id': receipt_id, 'token': token}


# ----------------------------------------------------------- acknowledgement


def _within_clock_window(payload: dict[str, Any], now) -> bool:
    from daecore.memory.schema import parse_time

    try:
        issued_at = parse_time(payload.get('issued_at'))
        expires_at = parse_time(payload.get('expires_at'))
    except (TypeError, ValueError):
        return False
    skew = timedelta(seconds=RECEIPT_CLOCK_SKEW_SECONDS)
    return (
        expires_at
        == issued_at + timedelta(seconds=RECEIPT_TTL_SECONDS)
        and issued_at - skew <= now <= expires_at + skew
    )


def acknowledge(
    token: str,
    *,
    response_digest_claim: str,
    store,
    index_path,
    epoch: int,
    now=None,
) -> dict[str, Any]:
    """Adjudicate and settle one acknowledged delivery.

    Returns ``{'outcome': ..., 'receipt_id': ..., 'credited': [...]}``.
    Outcomes are exhaustive and never raise into the transport:

    ``committed``   the settlement landed;
    ``duplicate``   this receipt already settled; the first commit stands;
    ``expired``     the token outlived its window or its epoch;
    ``invalid``     unopenable, malformed, or digest-mismatched;
    ``retryable_unavailable`` the store could not be written right now.

    The digest check is what makes the acknowledgement an acknowledgement:
    it proves the acknowledger holds the same response body the receipt was
    minted for, so credit cannot be claimed for a response nobody received.
    """
    key = receipt_key()
    if key is None:
        return {'outcome': OUTCOME_UNAVAILABLE, 'receipt_id': None, 'credited': []}
    try:
        payload = open_receipt(token, key)
    except ReceiptError:
        return {'outcome': OUTCOME_INVALID, 'receipt_id': None, 'credited': []}

    receipt_id = str(payload.get('receipt_id') or '')
    if int(payload.get('v') or 0) != RECEIPT_PAYLOAD_VERSION or not receipt_id:
        return {'outcome': OUTCOME_INVALID, 'receipt_id': None, 'credited': []}
    if int(payload.get('epoch') or 0) != int(epoch):
        _OUTSTANDING.release(receipt_id)
        return {'outcome': OUTCOME_EXPIRED, 'receipt_id': receipt_id, 'credited': []}
    at = now or utc_now()
    if not _within_clock_window(payload, at):
        _OUTSTANDING.release(receipt_id)
        return {'outcome': OUTCOME_EXPIRED, 'receipt_id': receipt_id, 'credited': []}
    if str(payload.get('response_digest') or '') != str(response_digest_claim or ''):
        _OUTSTANDING.release(receipt_id)
        return {'outcome': OUTCOME_INVALID, 'receipt_id': receipt_id, 'credited': []}

    occurrence = {
        'schema_version': RECEIPT_PAYLOAD_VERSION,
        'occurrence_id': 'occ_' + receipt_id.removeprefix('rcpt_'),
        'query': str(payload.get('query') or ''),
        'focus': payload.get('focus'),
        'created_at': str(payload.get('issued_at') or format_time(at)),
        'requester': payload.get('requester'),
        'retrieval_identity': payload.get('retrieval_identity'),
    }
    links = [dict(link) for link in (payload.get('links') or [])]
    unavailable = {
        'outcome': OUTCOME_UNAVAILABLE,
        'receipt_id': receipt_id,
        'credited': [],
    }
    # An acknowledgement is a peer-initiated canonical-store write, so it takes
    # the ordinary background-mutation gate: it re-checks the durable kill
    # switch and enrols in quiescence accounting, which is what lets a
    # maintenance quiesce prove no store write is in flight. Deferral costs
    # this delivery its lifecycle credit and nothing else — the receipt is left
    # outstanding, so a relay that retries can still settle it.
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    try:
        with background_mutation_unit('delivery-receipt-ack') as admitted:
            if not admitted:
                return unavailable
            result = _settle_against_current_corpus(
                store=store,
                index_path=index_path,
                receipt_id=receipt_id,
                occurrence=occurrence,
                links=links,
                now=at,
            )
    except ValueError:
        # A current-schema payload or lifecycle invariant is invalid. Retrying
        # the same sealed receipt cannot repair durable bytes, so release it
        # instead of keeping a permanently un-settleable acknowledgement live.
        _OUTSTANDING.release(receipt_id)
        return {
            'outcome': OUTCOME_INVALID,
            'receipt_id': receipt_id,
            'credited': [],
        }
    except Exception:  # noqa: BLE001 — busy or temporarily unavailable store
        return unavailable
    _OUTSTANDING.release(receipt_id)
    return {
        'outcome': result['outcome'],
        'receipt_id': receipt_id,
        'credited': list(result.get('credited') or []),
    }


def _settle_against_current_corpus(
    *, store, index_path, receipt_id: str, occurrence: dict, links: list[dict], now,
):
    """Settle delivery without recreating links to withdrawn source rows.

    The relay acknowledges only after the host has received the response. An
    index publication can therefore withdraw a source result in the small window
    between delivery and settlement. Hold the generation lease while checking
    current membership and committing the store transaction: settlement either
    lands before the withdrawal (whose journal then removes it), or after it
    with the withdrawn source link omitted. There is no window in which cleanup
    can finish and a late acknowledgement can recreate the link.
    """
    source_ids = tuple(dict.fromkeys(
        str(link.get('memory_id') or '')
        for link in links
        if str(link.get('kind') or '') == 'source_projection'
    ))
    if not source_ids:
        return store.settle_delivery(
            receipt_id=receipt_id,
            occurrence=occurrence,
            links=links,
            now=now,
        )

    from daecore import storage
    from daecore.storage import index_generations as gens

    with gens.generation_lease(index_path):
        if not gens.index_exists(index_path):
            raise RuntimeError(
                'cannot settle source delivery without a current index generation'
            )
        conn = storage.open_db_readonly(index_path, allow_wal=True)
        try:
            present: set[str] = set()
            for offset in range(0, len(source_ids), 400):
                batch = source_ids[offset:offset + 400]
                placeholders = ','.join('?' for _ in batch)
                present.update(
                    str(row['id'])
                    for row in conn.execute(
                        'SELECT id FROM chunks WHERE memory_id IS NULL '
                        f'AND id IN ({placeholders})',
                        batch,
                    ).fetchall()
                )
        finally:
            conn.close()
        withdrawn = set(source_ids) - present
        return store.settle_delivery(
            receipt_id=receipt_id,
            occurrence=occurrence,
            links=links,
            withdrawn_source_ids=withdrawn,
            now=now,
        )


# ------------------------------------------------------------ result binding


def attach_receipt(body: str, token: str | None):
    """Return the tool result for ``body``, carrying ``token`` when present.

    Without a token this is the plain string the tool has always returned —
    a receipt is an addition to the response, never a change to it. With
    one, the body is wrapped so the token can ride in result ``_meta``
    where the relay finds it and the host never does. ``structured_content``
    is filled to match the tool's declared ``-> str`` output schema.
    """
    if not token:
        return body
    try:
        from mcp_types import CallToolResult, TextContent

        return CallToolResult(
            content=[TextContent(type='text', text=body)],
            structured_content={'result': body},
            meta={RECEIPT_META_KEY: token},
        )
    except Exception:  # noqa: BLE001 — a receipt must never cost the response
        # Returning the SAME object, not a copy: the recall caller tells a
        # silent attachment failure from a real issuance by identity against
        # the body it passed in. A copy here would report every success as a
        # failure, so keep this `body` itself.
        return body


# ----------------------------------------------------------------- epoch/drain


class _EpochState:
    """Process view of the durable epoch, read once and updated on advance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch: int | None = None

    def current(self, store) -> int | None:
        with self._lock:
            if self._epoch is not None:
                return self._epoch
        try:
            resolved = int(store.backend.delivery_receipt_epoch())
        except Exception:  # noqa: BLE001 — no epoch means no issuance, not an error
            return None
        with self._lock:
            if self._epoch is None:
                self._epoch = resolved
            return self._epoch

    def set(self, epoch: int) -> None:
        with self._lock:
            self._epoch = int(epoch)

    def reset(self) -> None:
        with self._lock:
            self._epoch = None


_EPOCH_STATE = _EpochState()


def current_epoch(store) -> int | None:
    """The live delivery-receipt epoch, or None when the store cannot say.

    Cached per process: the epoch is durable installation state that only
    this daemon's own drain advances, so re-reading it on every recall
    would be a store round-trip for a value that cannot have changed
    behind us.
    """
    return _EPOCH_STATE.current(store)


def reset_epoch_cache() -> None:
    """Forget the cached epoch so the next use re-reads the store."""
    _EPOCH_STATE.reset()


def _settlement_scope(name: str):
    """Admitted operation scope for the maintenance-side epoch advance.

    Settlement arrives on the daemon's own transport rather than through a
    tool, so it does not inherit `run_mcp_tool`'s scope. It writes the
    canonical store, so it declares its own admitted operation instead of
    writing outside the authority model.

    Deliberately NOT `background_mutation_unit`: the drain runs from inside
    the maintenance quiesce handler, after admission closes and before
    quiescence is requested. The ordinary background gate would refuse it on
    the maintenance fence and on the kill switch — exactly the two states this
    call exists to run under — and the refusal is swallowed upstream, so the
    epoch would silently never advance and a pre-maintenance token would stay
    creditable against the post-maintenance store. `delivery-receipt-drain` is
    therefore declared `safe_during_maintenance`; the acknowledgement path is
    peer-initiated and is not.
    """
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    return operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES[name],
        initiator=Initiator.SCHEDULER,
    )


def drain_and_advance_epoch(store) -> int:
    """Invalidate every pre-maintenance token and advance the epoch.

    The quiesce request occupies the same synchronous relay transport that
    carries acknowledgements, so waiting here cannot drain anything: the ack
    needed to end the wait cannot arrive until this call returns. Pending
    credit is deliberately forfeited instead. Advancing the durable epoch also
    invalidates tokens held by a relay after this process lost its volatile
    outstanding set in a restart.
    """
    _OUTSTANDING.clear()
    with _settlement_scope('delivery-receipt-drain'):
        new_epoch = int(store.backend.advance_delivery_receipt_epoch())
    _EPOCH_STATE.set(new_epoch)
    return new_epoch


# ------------------------------------------------------- transport extension


def receipt_extension():
    """The MCP extension serving ``daecore/receipt/ack``.

    The acknowledgement is a server method, not a tool. A tool would appear
    in ``tools/list`` and be callable by the host — exactly the party the
    token is kept from. As an extension method it is reachable only by a
    peer that already speaks this daemon's transport and holds a token it
    was handed on the same session.
    """
    from typing import Any as _Any

    from mcp.server.extension import Extension, MethodBinding
    from mcp_types import RequestParams
    from pydantic import BaseModel

    class ReceiptAckParams(RequestParams):
        # Wire names are camelCase (`responseDigest`) via the SDK's alias
        # generator. Note it also sets `populate_by_name`/`validate_by_name`,
        # so the snake_case field name is accepted too — this boundary is not
        # narrowed by the alias, and nothing here may assume a sender was
        # rejected for spelling. Authority comes from the token, not the shape.
        token: str
        response_digest: str

    class ReceiptAckResult(BaseModel):
        outcome: str
        receipt_id: str | None = None
        credited: list[str] = []

    async def _handle(ctx: _Any, params: ReceiptAckParams) -> ReceiptAckResult:
        import daecore.server as _s

        try:
            store = _s._get_memory_store()
        except Exception:  # noqa: BLE001 — an unopenable store is retryable
            return ReceiptAckResult(outcome=OUTCOME_UNAVAILABLE)
        epoch = current_epoch(store)
        if epoch is None:
            return ReceiptAckResult(outcome=OUTCOME_UNAVAILABLE)
        result = acknowledge(
            params.token,
            response_digest_claim=params.response_digest,
            store=store,
            index_path=_s._get_config().index_path,
            epoch=epoch,
        )
        return ReceiptAckResult(
            outcome=result['outcome'],
            receipt_id=result.get('receipt_id'),
            credited=list(result.get('credited') or []),
        )

    class DeliveryReceiptExtension(Extension):
        identifier = 'dev.daecore/delivery-receipts'

        def methods(self):
            return (
                MethodBinding(
                    method=RECEIPT_ACK_METHOD,
                    params_type=ReceiptAckParams,
                    handler=_handle,
                ),
            )

    return DeliveryReceiptExtension()


__all__ = [
    'MAX_OUTSTANDING_GLOBAL',
    'MAX_OUTSTANDING_PER_EPISODE',
    'OUTCOME_COMMITTED',
    'OUTCOME_DUPLICATE',
    'OUTCOME_EXPIRED',
    'OUTCOME_INVALID',
    'OUTCOME_UNAVAILABLE',
    'RECEIPT_ACK_METHOD',
    'RECEIPT_CLOCK_SKEW_SECONDS',
    'RECEIPT_META_KEY',
    'RECEIPT_PAYLOAD_VERSION',
    'RECEIPT_TOKEN_PREFIX',
    'RECEIPT_TTL_SECONDS',
    'ReceiptError',
    'acknowledge',
    'attach_receipt',
    'configure_receipt_key',
    'current_epoch',
    'delivered_links',
    'drain_and_advance_epoch',
    'issue_receipt',
    'open_receipt',
    'outstanding_count',
    'receipt_extension',
    'receipt_key',
    'reset_epoch_cache',
    'reset_outstanding',
    'reset_receipt_key',
    'response_digest',
    'seal_receipt',
]
