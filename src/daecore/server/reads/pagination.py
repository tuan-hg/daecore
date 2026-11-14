"""Shared date bounds and process-bound cursors for exact paged reads."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets

from daecore.server.reads.dating import UNDATED_POSITIONS
from daecore.time_utils import sortable_time

_KEY = secrets.token_bytes(32)


class PageError(ValueError):
    """A read cannot answer as asked; ``field`` names the request argument an invalid_request is about."""

    def __init__(self, code: str, message: str, *, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.field = field


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def access_binding(policy) -> list:
    """What a paged read binds of the registry and consent it ran under.

    A reader sees a workspace's documents through its registration and root,
    and imported memory while its source stays eligible under the same source
    identity. Sync bookkeeping (when a source was last mirrored, how many
    records it holds, update stamps) and root availability observations change
    none of that, so they do not retire a cursor. Callers compare the resolved
    workspace selection separately.
    """
    from daecore.memory.consent import eligible_consent_keys

    registry = policy.get('registry') or {}
    consent = policy.get('consent') or {}
    return [
        sorted([str(entry['workspace_id']), str(entry.get('root_path') or ''), bool(entry.get('disabled'))]
               for entry in registry.get('workspaces') or ()),
        sorted([key, consent[key].get('source_id')] for key in eligible_consent_keys(consent)),
    ]


def encode_cursor(request, state, after, *, kind: str, now: str | None = None, totals: dict | None = None,
                  fixed_points: dict[str, str] | None = None) -> str:
    """``totals`` carries a listing's exact counts, which stay exact while ``state`` does.
    ``fixed_points`` maps each part of a listing to the sortable time it was fixed at."""
    payload = {'kind': kind, 'request': request, 'state': state, 'after': after,
               'process': hashlib.sha256(_KEY).hexdigest()[:16]}
    if now is not None:
        payload['now'] = now
    if fixed_points is not None:
        payload['fixed_points'] = fixed_points
    if totals is not None:
        payload['totals'] = totals
    body = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    return base64.urlsafe_b64encode(hmac.digest(_KEY, body, 'sha256') + body).decode().rstrip('=')


def group_cursor(page: dict, delivered: int) -> str | None:
    """Resume sorted groups after the prefix that actually fits the reply."""
    after = page['offset'] + delivered
    return encode_cursor(page['request'], page['state'], [str(after), 'groups'],
                         kind='stats_groups', now=page['now']) if after < page['total'] else None


def decode_cursor(cursor: str | None, *, kind: str, frozen_time: bool = False, fixed_points: bool = False,
                  undated: bool = False, opaque_position: bool = False) -> dict | None:
    """Validate one tool's cursor, including its position and optional read instant.

    ``fixed_points`` requires the nonempty map of sortable times ``encode_cursor`` was given.

    A frozen-time population may include records without recorded dates; those
    cursors use the caller's string sentinel instead of a dated position. A
    population that sorts undated passages after every date (``undated``) can
    stop on their position.
    An opaque position belongs to its caller, which validates that tool's
    stream tokens or text offset after this shared signature check.
    """
    if cursor is None:
        return None
    try:
        if not isinstance(cursor, str) or len(cursor) > 2048:
            raise ValueError('invalid cursor size')
        raw = base64.b64decode(cursor + '=' * (-len(cursor) % 4), altchars=b'-_', validate=True)
        signature, body = raw[:32], raw[32:]
        payload = json.loads(body)
        fields = ({'kind', 'request', 'state', 'after', 'process'} | ({'now'} if frozen_time else set())
                  | ({'fixed_points'} if fixed_points else set()))
        if not isinstance(payload, dict) or set(payload) - {'totals'} != fields or payload['kind'] != kind:
            raise ValueError('invalid cursor fields')
        totals = payload.get('totals', {})
        if not isinstance(totals, dict) or not all(
                isinstance(key, str) and type(value) is int and value >= 0 for key, value in totals.items()):
            raise ValueError('invalid cursor totals')
        process = payload['process']
        if not isinstance(process, str) or re.fullmatch(r'[0-9a-f]{16}', process) is None:
            raise ValueError('invalid cursor process identity')
        # A retired signing key cannot verify its old tokens. The key's public
        # fingerprint distinguishes restart from a malformed current token;
        # unverified data can only select a refusal, never a query position.
        if process != hashlib.sha256(_KEY).hexdigest()[:16]:
            raise PageError('cursor_stale', 'the serving process changed; restart without a cursor')
        if not hmac.compare_digest(signature, hmac.digest(_KEY, body, 'sha256')):
            raise ValueError('invalid cursor signature')
        after = payload['after']
        if not opaque_position and (not isinstance(after, list) or len(after) != 2
                                    or not all(isinstance(value, str) for value in after)):
            raise ValueError('invalid cursor position')
        if frozen_time:
            now = payload['now']
            if not isinstance(now, str) or now != sortable_time(now):
                raise ValueError('invalid cursor read instant')
        elif not opaque_position and not (undated and after[0] in UNDATED_POSITIONS) and sortable_time(after[0]) != after[0]:
            raise ValueError('invalid cursor time')
        if fixed_points:
            points = payload['fixed_points']
            if not isinstance(points, dict) or not points or not all(
                    isinstance(part, str) and isinstance(at, str) and at == sortable_time(at)
                    for part, at in points.items()):
                raise ValueError('invalid cursor fixed points')
        return payload
    except PageError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise PageError('invalid_cursor', 'invalid continuation; restart without a cursor') from exc


def longest_fitting_prefix(build, count: int, fits):
    """The page of the longest prefix of ``count`` entries that ``fits``, and how many it holds.

    ``build(n)`` makes the page holding the first ``n`` entries, its cursor
    continuing after the last one, so an entry left off opens the next page.
    One entry is the floor: what a single entry too large for its page means
    is the caller's to decide.
    """
    page = build(count)
    while count > 1 and not fits(page):
        count -= 1
        page = build(count)
    return page, count
