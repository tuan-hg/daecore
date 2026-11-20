"""Exercise the shipped recall serializer with an already composed bundle."""
import json
import time
from types import SimpleNamespace

from pydantic import TypeAdapter

from daecore.retrieval import context_composer
from daecore.server.packets import (
    PendingToolResult,
    RecallPacket,
    recall_delivery_size,
    recall_packet,
    reply_body,
)


def with_recording_date(item):
    """Give a hand-built presentation fixture the date real producers supply.

    Apply before composition, never to its output. Explicit values (including
    invalid ones) survive so packet validation still detects producer defects.
    """
    return {'recorded_at': '2026-10-20T00:00:00Z', 'time_basis': 'recorded', **item}


def with_recording_dates(items):
    return [with_recording_date(item) for item in items]


def packaged(bundle, *, calendar=None, view=None):
    """The recall reply an agent receives for ``bundle``, its times shown by ``calendar``, after
    checking it is the exact rendering of a valid internal packet within the delivery bound."""
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0, calendar=calendar)
    assert TypeAdapter(RecallPacket).validate_python(packet, strict=True) == packet
    result = PendingToolResult(packet, view=view).serialize(time.perf_counter())
    assert len(result.content) == 1 and result.structured_content is None
    assert result.content[0].text == reply_body(packet, view)
    assert packet['returned'] == len(bundle['items']) == len(packet['items'])
    # Code-mode hosts charge the SDK envelope after escaping the inner body.
    delivered_bytes = len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8'))
    assert delivered_bytes == recall_delivery_size(packet, view) <= context_composer.RESPONSE_BUDGET_BYTES
    return json.loads(result.content[0].text)


def fuller_reads(reply: dict) -> list[tuple[str, ...]]:
    """The inspect sections each of the reply's `next` calls asks for, in order; () reads an item whole."""
    return [tuple(call['arguments'].get('include', ())) for call in reply.get('next', ()) if call['tool'] == 'inspect']


def omission_statement(reply: dict) -> str | None:
    """The notice saying what a recall left out to fit its reply, if it left anything out."""
    return next((notice['message'] for notice in reply.get('notices', ()) if notice['code'] == 'metadata_omitted'),
                None)


def rendered_size(reply: dict) -> int:
    """UTF-8 bytes of an already rendered reply, written as the serializer writes it."""
    return len(json.dumps(reply, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8'))
