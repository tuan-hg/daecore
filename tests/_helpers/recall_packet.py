"""Exercise the shipped recall serializer with an already composed bundle."""
import json
import time
from types import SimpleNamespace

from daecore.retrieval import context_composer
from daecore.server.packets import PendingToolResult, recall_delivery_size, recall_packet


def packaged(bundle):
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle,
                           as_of_status=None, duration_ms=0)
    result = PendingToolResult(packet).serialize(time.perf_counter())
    assert len(result.content) == 1 and result.structured_content is None
    assert packet['returned'] == len(bundle['items']) == len(packet['items'])
    # Code-mode hosts charge the SDK envelope after escaping the inner body.
    delivered_bytes = len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8'))
    assert delivered_bytes == recall_delivery_size(packet) <= context_composer.RESPONSE_BUDGET_BYTES
    return json.loads(result.content[0].text)
