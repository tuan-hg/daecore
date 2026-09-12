"""Exercise the shipped recall serializer with an already composed bundle."""
import json
from types import SimpleNamespace

from daecore.server.packets import recall_packet, tool_result


def packaged(bundle):
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle,
                           as_of_status=None, duration_ms=0)
    result = tool_result(packet)
    assert len(result.content) == 1 and result.structured_content is None
    return json.loads(result.content[0].text)
