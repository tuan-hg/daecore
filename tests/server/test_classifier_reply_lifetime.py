"""Application selection reaches real timed and frozen tool workers and final replies."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore import read_posture
from daecore.agent_use.features import AgentFeatures, bind_features, current_features
from daecore.server.packets import PendingToolResult, ToolPacket, envelope
from daecore.server.tool_runtime import mcp_tool_guard
from tests.server.test_frozen_reads import frozen_world as frozen_world

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class ModelPacket(ToolPacket):
    models: dict[str, str]


@pytest.mark.parametrize('frozen', [False, True])
def test_guard_carries_features_to_the_worker_and_serialization(frozen_world, frozen):
    caller = threading.get_ident()
    observed = []

    @mcp_tool_guard('health')
    def health() -> ModelPacket:
        # Only the cheap body is substituted. Scheduling, admission, typed
        # validation and final serialization use the production tool guard.
        observed.append((threading.get_ident(), current_features()))
        return PendingToolResult({**envelope('health', outcome='served', duration_ms=0),
                                  'models': {'embedder': 'ready', 'classifier': 'ready'}})

    def invoke(installed):
        with bind_features(AgentFeatures(installed)), read_posture.bind(frozen_world.view if frozen else None):
            return json.loads(health().content[0].text)

    with ThreadPoolExecutor(max_workers=2) as callers:
        installed, absent = list(callers.map(invoke, [True, False]))
    assert installed['models'] == {'embedder': 'ready', 'classifier': 'ready'}
    assert absent['models'] == {'embedder': 'ready'}
    assert len(observed) == 2 and all(thread != caller for thread, _ in observed)
    assert {features.classifier_installed for _, features in observed} == {False, True}
    assert current_features() is None
    # Reusing the frozen worker without a bound request must not inherit its last contract.
    with read_posture.bind(frozen_world.view if frozen else None):
        assert json.loads(health().content[0].text)['models']['classifier'] == 'ready'
    assert observed[-1][1] is None
