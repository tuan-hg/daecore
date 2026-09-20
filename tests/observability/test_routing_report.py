"""Retained query logs keep their routing meaning across a public tool rename."""
from daecore.observability.routing_report import build_routing_report


def test_timeline_rename_does_not_dilute_chronological_routing_counts():
    tools = ['recall', 'recall_timeline', 'timeline', 'recent_context']
    result = build_routing_report([{'tool': tool, 'agent_runtime': 'codex'} for tool in tools])
    assert result['total'] == 4 and result['browse'] == 3 and result['browse_share'] == .75
    assert result['per_tool'] == dict.fromkeys(tools, 1), 'historical names remain exact in the breakdown'
