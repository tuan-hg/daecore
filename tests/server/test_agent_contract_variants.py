"""Both application contracts agree with their real SDK dispatch validators."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import re
from functools import wraps
from pathlib import Path
from typing import get_type_hints

import pytest
from mcp.client import Client
from mcp.server.mcpserver import Context, MCPServer
from mcp.shared.exceptions import MCPError

from daecore.agent_use.capabilities import (
    build_adoption_snapshot,
    render_compact_capability_summary,
)
from daecore.agent_use.features import AgentFeatures, current_features
from daecore.server.application import create_application, resource_capabilities
from daecore.server.result_catalog import result_catalog

CLASSIFIER_WORDS = re.compile(
    r'\b(classifier|classification|facets?|focus|focus_strength|labels?|strict_labels?|roles?|scores?|traps?)\b',
    re.IGNORECASE,
)


def listed(app):
    return {tool.name: tool for tool in asyncio.run(app.list_tools())}


def branch(schema, kind):
    return next(item for item in schema.get('anyOf', [schema]) if item.get('type') == kind)


def values(schema):
    return branch(schema, 'array')['items']['enum']


def test_import_exposes_no_application_instance():
    from daecore.server import application

    assert not any(isinstance(value, MCPServer) for value in vars(application).values())


@pytest.mark.parametrize('order', [(True, False, True), (False, True, False)])
def test_constructing_another_variant_cannot_change_a_contract(order):
    apps, before = [], []
    for installed in order:
        app = create_application(AgentFeatures(classifier_installed=installed))
        apps.append(app)
        before.append([tool.model_dump() for tool in asyncio.run(app.list_tools())])
    for app, expected in zip(apps, before, strict=True):
        assert [tool.model_dump() for tool in asyncio.run(app.list_tools())] == expected
        assert ('focus' in app.tool_arguments.schemas['recall']['properties']) is app.agent_features.classifier_installed
    installed = listed(apps[order.index(True)])
    absent = listed(apps[order.index(False)])
    assert set(absent) == set(installed)
    assert set(absent['recall'].input_schema['properties']) == set(installed['recall'].input_schema['properties']) - {'focus'}
    def query(tools, tool):
        return branch(tools[tool].input_schema['properties']['query'], 'object')['properties']

    for tool in ('browse', 'fetch_stats'):
        original, narrowed = query(installed, tool)['where'], query(absent, tool)['where']
        assert narrowed['additionalProperties'] is False
        assert narrowed['properties'] == {key: value for key, value in original['properties'].items()
                                         if key not in {'label', 'strict', 'scored'}}
    for original, narrowed, excluded in (
        (query(installed, 'fetch_stats')['group'], query(absent, 'fetch_stats')['group'], {'label', 'strict_label'}),
        (query(installed, 'fetch_stats')['reports'], query(absent, 'fetch_stats')['reports'],
         {'labels', 'classification'}),
        (installed['inspect'].input_schema['properties']['include'],
         absent['inspect'].input_schema['properties']['include'], {'scores'}),
    ):
        assert values(narrowed) == [item for item in values(original) if item not in excluded]
    text = json.dumps([tool.model_dump() for tool in absent.values()])
    assert not re.search(r'\b(classifier|classification|facets?|roles|focus|focus_strength|unscored)\b', text)


def test_reference_is_the_default_contract_byte_for_byte():
    # `scripts/` is not a package, so import this executable by its file.
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('gen_mcp_doc', root / 'scripts/gen_mcp_doc.py')
    gen_mcp_doc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_mcp_doc)
    assert gen_mcp_doc.render().encode('utf-8') == (root / 'docs/reference/mcp-tools.md').read_bytes()


def _classifier_words(value):
    """Classifier concepts a surface names; a key set to `false` forbids its name."""
    if isinstance(value, dict):
        words = [word for key, item in value.items() if item is not False for word in _classifier_words(key)]
        return words + [word for item in value.values() for word in _classifier_words(item)]
    if isinstance(value, list):
        return [word for item in value for word in _classifier_words(item)]
    return CLASSIFIER_WORDS.findall(value) if isinstance(value, str) else []


@pytest.mark.parametrize('installed', [False, True])
def test_only_the_classifier_contract_names_its_concepts(installed):
    features = AgentFeatures(classifier_installed=installed)
    app = create_application(features)
    functions = {tool.name: tool.fn for tool in app._tool_manager.list_tools()}
    words = _classifier_words([
        [tool.model_dump() for tool in asyncio.run(app.list_tools())], app.instructions,
        json.loads(resource_capabilities(features)),
        result_catalog(functions, features, include_schemas=True),
    ])
    assert bool(words) is installed, words[:10]


@pytest.mark.parametrize('tool, arguments', [
    ('inspect', {'id': 'mem_12345678', 'include': ['context']}),
    ('fetch_stats', {'query': {'reports': ['citations', 'citations']}}),
])
def test_a_refusal_offers_only_what_this_contract_accepts(tool, arguments):
    async def refusal(installed):
        async with Client(create_application(AgentFeatures(classifier_installed=installed))) as client:
            return (await client.call_tool(tool, arguments)).content[0].text

    assert 'accepted' in asyncio.run(refusal(False))
    assert not CLASSIFIER_WORDS.search(asyncio.run(refusal(False)))
    assert CLASSIFIER_WORDS.search(asyncio.run(refusal(True)))


@pytest.mark.parametrize('installed', [True, False])
def test_instructions_and_capability_resource_use_the_application_choice(installed):
    features = AgentFeatures(classifier_installed=installed)
    app = create_application(features)
    snapshot = build_adoption_snapshot(features=features)
    assert render_compact_capability_summary(snapshot) in app.instructions

    async def read():
        async with Client(app) as client:
            result = await client.read_resource('daecore://capabilities')
            return json.loads(result.contents[0].text)

    resource = asyncio.run(read())
    assert resource['catalog_digest'] == snapshot.catalog_digest
    resolved = build_adoption_snapshot(features=features, resolve_install_intent=True)
    assert resource['capabilities'] == sorted(resolved.as_dict()['capabilities'], key=lambda item:
                                             ['callable', 'suggest-only', 'report-only', 'unavailable'].index(item['posture']))
    # Installation intent changes posture on read; package selection still binds the map.
    assert {surface['name'] for capability in resource['capabilities'] for surface in capability['surfaces']
            if surface['kind'] == 'mcp'} == set(listed(app))
    if not installed:
        assert not re.search(r'\b(classifier|classification|facets?|roles|focus|focus_strength)\b',
                             json.dumps(resource) + app.instructions)


@pytest.fixture
def dispatch_apps(monkeypatch):
    """Replace expensive tool work only; registration, models and middleware stay real."""
    from daecore.server.tools import browse, inspect, recall

    reached = []

    def echo(function):
        @wraps(function)
        def dispatched(**kwargs):
            assert isinstance(kwargs.pop('ctx', None), Context)
            installed = current_features().classifier_installed
            reached.append((installed, function.__name__, kwargs))
            return {'installed': installed, 'arguments': kwargs}
        dispatched.__annotations__ = get_type_hints(function, include_extras=True)
        return dispatched

    for module, names in ((browse, ('browse', 'fetch_stats')), (inspect, ('inspect',)), (recall, ('recall',))):
        for name in names:
            monkeypatch.setattr(module, name, echo(getattr(module, name)))
    return {installed: create_application(AgentFeatures(classifier_installed=installed))
            for installed in (True, False)}, reached


@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_stale_arguments_are_rejected_and_valid_calls_stay_isolated(dispatch_apps, mode):
    apps, reached = dispatch_apps

    async def run():
        async with Client(apps[True], mode=mode) as installed, Client(apps[False], mode=mode) as absent:
            for focus in ('general', 'trap', None):
                with pytest.raises(MCPError) as error:
                    await absent.call_tool('recall', {'query': 'one question', 'focus': focus})
                assert error.value.data['unknown_arguments'] == ['focus']
                assert 'focus' not in error.value.data['accepted_arguments']
            invalid = [
                (tool, {'query': {'where': {key: value}}})
                for tool in ('browse', 'fetch_stats')
                for key, valid in (('label', 'trap'), ('strict', False), ('scored', True))
                for value in (valid, None)
            ] + [
                ('fetch_stats', {'query': {'group': ['label']}}),
                ('fetch_stats', {'query': {'group': ['strict_label']}}),
                ('fetch_stats', {'query': {'reports': ['classification']}}),
                ('fetch_stats', {'query': {'reports': ['labels']}}),
                ('inspect', {'id': 'mem_12345678', 'include': ['scores']}),
                ('browse', {'query': {'where': {'created_by': {'label': 'trap'}}}}),
                ('browse', {'query': {'where': {'links': [{'strict': False}]}}}),
                # A list is not grouped, and a count is not ordered.
                ('browse', {'query': {'group': ['state']}}), ('fetch_stats', {'query': {'order': 'oldest_first'}}),
            ]
            for name, arguments in invalid:
                result = await absent.call_tool(name, arguments)
                assert result.is_error, (name, arguments)
                assert json.loads(result.content[0].text)['error']['code'] == 'invalid_arguments'
            assert reached == []
            # Alternate and overlap requests after both registries exist.
            calls = [
                (installed, 'recall', {'query': 'why', 'focus': 'trap'}),
                (absent, 'recall', {'query': 'why', 'workspaces': None}),
                (installed, 'browse', {'query': {'where': {'label': 'constraint', 'strict': True, 'scored': True}}}),
                (absent, 'browse', {'query': {'where': {'created_by': {'model': None}, 'contains': None}}}),
                (installed, 'fetch_stats', {'query': {'group': ['label'], 'reports': ['labels', 'classification']}}),
                (absent, 'fetch_stats', {'query': {'where': None, 'group': ['state'], 'reports': ['citations']}}),
                (installed, 'inspect', {'id': 'mem_12345678', 'include': ['scores']}),
                (absent, 'inspect', {'id': 'mem_12345678', 'include': ['hashes']}),
            ]
            results = await asyncio.gather(*(client.call_tool(name, arguments) for client, name, arguments in calls))
            assert all(not result.is_error for result in results)
            bodies = [json.loads(result.content[0].text) for result in results]
            assert [body['installed'] for body in bodies] == [True, False] * 4
            assert bodies[1]['arguments']['workspaces'] == 'current'
            assert 'focus' not in bodies[1]['arguments']
            assert len(reached) == len(calls)
        assert current_features() is None

    asyncio.run(run())


def test_managed_guidance_accepts_the_same_capability_without_host_writes():
    from daecore.setup import template_root
    from daecore.setup.guide import rendered_guide
    from daecore.setup.render import build_render_params, render
    from tests._helpers.relay_install import select_bundled_runtime

    select_bundled_runtime()
    variants = {}
    for installed in (True, False):
        features = AgentFeatures(classifier_installed=installed)
        params = build_render_params(daecore_version='test', daemon_port=17424, features=features)
        summary = render('{{agent_capability_summary}}', params)
        assert summary == render_compact_capability_summary(build_adoption_snapshot(features=features))
        # Existing host templates and the management guide already contain no facet guidance.
        texts = [render(path.read_text(encoding='utf-8'), params) for path in template_root().rglob('*')
                 if path.is_file() and path.suffix in {'.md', '.tmpl', '.patch'}]
        variants[installed] = rendered_guide(features=features)
        if not installed:
            assert not re.search(r'\b(classifier|classification|facets?|focus_strength)\b', '\n'.join(texts))
    assert variants[True] == variants[False]


@pytest.mark.parametrize('installed', [False, True])
def test_reply_capability_is_captured_and_preserves_user_data(installed):
    import copy
    import time

    from daecore.agent_use.features import bind_features
    from daecore.server.packets import PendingToolResult, reply_body

    metadata = {'roles': ['user-defined'], 'classification': 'user content', 'scores': [1]}
    packet = {'tool': 'recall', 'ok': True, 'outcome': 'served', 'duration_ms': 0,
              'items': [{'id': 'mem_12345678', 'content': 'Keep exactly this text.',
                         'roles': ['decision'], 'focus_strength': 0.9, 'classification': 'complete',
                         'metadata': metadata},
                        {'id': 'mem_87654321', 'content': 'Another exact text.', 'roles': None,
                         'classification': 'pending'}],
              'notices': [{'code': 'labels_unavailable', 'message': 'Labels unavailable'},
                          {'code': 'real_notice', 'message': 'Keep this notice'}]}
    before = copy.deepcopy(packet)
    with bind_features(AgentFeatures(classifier_installed=installed)):
        pending = PendingToolResult(packet)
        measured = json.loads(reply_body(packet))
    with bind_features(AgentFeatures(classifier_installed=not installed)):
        shown = json.loads(pending.serialize(time.perf_counter()).content[0].text)
    assert shown['items'] == measured['items']
    assert shown['items'][0]['metadata'] == metadata
    assert shown['items'][0]['content'] == before['items'][0]['content']
    assert [row['id'] for row in shown['items']] == [row['id'] for row in before['items']]
    assert ('labels' in shown['items'][0]) is installed
    assert ('classification' in shown['items'][1]) is installed
    assert ('focus_strength' in shown['items'][0]) is installed
    assert len(shown['notices']) == (2 if installed else 1)
    assert packet['items'] == before['items']


def test_absent_browse_does_not_offer_classification_only_facts():
    from daecore.server.packets import browse_packet
    from daecore.server.rendering import ReplyView, render
    packet = browse_packet({'items': [
        {'id': 'corp_12345678', 'content': 'A source passage', 'roles': None, 'classification': 'pending'},
        {'id': 'mem_12345678', 'content': 'Memory', 'roles': ['decision'], 'classification': 'complete', 'citations': 0},
    ], 'cursor': None, 'order': 'newest_first'}, duration_ms=0)
    absent = AgentFeatures(classifier_installed=False)
    default = render(packet, ReplyView(features=absent))
    full = render(packet, ReplyView(features=absent, include=frozenset({'record_facts'})))
    assert default['more'] == ['record_facts'] and len(full['record_facts']) == 1
    assert full['record_facts'] == [{'id': 'mem_12345678', 'citations': 0}]
    assert all('roles' not in row for row in full['items'])


def test_absent_inspection_and_stats_omit_classifier_sections_without_changing_packets():
    from daecore.server.rendering import ReplyView, render
    from tests.server.test_reply_views import memory_packet
    packet = memory_packet()
    installed = render(packet, ReplyView(features=AgentFeatures(True), include=frozenset({'scores'})))
    absent = render(packet, ReplyView(features=AgentFeatures(False)))
    assert installed['roles'] == ['decision']
    assert not {'roles', 'scores', 'classification'} & absent.keys()
    assert 'scores' not in absent.get('more', {})
    assert installed['content'] == absent['content']
    from daecore.server.packets import stats_packet

    stats = stats_packet({'totals': {'records': 7}, 'classification': {'scored': 4, 'population': 7},
                          'labels': {'decision': 2, 'population': 7}}, duration_ms=0)
    full_stats = render(stats, ReplyView(features=AgentFeatures(True),
                                        include=frozenset({'classification', 'labels'})))
    absent_stats = render(stats, ReplyView(features=AgentFeatures(False)))
    assert full_stats['classification'] == {'scored': 4, 'population': 7}
    assert absent_stats['totals'] == full_stats['totals'] == {'records': 7}
    assert not {'classification', 'labels'} & absent_stats.keys()
    assert not {'classification', 'labels'} & set(absent_stats.get('more', ()))
