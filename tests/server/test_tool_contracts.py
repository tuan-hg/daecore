"""Published tool contracts stay within the selected host-size budgets.

Hosts cut what they show a model. Claude Code 2.1.296 shows 4,096
characters of each MCP tool description up front and 16,384 once its tool
search loads the tool; Cursor shortens long descriptions in its listings
(checked 2026-10-28). Each description stays within 4,000 characters and,
with its input schema, whose argument descriptions say what each argument
means, forms the tool's call contract. Codex keeps descriptions whole but
compacts an input schema whose normalized JSON exceeds 5,000 bytes, first by
removing every argument description
(`codex-rs/tools/src/json_schema/compaction.rs`, checked 2026-09-26). Past
either limit the model may lose part of the contract without any error. We conservatively count the complete published
schema, including fields a host might remove. These are size checks, not proof
of what an installed host displays.

No host sends MCP tools to its model in strict tool mode (checked 2026-10-28:
Codex and VS Code Copilot send `strict: false`, Claude Code sets it only for
its own built-in tools). So an argument with a default is optional, and a
null that only means "not given" is left out of the served schema, because
omitting the argument says it and some hosts mishandle nullable unions. Such
a null is still accepted wherever the argument's type accepted it before.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import re
from pathlib import Path

from daecore.server.application import create_application
from daecore.server.tool_inventory import KEEP_NULL, PUBLIC_MCP_TOOL_NAMES
from daecore.server.tools._arguments import MEMORY_WRITING, WORK_NAMING, Workspaces
from tests._server_test_helpers import _BASIC_TOML, configured_server

DESCRIPTION_CHARS = 4_000
CODEX_SCHEMA_BYTES = 5_000
# Every description's characters plus every schema's bytes. A host that loads all tools sends them with each request,
# so text that a reply already gives, or that another argument repeats, is cut before this is raised.
ALL_TOOLS_SIZE = 60_000
# Hermes lists a tool it has not loaded by its name and about this many characters of its description.
LISTED_CHARS = 60


def _served_tools():
    server, _ = configured_server(_BASIC_TOML)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == set(PUBLIC_MCP_TOOL_NAMES)
    return tools


def test_every_description_is_within_budget_unindented_and_unwrapped():
    """A line break inside a paragraph costs an agent about one more token than a space and says nothing more."""
    for tool in _served_tools():
        description = tool.description
        assert len(description) <= DESCRIPTION_CHARS, (tool.name, len(description))
        assert description == description.strip() and '\n ' not in description, tool.name
        # Each line break ends a paragraph or starts a list item.
        assert not re.findall(r'[^\n]\n(?!\n|- )[^\n]*', description), tool.name


def _schema_bytes(tool) -> int:
    return len(json.dumps(tool.input_schema, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def test_all_tools_together_stay_within_the_shared_budget():
    """Each tool can fit its own limits while the set still grows with every release."""
    sizes = {tool.name: len(tool.description) + _schema_bytes(tool) for tool in _served_tools()}
    assert sum(sizes.values()) <= ALL_TOOLS_SIZE, sizes
    questions = (Path(__file__).resolve().parents[2] / 'docs/questions.md').read_text(encoding='utf-8')
    assert f'At most {ALL_TOOLS_SIZE:,} characters together' in questions


def test_a_listing_that_shows_only_the_opening_still_says_what_each_tool_is_for():
    """An agent that sees one cut line per tool picks by these words, so each must come before the cut."""
    listed = {tool.name: tool.description[:LISTED_CHARS] for tool in _served_tools()}
    for name, words in {
        'recall': ('Search', 'memory', 'documents', 'decisions'),
        'remember': ('Save', 'fact', 'decision', 'preference', 'insight', 'memory'),
        'browse': ('List', 'memories', 'file passages', 'exact match'),
        'fetch_stats': ('Count', 'memories', 'file passages', 'exact match'),
    }.items():
        assert [word for word in words if word not in listed[name]] == [], (name, listed[name])


def test_descriptions_leave_refusals_to_the_refusal_itself():
    """Every refusal carries its own next step, so a description that lists codes repeats it before anything failed."""
    from daecore.server.refusals import failure_codes

    for tool in _served_tools():
        if tool.name != 'update_citations':
            named = set(re.findall(r'`([a-z_]+)`', tool.description))
            assert named.isdisjoint(failure_codes()) and 'Refusals:' not in tool.description, tool.name


def test_descriptions_that_list_citation_problems_name_every_one():
    """A citation problem a reply can flag but no description names leaves the agent guessing at its repair."""
    from daecore.link_contract import SUPPORT_PRIORITY

    tools = {tool.name: tool for tool in _served_tools()}
    for name in ('recall', 'health', 'update_citations'):
        assert [status for status in SUPPORT_PRIORITY if f'`{status}`' not in tools[name].description] == [], name


def test_every_argument_that_takes_memory_text_says_how_to_name_work():
    tools = {tool.name: tool for tool in _served_tools()}

    for name, argument in (('remember', 'content'), ('correct_memory', 'new_content'),
                           ('annotate_memory', 'content')):
        assert tools[name].input_schema['properties'][argument]['description'].endswith(WORK_NAMING), name


def test_a_corrected_memory_is_written_by_the_same_guidance_as_a_new_one():
    """A correction takes the place of what recall shows, so weaker guidance there would undo the first writing."""
    schemas = {tool.name: tool.input_schema['properties'] for tool in _served_tools()}
    assert schemas['remember']['content']['description'] == MEMORY_WRITING
    assert schemas['correct_memory']['new_content']['description'].endswith(MEMORY_WRITING)


def test_recall_says_a_weak_match_can_still_hold_the_answer():
    """Requests about everyday life are nearly always marked low confidence, even when the answer ranks first."""
    description = next(tool.description for tool in _served_tools() if tool.name == 'recall')
    assert 'They can still hold the answer: read them before you call a fact missing.' in description


def test_short_texts_state_a_target_below_the_limit_they_are_refused_past():
    """Models that aim for the limit itself pass it by a few characters, and the write is refused."""
    from daecore.memory.records.contracts import ANNOTATION_CONTENT_MAX, CORRECTION_REASON_MAX

    schemas = {tool.name: tool.input_schema['properties'] for tool in _served_tools()}
    for text, limit in (
            (schemas['annotate_memory']['content'], ANNOTATION_CONTENT_MAX),
            (schemas['correct_memory']['correction_reason'], CORRECTION_REASON_MAX),
            (schemas['remember']['readopt']['properties']['correction_reason'], CORRECTION_REASON_MAX)):
        target, most = map(int, re.search(r'Aim for (\d+) characters; (\d+) is the most', text['description']).groups())
        assert target < most == limit


def test_every_argument_is_described_within_the_complete_schema_budget():
    for tool in _served_tools():
        schema = tool.input_schema
        for argument, spec in schema['properties'].items():
            assert spec.get('description'), (tool.name, argument)
        assert _schema_bytes(tool) <= CODEX_SCHEMA_BYTES, (tool.name, _schema_bytes(tool))


def test_remember_distinguishes_applicability_dates_from_its_write_time():
    tool = next(tool for tool in _served_tools() if tool.name == 'remember')
    description = tool.input_schema['properties']['content']['description'].lower()
    assert 'future' in description and 'write time' in description
    assert 'only when the decision predates' not in description


def test_fetch_stats_states_the_state_default_an_agent_needs_without_browse():
    """An agent can load fetch_stats alone, so its description must say what an omitted state counts."""
    tool = next(tool for tool in _served_tools() if tool.name == 'fetch_stats')
    description = ' '.join(tool.description.split())
    assert '`state` is `current` unless given' in description and 'only under `retired` or `all`' in description


def test_every_workspaces_argument_offers_the_same_choices():
    """One shared definition serves each tool's `workspaces`, so a choice means the same everywhere."""
    holders = {tool.name: tool.input_schema['properties']['workspaces']
               for tool in _served_tools() if 'workspaces' in tool.input_schema['properties']}
    assert set(holders) == {'browse', 'explore_link', 'fetch_stats', 'inspect', 'recall', 'recent_context'}
    choices = {json.dumps(spec['anyOf'], sort_keys=True) for spec in holders.values()}
    assert len(choices) == 1 and {'type': 'null'} not in holders['recall']['anyOf']


def test_a_null_workspace_choice_arrives_as_the_requests_own_workspace():
    from mcp.client import Client
    from mcp.server.mcpserver import MCPServer

    app = MCPServer('workspaces-probe')
    received = []

    @app.tool()
    def probe(workspaces: Workspaces = 'current') -> dict:
        received.append(workspaces)
        return {}

    async def call_each():
        async with Client(app, read_timeout_seconds=5) as client:
            for choice in (None, 'current', 'all', ['docs']):
                assert not (await client.call_tool('probe', {'workspaces': choice})).is_error, choice

    asyncio.run(call_each())
    assert received == ['current', 'current', 'all', ['docs']]


# Where a null means something of its own: nothing names the writing model, or a
# filter matches unknown attribution.
MEANINGFUL_NULLS = {
    *((tool, 'query.where.returned_by_recall.client') for tool in ('browse', 'fetch_stats')),
    *((tool, 'model') for tool in ('annotate_memory', 'correct_memory', 'remember', 'revert_correction',
                                    'update_citations')),
    *((tool, f'query.where.{holder}.{field}') for tool in ('browse', 'fetch_stats')
      for holder in ('created_by', 'contributed_by') for field in ('client', 'model')),
}


def _nullable_arguments(schema: dict, path: tuple[str, ...] = ()):
    """The dotted path of every argument, at any depth, whose served schema offers null."""
    for name, spec in schema.get('properties', {}).items():
        here = (*path, name)
        branches = spec.get('anyOf', [spec])
        if {'type': 'null'} in branches or 'null' in spec.get('type', ()):
            yield '.'.join(here)
        for branch in branches:
            yield from _nullable_arguments(branch, here)
            if isinstance(branch.get('items'), dict):
                yield from _nullable_arguments(branch['items'], here)


def _served_marks(schema) -> set[str]:
    """The internal schema marks left anywhere in ``schema``."""
    if isinstance(schema, list):
        return set().union(*map(_served_marks, schema))
    if not isinstance(schema, dict):
        return set()
    return (schema.keys() & KEEP_NULL.keys()).union(*map(_served_marks, schema.values()))


def test_null_is_offered_only_where_it_means_something():
    assert _served_marks({'properties': {'model': {'items': [{'type': 'null', **KEEP_NULL}]}}}) == set(KEEP_NULL)
    offered = set()
    for tool in _served_tools():
        assert not _served_marks(tool.input_schema), tool.name
        offered |= {(tool.name, path) for path in _nullable_arguments(tool.input_schema)}
    assert offered == MEANINGFUL_NULLS


def test_only_arguments_without_a_default_are_required():
    application = create_application()
    functions = {tool.name: tool.fn for tool in application._tool_manager.list_tools()}
    for tool in asyncio.run(application.list_tools()):
        parameters = inspect.signature(functions[tool.name]).parameters
        required = {name for name in tool.input_schema['properties']
                    if parameters[name].default is inspect.Parameter.empty}
        assert set(tool.input_schema.get('required', ())) == required, tool.name


def test_annotations_tell_a_host_which_tools_change_memory():
    reads = {'browse', 'explore_link', 'fetch_stats', 'health', 'inspect', 'recall', 'recent_context'}
    # Every change tool but remember can retire or rewrite what is stored.
    destructive = {'annotate_memory', 'correct_memory', 'revert_correction', 'update_citations'}
    for tool in _served_tools():
        hints = tool.annotations
        assert hints is not None and hints.open_world_hint is False, tool.name
        assert hints.read_only_hint is (tool.name in reads), tool.name
        if tool.name not in reads:
            assert (hints.destructive_hint, hints.idempotent_hint) == (tool.name in destructive, False), tool.name


def test_the_search_page_names_the_filters_each_way_of_searching_has():
    from daecore.cli.parser.builder import build_parser
    from daecore.cli.parser.surface import command_routes

    page = (Path(__file__).resolve().parents[2] / 'docs/architecture/search.md').read_text(encoding='utf-8')
    section = page.partition('\n## Narrow a search\n')[2].partition('\n## ')[0]
    rows = [[re.findall(r'`([^`]+)`', cell) for cell in line.strip('|').split('|')[1:]]
            for line in section.splitlines() if line.startswith('| ')][1:]
    assert len(rows) == 8
    tools = {tool.name: tool.input_schema['properties'] for tool in _served_tools()}
    recall, browse = set(tools['recall']), {*tools['browse'], *tools['browse']['query']['properties']['where']['properties']}
    command = next(route.parser for route in command_routes(build_parser()) if route.path == ('search',)).format_help()
    for recalled, browsed, searched in rows:
        assert set(recalled) <= recall and set(browsed) <= browse
        assert all(re.search(rf'(?<![\w-]){re.escape(option)}(?![\w-])', command) for option in searched)
        # A filter the page denies recall must be one it does not take.
        assert recalled or not set(browsed) & recall
    assert not re.search(r'--(from|to|since|date|recorded)', command)
