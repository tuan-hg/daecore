"""The examples in the MCP reference show what Daecore returns: each is part of a recording that still fits the tool."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location('mcp_examples', ROOT / 'scripts/mcp_examples.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXAMPLES = _load()
SHOWN = sorted(EXAMPLES.EXAMPLES)


@pytest.fixture(scope='module')
def contracts():
    import asyncio

    from daecore.server.application import create_application
    from daecore.server.result_catalog import result_catalog

    application = create_application()
    functions = {tool.name: tool.fn for tool in application._tool_manager.list_tools()}
    inputs = {tool.name: tool.input_schema for tool in asyncio.run(application.list_tools())}
    return inputs, result_catalog(functions, include_schemas=True)['tools']


def _part_of(shown, recorded) -> bool:
    if isinstance(shown, dict):
        return isinstance(recorded, dict) and all(key in recorded and _part_of(value, recorded[key])
                                                  for key, value in shown.items())
    if isinstance(shown, list):
        # Items keep their order; those between them can be left out.
        rest = iter(recorded)
        return all(any(_part_of(value, other) for other in rest) for value in shown)
    if isinstance(shown, str) and shown.endswith(' …'):
        return recorded.startswith(shown[:-2])
    return shown == recorded


@pytest.mark.parametrize('tool', SHOWN)
def test_an_excerpt_is_part_of_its_recording(tool):
    example = EXAMPLES.EXAMPLES[tool]
    recording = EXAMPLES.recording(example.capture)
    assert recording['tool'] == tool
    shown = json.loads(re.sub(r'^\s*// \d+ more \w+$', '', EXAMPLES.excerpt(example), flags=re.MULTILINE))
    assert _part_of(shown, recording['reply'])


@pytest.mark.parametrize('tool', SHOWN)
def test_the_words_around_an_excerpt_still_match_it(tool):
    """The texts are written by hand, so a new recording with another story must not keep the old ones."""
    example = EXAMPLES.EXAMPLES[tool]
    shown = EXAMPLES.excerpt(example)
    assert example.relies_on and [fact for fact in example.relies_on if fact not in shown] == []


@pytest.mark.parametrize('tool', SHOWN)
def test_a_recording_still_fits_the_tool(tool, contracts):
    """A renamed argument or reply field makes the recording, and so the reference, out of date."""
    import jsonschema

    inputs, results = contracts
    recording = EXAMPLES.recording(EXAMPLES.EXAMPLES[tool].capture)
    jsonschema.validate(recording['arguments'], inputs[tool])
    jsonschema.validate(recording['reply'], results[tool]['schema'])


def test_the_explained_reply_is_quoted_from_its_recording():
    """The page about tool replies explains one recall reply by hand, in the order of the recording."""
    page = (ROOT / 'docs/reference/mcp-results.md').read_text(encoding='utf-8')
    section = page.split('### One reply, part by part')[1].split('\n##')[0]
    quoted = re.findall(r'^\| `(.+?)` \|', section, flags=re.MULTILINE)
    recording = EXAMPLES.recording('session-search')
    assert recording['arguments']['query'] in ' '.join(section.split())
    rest = json.dumps(recording['reply'], ensure_ascii=False)
    assert quoted
    for piece in (piece for row in quoted for piece in row.split('…') if piece):
        before, found, rest = rest.partition(piece)
        assert found == piece


def test_every_tool_has_an_example():
    assert set(SHOWN) == set(PUBLIC_MCP_TOOL_NAMES)


def test_the_check_notices_a_reply_that_was_never_recorded():
    recorded = {'outcome': 'served', 'items': [{'id': 'a'}, {'id': 'b'}]}
    assert _part_of({'items': [{'id': 'b'}]}, recorded)
    assert not _part_of({'items': [{'id': 'c'}]}, recorded)
    assert not _part_of({'items': [{'id': 'b'}, {'id': 'a'}]}, recorded)
    assert not _part_of({'outcome': 'refused'}, recorded)
