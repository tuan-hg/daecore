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


def test_the_tools_without_an_example_are_known():
    """Demo1 records no call of these yet; adding one moves it out of this list."""
    assert set(PUBLIC_MCP_TOOL_NAMES) - set(SHOWN) == {
        'annotate_memory', 'browse', 'health', 'revert_correction', 'update_citations'}


def test_the_check_notices_a_reply_that_was_never_recorded():
    recorded = {'outcome': 'served', 'items': [{'id': 'a'}, {'id': 'b'}]}
    assert _part_of({'items': [{'id': 'b'}]}, recorded)
    assert not _part_of({'items': [{'id': 'c'}]}, recorded)
    assert not _part_of({'items': [{'id': 'b'}, {'id': 'a'}]}, recorded)
    assert not _part_of({'outcome': 'refused'}, recorded)
