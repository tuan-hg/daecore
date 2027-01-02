"""Test that `tools.py` of the SDK matches Daecore's tools, and test the generator that writes it."""
from __future__ import annotations

import importlib.util
import inspect
import typing
from pathlib import Path

import pytest

import tests.sdk  # noqa: F401 - makes the SDK importable
from daecore.relay_support.protocol import LOOK_FIRST, RELAY_REFUSALS
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def generator():
    spec = importlib.util.spec_from_file_location('gen_python_sdk', ROOT / 'scripts/gen_python_sdk.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_file_is_what_the_tools_give(generator):
    assert generator.render().encode('utf-8') == generator.TARGET.read_bytes(), 'run python scripts/gen_python_sdk.py'


def test_every_tool_has_a_method_and_every_type_exists():
    from daecore_sdk import tools

    methods = {name: value for name, value in vars(tools.Tools).items() if not name.startswith('_')}
    assert set(methods) == set(PUBLIC_MCP_TOOL_NAMES)
    for method in methods.values():
        typing.get_type_hints(method)
    for value in vars(tools).values():
        if typing.is_typeddict(value):
            typing.get_type_hints(value)
    assert (tools.RETRY, tools.LOOK_FIRST) == (RELAY_REFUSALS['not_answered'], LOOK_FIRST)


def test_only_what_a_tool_requires_is_required():
    """``model`` has no default on purpose, so that a program has to decide whether an AI model wrote the text."""
    from daecore_sdk import tools

    given = inspect.signature(tools.Tools.remember).parameters
    assert {name for name, each in given.items() if each.default is each.empty} == {'self', 'content', 'model'}
    assert [name for name, each in given.items() if each.kind is each.KEYWORD_ONLY][0] == 'model'


def _types(generator, *uses):
    types = generator.Types()
    return types.write(list(uses)), types.lines


def _object(*required, **fields):
    return {'properties': fields, 'required': list(required), 'type': 'object'}


TEXT, NUMBER = {'type': 'string'}, {'type': 'integer'}


def test_several_forms_of_a_reply_become_one_type(generator):
    schema = {'anyOf': [_object('id', 'kind', id=TEXT, kind={'const': 'a'}), _object('id', id=NUMBER, kind=False, more=False), {'type': 'null'}]}
    kinds, lines = _types(generator, ('tool', 'Reply', schema))
    assert kinds == ['ToolReply | None']
    assert lines['ToolReply'] == "class ToolReply(TypedDict):\n    id: int | str\n    kind: NotRequired[Literal['a']]"


def test_a_key_that_python_reserves_keeps_its_name(generator):
    _, lines = _types(generator, ('tool', 'Change', _object('from', **{'from': TEXT})))
    assert lines['ToolChange'] == "ToolChange = TypedDict('ToolChange', {\n    'from': 'str',\n})"


def test_a_name_goes_to_one_type_only(generator):
    shared, other = _object('a', a=TEXT), _object('b', b=TEXT)
    kinds, _ = _types(generator, ('one', 'Place', shared), ('two', 'Place', shared))
    assert kinds == ['Place', 'Place']
    kinds, _ = _types(generator, ('one', 'Place', shared), ('two', 'Place', other), ('two', 'Spot', shared))
    assert kinds == ['OnePlace', 'TwoPlace', 'TwoSpot']
    with pytest.raises(ValueError, match='two types are named'):
        _types(generator, ('one', 'Place', {**shared, 'name': 'Same'}), ('one', 'Other', {**other, 'name': 'Same'}))


def test_a_reply_has_exactly_one_form_for_a_refusal(generator):
    good, bad = _object('id', id=TEXT), _object('error', error=TEXT)
    assert generator.replies({'anyOf': [good, bad]})['properties'] == {'id': TEXT}
    with pytest.raises(ValueError, match='exactly one error reply'):
        generator.replies({'anyOf': [good, bad, bad]})


def test_the_check_names_the_command_that_repairs_it(generator, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(generator, 'render', lambda: 'new\n')
    monkeypatch.setattr(generator, 'ROOT', tmp_path)
    monkeypatch.setattr(generator, 'TARGET', tmp_path / 'tools.py')
    assert generator.main(['--check']) == 1
    assert 'python scripts/gen_python_sdk.py' in capsys.readouterr().out
    assert generator.main([]) == 0 and generator.main(['--check']) == 0
