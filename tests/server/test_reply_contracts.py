"""Generated reply schemas agree with validation without interpreting opaque data."""
from copy import deepcopy
from typing import Annotated, Any, TypedDict

import pytest
from jsonschema import Draft202012Validator, ValidationError
from pydantic import Field

from daecore.server.reply_contracts import (
    public_names,
    public_schema_names,
    result_schema,
    validate_result,
)


class Entry(TypedDict):
    id: str


class Result(TypedDict):
    items: list[Entry]
    metadata: Annotated[dict[str, Any], Field(examples=[{'properties': {'text': 'User data.'}}])]


@pytest.mark.parametrize('extra', ['root', 'entry'])
def test_generated_schema_and_runtime_reject_unknown_typed_fields_but_preserve_opaque_data(extra):
    value = {'items': [{'id': 'an exact reference'}], 'metadata': {'roles': None, 'properties': {'content': 'Exact text.'}}}
    before = deepcopy(value)
    schema = Draft202012Validator(result_schema(Result))
    schema.validate(value)
    assert validate_result(value, Result, label='reply') == value == before
    invalid = deepcopy(value)
    (invalid if extra == 'root' else invalid['items'][0])['unexpected'] = 'must not disappear'
    with pytest.raises(ValueError, match='outside its declared contract'):
        validate_result(invalid, Result, label='reply')
    with pytest.raises(ValidationError):
        schema.validate(invalid)


def test_schema_generation_preserves_examples_and_does_not_expose_shared_mutable_state():
    schema = result_schema(Result)
    assert schema['properties']['metadata']['examples'] == [{'properties': {'text': 'User data.'}}]
    before = deepcopy(schema)
    schema['properties']['metadata']['examples'].clear()
    schema['additionalProperties'] = True
    assert result_schema(Result) == before


def test_public_names_rename_server_fields_and_leave_stored_data_exact():
    stored = {'by': 'user', 'roles': ['mine'], 'origin_subtype': 'kept', 'code': 'files_mentioned_uncited',
              'current': False, 'retired': True, 'file': 'literal/file', 'heading': 'literal heading'}
    reply = {'neighbors': [{'id': 'mem_1', 'closeness': 0.5}], 'notices': [{'code': 'files_mentioned_uncited'}],
             'error': {'by': 'agent'}, 'items': [{'origin': 'authored', 'origin_subtype': 'cli', 'roles': None},
                                                {'origin': 'imported', 'origin_subtype': 'codex'}],
             'metadata': deepcopy(stored)}
    assert public_names(reply, 'remember') == {
        'related_memories': [{'id': 'mem_1', 'similarity': 0.5}], 'notices': [{'code': 'files_mentioned_uncited'}],
        'error': {'action_by': 'agent'}, 'items': [{'origin': 'authored', 'client': 'cli', 'labels': None},
                                                   {'origin': 'imported', 'source_provider': 'codex'}],
        'metadata': stored}
    # A passage's own `source` survives beside how its file was discovered.
    occurrence = {'origin': 'discovered', 'origin_subtype': 'convention', 'source': 'docs'}
    assert public_names({'occurrence': occurrence}, 'inspect') == {
        'occurrence': {'origin': 'discovered', 'discovered_by': 'convention', 'source': 'docs'}}
    # Inspect's provenance section is built by the server; the stored provenance
    # and metadata inside it are not.
    section = {'origin': 'authored', 'origin_subtype': 'cli', 'provenance': deepcopy(stored), 'metadata': deepcopy(stored)}
    assert public_names({'provenance': section}, 'inspect') == {
        'provenance': {'origin': 'authored', 'client': 'cli', 'provenance': stored, 'metadata': stored}}
    assert public_names({'provenance': deepcopy(stored)}, 'recall') == {'provenance': stored}
    assert public_names({'items': [{'current': False, 'retired': True, 'file': 'guide.md', 'heading': ['Start']}],
                         'citations': {'current': 3, 'gone': 1}}) == {
        'items': [{'state': 'retired', 'source_path': 'guide.md', 'section_path': ['Start']}],
        'citations': {'current': 3, 'gone': 1},
    }


def test_a_suggested_call_keeps_its_arguments_as_its_tool_takes_them():
    # browse orders `by` a number and selects by `heading`: renaming either would suggest another query.
    arguments = {'query': {'where': {'heading': 'Guide', 'id_prefix': ['doc_']}, 'order': {'by': 'size'}}}
    reply = {'next': [{'tool': 'browse', 'arguments': deepcopy(arguments), 'reason': 'Lists it.'}],
             'error': {'by': 'agent'}}
    assert public_names(reply, 'fetch_stats') == {
        'next': [{'tool': 'browse', 'arguments': arguments, 'reason': 'Lists it.'}], 'error': {'action_by': 'agent'}}


def test_public_schema_names_publish_every_origin_detail_and_skip_stored_data():
    class Item(TypedDict, total=False):
        origin: str
        origin_subtype: str | None
        invalid_at: str
        current: bool

    class Reply(TypedDict):
        items: list[Item]
        metadata: dict[str, Any]

    schema = public_schema_names(result_schema(Reply))
    item = schema['$defs']['Item']
    assert set(item['properties']) == {'origin', 'client', 'source_provider', 'discovered_by', 'retired_at', 'state'}
    assert item['properties']['state'] == {'type': 'string', 'enum': ['current', 'retired']}
    Draft202012Validator(schema).validate({'items': [{'origin': 'discovered', 'discovered_by': None}],
                                           'metadata': {'invalid_at': 'stored'}})
