"""Generated reply schemas agree with validation without interpreting opaque data."""
from copy import deepcopy
from typing import Annotated, Any, TypedDict

import pytest
from jsonschema import Draft202012Validator, ValidationError
from pydantic import Field

from daecore.server.reply_contracts import result_schema, validate_result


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
