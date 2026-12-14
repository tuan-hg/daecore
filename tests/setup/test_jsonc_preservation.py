"""Host settings edits preserve user comments, values and spelling."""
import itertools
import re

import pytest

from daecore.setup.merge import jsonc


def test_replacing_launch_arguments_keeps_the_surrounding_indent_and_comments():
    source = '{\n  // keep\n  "server": {\n    "args": [\n      "relay.py"\n    ]\n  }\n}\n'
    wanted = jsonc.loads(source)
    wanted['server']['args'] = ['-I', '-c', 'loader', 'relay.py']
    refreshed = jsonc.rewrite(source, wanted)
    assert refreshed == source.replace('"relay.py"', '"-I",\n      "-c",\n      "loader",\n      "relay.py"')
    assert jsonc.rewrite(refreshed, jsonc.loads(source)) == source


def test_jsonc_edits_keep_unrelated_text_and_comments():
    source = '{\n // model preference\n "model" : "example/model",\n "mcp": { /* other server */ "other": {"command": ["keep"]}, },\n}\n'
    wanted = jsonc.loads(source)
    wanted['mcp']['daecore'] = {'command': ['python', 'relay.py']}
    actual = jsonc.rewrite(source, wanted)
    assert ' // model preference\n "model" : "example/model",' in actual
    assert '/* other server */ "other": {"command": ["keep"]},' in actual
    assert jsonc.loads(actual) == wanted
    assert jsonc.rewrite(actual, wanted) == actual


@pytest.mark.parametrize('source', ['{"a":1,"b":2}', '{"a":1,"b":2,}', '{/* note */}', '\ufeff{}'])
def test_object_removal_and_insertion_keep_valid_punctuation(source):
    for keys in itertools.chain.from_iterable(itertools.combinations(('a', 'b'), n) for n in range(3)):
        wanted = {key: index for index, key in enumerate(keys)}
        wanted['new'] = [True, None, 'escaped\\"//']
        assert jsonc.loads(jsonc.rewrite(source, wanted)) == wanted


@pytest.mark.parametrize('source', [
    '{\n  // keep\n  "servers": {\n    "mine": {"command": "a"}\n  }\n}\n',
    '{\n  "servers": {\n    "mine": 1 // about mine\n  },\n  "theme": "dark"\n}\n',
    '{\r\n  "servers": {\r\n    "mine": 1\r\n  }\r\n}\r\n',
])
def test_adding_then_removing_keys_restores_a_multiline_document_byte_for_byte(source):
    wanted = jsonc.loads(source)
    wanted['servers']['daecore'] = {'command': 'relay', 'args': ['x']}
    wanted['_stamp'] = 'abc'
    added = jsonc.rewrite(source, wanted)
    assert not re.search(r'^[ \t]*\r?$\n', added, re.MULTILINE), 'setup left a blank line'
    assert jsonc.rewrite(added, jsonc.loads(source)) == source


@pytest.mark.parametrize('source,wanted,expected', [
    ('{\n  "a": 1, // about a\n  "b": 2\n}', {'a': 1}, '{\n  "a": 1 // about a\n}'),
    ('{\n  "a": 1, // about a\n  "b": 2 }', {'a': 1}, '{\n  "a": 1 // about a\n   }'),
    ('{\n  "a": 1,\n  "b": 2, // about b\n  "c": 3\n}', {'a': 1, 'c': 3},
     '{\n  "a": 1,\n   // about b\n  "c": 3\n}'),
])
def test_removal_never_joins_a_comment_to_the_text_after_it(source, wanted, expected):
    assert jsonc.rewrite(source, wanted) == expected


def test_instruction_list_preserves_comments_when_appended_and_removed():
    source = '{"instructions": ["keep.md", /* reason */ "second.md", "owned.md"]}'
    added = jsonc.rewrite(source, {'instructions': ['keep.md', 'second.md', 'owned.md', 'new.md']})
    removed = jsonc.rewrite(added, {'instructions': ['keep.md', 'second.md', 'new.md']})
    assert '"keep.md", /* reason */ "second.md"' in removed
    assert jsonc.loads(removed)['instructions'] == ['keep.md', 'second.md', 'new.md']


@pytest.mark.parametrize('source', ['{"a":1,"a":2}', '{/*', '{"a":}', '[1,,2]', '{} extra', '{"a": NaN}', '{"a":Infinity}'])
def test_invalid_or_ambiguous_documents_are_refused(source):
    with pytest.raises(ValueError):
        jsonc.loads(source)


def test_comment_like_strings_are_data():
    source = '{"path":"https://example.test/*literal*/", "text":"\\\"//"}'
    value = jsonc.loads(source)
    assert jsonc.rewrite(source, value) == source
    value['new'] = 'yes'
    assert 'https://example.test/*literal*/' in jsonc.rewrite(source, value)


@pytest.mark.parametrize('source,wanted', [
    ('1', True), ('false', 0),
    ('{"mcp":{"daecore":{"enabled":1}}}', {'mcp': {'daecore': {'enabled': True}}}),
    ('[1,false]', [True, 0]),
])
def test_rewrite_repairs_boolean_number_type_changes(source, wanted):
    import json

    actual = jsonc.loads(jsonc.rewrite(source, wanted))
    assert json.dumps(actual, sort_keys=True) == json.dumps(wanted, sort_keys=True)
