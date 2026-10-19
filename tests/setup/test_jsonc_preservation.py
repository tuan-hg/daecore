"""Host settings edits preserve user comments, values and spelling."""
import itertools

import pytest

from daecore.setup.merge import jsonc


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
