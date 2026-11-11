"""YAML host settings edits change only the lines of the entries they change."""
import pytest
import yaml

from daecore.setup.merge import yaml_text

ENTRY = {
    '_daecore_owned': 'hermes.mcp.daecore@1',
    'command': 'C:/python/pythonw.exe',
    'args': ['C:/relay/relay.py'],
    'env': {'DAECORE_DAEMON_PORT': '17424', 'MODE': 'off'},
    'connect_timeout': 60,
}
STAMP = {'version': '1e3', 'hash_basis': 2}

# Shapes a whole-document rewrite alters: whitespace-only lines, explicit
# nulls and a commented-out example of the very key setup adds.
SEEDED = (
    '# Hermes configuration\n'
    'model:\n'
    '  default: "example/model"\n'
    '  \n'
    '  context_length: null\n'
    'max_concurrent_sessions: null\n'
    '\n'
    '# mcp_servers:\n'
    '#   time:\n'
    '#     command: uvx\n'
)


def _with_daecore(text):
    wanted = yaml_text.loads(text)
    wanted['mcp_servers'] = {**(wanted.get('mcp_servers') or {}), 'daecore': ENTRY}
    wanted['_daecore_setup'] = STAMP
    return wanted


def _without_daecore(text, wanted):
    servers = {name: value for name, value in wanted['mcp_servers'].items() if name != 'daecore'}
    original = yaml_text.loads(text)
    return {**{key: value for key, value in wanted.items() if key not in ('mcp_servers', '_daecore_setup')},
            **({'mcp_servers': servers} if servers or 'mcp_servers' in original else {})}


@pytest.mark.parametrize('source', [
    SEEDED,
    'model: x\nmcp_servers:\n  other:\n    command: y\n    args: [a, b]\n\n# next section\ndisplay:\n  compact: off\n',
    'mcp_servers:\n    other:\n        command: y\n',
    'items:\n- a\n- b\nmcp_servers:\n  other:\n    command: y\nlast: 1\n',
    'model: x\r\nmcp_servers:\r\n  other:\r\n    command: y\r\n',
    'model: x\r\nlast: y\n',
    'model: x',
    '\ufeffmodel: x\n',
    '# just a note\n',
    '',
])
def test_adding_then_removing_an_entry_restores_the_document_byte_for_byte(source):
    wanted = _with_daecore(source)
    added = yaml_text.rewrite(source, wanted)
    assert yaml_text.loads(added) == wanted
    assert yaml_text.rewrite(added, wanted) == added
    assert yaml_text.rewrite(added, _without_daecore(source, wanted)) == source


def test_an_added_entry_leaves_every_other_line_as_written():
    added = yaml_text.rewrite(SEEDED, _with_daecore(SEEDED))
    assert added.startswith(SEEDED)
    assert added[len(SEEDED):].startswith('mcp_servers:\n  daecore:\n    _daecore_owned: "hermes.mcp.daecore@1"\n')


def test_an_entry_joins_its_siblings_above_the_comments_that_follow_them():
    source = 'mcp_servers:\n  other:\n    command: y  # mine\n\n# next section\ndisplay:\n  compact: off\n'
    added = yaml_text.rewrite(source, _with_daecore(source))
    head, tail = added.split('  daecore:\n')
    assert head == 'mcp_servers:\n  other:\n    command: y  # mine\n'
    assert '\n\n# next section\ndisplay:\n  compact: off\n' in tail


def test_a_changed_entry_replaces_only_its_own_lines():
    source = 'mcp_servers:\n  other:\n    command: y\n'
    wanted = _with_daecore(source)
    added = yaml_text.rewrite(source, wanted)
    wanted['mcp_servers']['daecore'] = {**ENTRY, 'connect_timeout': 90}
    wanted['_daecore_setup'] = {**STAMP, 'hash_basis': 3}
    changed = yaml_text.rewrite(added, wanted)
    assert [(old, new) for old, new in zip(added.splitlines(), changed.splitlines(), strict=True) if old != new] == [
        ('    connect_timeout: 60', '    connect_timeout: 90'), ('  hash_basis: 2', '  hash_basis: 3'),
    ]


def test_written_text_stays_text_for_a_yaml_1_1_reader():
    added = yaml_text.rewrite(SEEDED, _with_daecore(SEEDED))
    read = yaml.safe_load(added)
    assert read['mcp_servers']['daecore']['env'] == {'DAECORE_DAEMON_PORT': '17424', 'MODE': 'off'}
    assert read['_daecore_setup']['version'] == '1e3'


@pytest.mark.parametrize('source', [
    '{model: x}\n',
    '  model: x\n  other: y\n',
])
def test_a_document_whose_keys_do_not_start_their_lines_is_refused(source):
    with pytest.raises(ValueError, match='without reformatting'):
        yaml_text.rewrite(source, _with_daecore(source))


@pytest.mark.parametrize('source', [
    'mcp_servers: {other: {command: custom}}\nmodel: x\n',
    'mcp_servers: {}  # my servers\nmodel: x\n',
    'mcp_servers:  # my servers\nmodel: x\n',
])
def test_a_table_that_would_have_to_be_respelled_is_refused(source):
    # Adding to an inline table means writing the user's own entries or comment again.
    with pytest.raises(ValueError, match='without reformatting'):
        yaml_text.rewrite(source, _with_daecore(source))


@pytest.mark.parametrize('source', ['mcp_servers: {}\nmodel: x\n', 'mcp_servers:\nmodel: x\n'])
def test_an_empty_table_takes_an_entry_in_place(source):
    added = yaml_text.rewrite(source, _with_daecore(source))
    assert added.startswith('mcp_servers:\n  daecore:\n') and '\nmodel: x\n' in added


def test_a_document_that_refers_to_itself_is_refused_not_a_crash():
    # The second reader builds a real cycle here; comparing it must not overflow the stack.
    source = 'loop: &again [*again]\nmodel: x\n'
    with pytest.raises(ValueError, match='without reformatting'):
        yaml_text.rewrite(source, _with_daecore(source))


def test_a_placement_that_would_cut_a_neighbour_short_is_refused():
    # The neighbour's text block ends in a line that reads as a comment, so
    # the new entry would land inside the block and shorten it.
    source = 'mcp_servers:\n  other:\n    note: |\n      kept text\n      # still text\nmodel: x\n'
    with pytest.raises(ValueError, match='without reformatting'):
        yaml_text.rewrite(source, _with_daecore(source))


@pytest.mark.parametrize('source,problem', [
    ('model: x\nmodel: y\n', 'line 2'),
    ('a: 1\n---\nb: 2\n', 'document'),
    ('a: [1, 2\n', 'line'),
])
def test_text_that_is_not_one_yaml_document_names_the_problem(source, problem):
    with pytest.raises(ValueError, match=problem):
        yaml_text.loads(source)
