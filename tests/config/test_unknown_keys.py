"""Unknown settings are reported and ignored; a near-miss of a real key fails.

A key this release does not read must never stop Daecore from starting,
because a later release may retire any setting. A misspelt key must never be
silently ignored either, because it would leave the setting it was meant to
change at its default. These tests pin both halves against the keys each
table accepts and the keys earlier releases accepted.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from daecore.config import (
    GLOBAL_TABLE_NAMES,
    PARSER_OPTION_KEYS,
    SOURCE_KEYS,
    AuthorityConfigError,
    parse_authority_document,
)

# How to place a key inside each table of the settings file.
_TABLES = {
    '': 'schema_version = 2\n{line}\n',
    'ignore': 'schema_version = 2\n[ignore]\n{line}\n',
    'index': 'schema_version = 2\n[index]\n{line}\n',
    'live_reindex': 'schema_version = 2\n[live_reindex]\n{line}\n',
    'daemon': 'schema_version = 2\n[daemon]\n{line}\n',
    'posture': 'schema_version = 2\n[posture]\n{line}\n',
    'mcp': 'schema_version = 2\n[mcp]\n{line}\n',
    'memory': 'schema_version = 2\n[memory]\n{line}\n',
    'maintenance': 'schema_version = 2\n[maintenance]\n{line}\n',
    'setup': 'schema_version = 2\n[setup]\n{line}\n',
    'setup.daemon': 'schema_version = 2\n[setup.daemon]\n{line}\n',
    'setup.codex': 'schema_version = 2\n[setup.codex]\n{line}\n',
    'workspace."ws-a"': 'schema_version = 2\n[workspace."ws-a"]\n{line}\n',
    'workspace."ws-a".ignore': 'schema_version = 2\n[workspace."ws-a".ignore]\n{line}\n',
    'workspace."ws-a".discovery': 'schema_version = 2\n[workspace."ws-a".discovery]\n{line}\n',
    'workspace."ws-a".archive': 'schema_version = 2\n[workspace."ws-a".archive]\n{line}\n',
    'workspace."ws-a".sources[0]': (
        'schema_version = 2\n[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\n{line}\n'
    ),
    'workspace."ws-a".sources[0].parser_options': (
        'schema_version = 2\n[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\n'
        '[workspace."ws-a".sources.parser_options]\n{line}\n'
    ),
}

# Every key each table accepts in this release.
CURRENT = {
    '': ('schema_version', 'workspace', 'ignore', 'index', 'live_reindex', 'daemon',
         'posture', 'mcp', 'memory', 'maintenance', 'setup'),
    'ignore': ('patterns',),
    'index': ('path',),
    'live_reindex': ('quiet_window_ms', 'max_wait_ms'),
    'daemon': ('keep_running',),
    'posture': ('trusted_principals',),
    'mcp': ('rate_limit_per_min', 'tool_timeout_sec'),
    'memory': ('similar_memory_hints', 'similar_memory_threshold'),
    'maintenance': ('artifact_prune_enabled',),
    'setup': ('daemon', 'codex'),
    'setup.daemon': ('port',),
    'setup.codex': ('approval_mode',),
    'workspace."ws-a"': ('sources', 'ignore', 'discovery', 'archive'),
    'workspace."ws-a".ignore': ('patterns',),
    'workspace."ws-a".discovery': ('cascade',),
    'workspace."ws-a".archive': ('sealed_globs', 'live_globs'),
    'workspace."ws-a".sources[0]': ('name', 'path', 'path_glob', 'glob', 'recursive',
                                    'parser_options', 'exclude_globs', 'sealed',
                                    'sealed_globs'),
    'workspace."ws-a".sources[0].parser_options': (
        'chunking', 'csv_rows_per_chunk', 'date_field', 'date_from_filename',
        'doc_title_from_first_h1', 'labels', 'lead_field', 'title_field', 'title_from_filename',
    ),
}

# Keys an earlier release accepted. An installation upgraded with one still in
# its file must keep starting, so none may read as a near-miss of a key above.
RETIRED = {
    '': ('fusion', 'recall', 'embedder', 'reranker', 'induce', 'graph', 'overrides',
         'roots', 'security', 'scope', 'update', 'sources', 'salience', 'retrieval'),
    'live_reindex': ('enabled',),
    'daemon': ('idle_timeout_sec',),
    'memory': ('near_dup_dedup', 'near_dup_threshold'),
    'maintenance': ('decay_enabled', 'synthesis_enabled', 'interval_sec'),
    'setup.daemon': ('bind_host',),
    'workspace."ws-a".sources[0]': ('purpose', 'examples', 'embedding_eligible', 'parser',
                                    'reconstitute', 'origin', 'origin_subtype'),
}


def _parse(table: str, line: str):
    return parse_authority_document(_TABLES[table].format(line=line).encode(), source=None)


def _slips(key: str) -> set[str]:
    """One-character deletions, transpositions, substitutions and insertions."""
    slips = set()
    for i in range(len(key)):
        slips.add(key[:i] + key[i + 1:])
        slips.add(key[:i] + ('q' if key[i] != 'q' else 'z') + key[i + 1:])
        slips.add(key[:i] + 'q' + key[i:])
        if i + 1 < len(key):
            slips.add(key[:i] + key[i + 1] + key[i] + key[i + 2:])
    return slips


def test_every_current_key_is_accepted_where_these_tests_place_it() -> None:
    assert set(CURRENT) == set(_TABLES)
    # Where the package publishes a table's keys, the list above must match it.
    assert set(CURRENT['']) == {'schema_version', 'workspace', 'ignore', *GLOBAL_TABLE_NAMES}
    assert set(CURRENT['workspace."ws-a".sources[0]']) == SOURCE_KEYS
    assert set(CURRENT['workspace."ws-a".sources[0].parser_options']) == PARSER_OPTION_KEYS
    sample = parse_authority_document(b'''\
schema_version = 2
[ignore]
patterns = []
[index]
path = "index.db"
[live_reindex]
quiet_window_ms = 1
max_wait_ms = 1
[daemon]
keep_running = false
[posture]
trusted_principals = []
[mcp]
rate_limit_per_min = 60
tool_timeout_sec = 30
[memory]
similar_memory_hints = true
similar_memory_threshold = 0.9
[maintenance]
artifact_prune_enabled = true
[setup.daemon]
port = 7424
[setup.codex]
approval_mode = "approve"
[workspace."ws-a".ignore]
patterns = []
[workspace."ws-a".discovery]
cascade = true
[workspace."ws-a".archive]
sealed_globs = []
live_globs = []
[[workspace."ws-a".sources]]
name = "docs"
path = "docs"
glob = "*.md"
recursive = true
exclude_globs = []
sealed = false
sealed_globs = []
[workspace."ws-a".sources.parser_options]
chunking = "paragraph"
csv_rows_per_chunk = 10
date_field = "date"
date_from_filename = true
doc_title_from_first_h1 = true
labels = []
lead_field = "summary"
title_field = "title"
title_from_filename = true
[[workspace."ws-a".sources]]
name = "notes"
path_glob = "notes/*.md"
''', source=None)
    assert sample.unknown_keys == ()


@pytest.mark.parametrize(('table', 'key'), [
    (table, key) for table, keys in RETIRED.items() for key in keys
])
def test_a_retired_key_is_ignored_and_reported_by_its_full_path(table: str, key: str) -> None:
    doc = _parse(table, f'{key} = 1')

    path = f'{table}.{key}' if table else key
    assert doc.unknown_keys == (path,)


def test_the_parsers_read_exactly_the_parser_options_a_source_accepts() -> None:
    parsers = Path(__file__).resolve().parents[2] / 'src' / 'daecore' / 'parsers'
    read = {
        name
        for path in parsers.glob('*.py')
        for name in re.findall(r"options\.get\(\s*['\"](\w+)['\"]", path.read_text(encoding='utf-8'))
    }

    assert read == PARSER_OPTION_KEYS


def test_mcp_is_the_one_key_too_short_for_the_near_miss_rule() -> None:
    # A slip in a three-letter key, such as [mpc], is only reported, never
    # refused; [mcp] leaves the settings file with the rate-limit work.
    assert [key for keys in CURRENT.values() for key in keys if len(key) < 4] == ['mcp']


@pytest.mark.parametrize(('table', 'key'), [
    (table, key) for table, keys in CURRENT.items() for key in keys if len(key) >= 4
])
def test_a_one_character_slip_in_a_real_key_names_the_key_it_resembles(
    table: str, key: str,
) -> None:
    for slip in sorted(_slips(key) - set(CURRENT[table])):
        with pytest.raises(AuthorityConfigError, match='did you mean') as error:
            _parse(table, f'{slip} = 1')
        guess = str(error.value).rsplit('did you mean ', 1)[1].rstrip('?')
        assert guess.removeprefix(f'{table}.') in CURRENT[table], slip


@pytest.mark.parametrize('key', ['Port', 'PORT', 'port '])
def test_a_case_or_spacing_variant_of_a_real_key_is_a_near_miss(key: str) -> None:
    with pytest.raises(AuthorityConfigError, match=r'did you mean setup\.daemon\.port\?'):
        _parse('setup.daemon', f'{json.dumps(key)} = 7424')


def test_ignored_keys_never_reach_the_settings_daecore_reads() -> None:
    doc = parse_authority_document(b'''\
schema_version = 2
[old_table]
value = 1
[setup.daemon]
port = 7425
bind_host = "0.0.0.0"
[[workspace."ws-a".sources]]
name = "docs"
path = "docs"
purpose = "answers setup questions"
[workspace."ws-a".sources.parser_options]
labels = ["TRAP"]
old_option = true
''', source=None)

    assert doc.unknown_keys == (
        'old_table',
        'setup.daemon.bind_host',
        'workspace."ws-a".sources[0].parser_options.old_option',
        'workspace."ws-a".sources[0].purpose',
    )
    assert 'old_table' not in doc.raw
    assert doc.raw['setup']['daemon'] == {'port': 7425}
    [source] = doc.stanzas['ws-a'].sources
    assert (source.name, source.parser_options) == ('docs', {'labels': ['TRAP']})


def test_an_unknown_key_with_control_characters_or_great_length_is_shown_safely() -> None:
    doc = parse_authority_document(
        ('schema_version = 2\n"bell\\u0007key" = 1\n' + json.dumps('x' * 500) + ' = 1\n'
         f'[workspace.ws-{"a" * 500}]\nold_table = 1\n').encode(),
        source=None,
    )

    bell, long_stanza, long_key = doc.unknown_keys
    assert bell == '"bell\\u0007key"'
    # A long path keeps its table and its key and fits a Doctor detail.
    assert long_stanza.startswith('workspace."ws-aaa') and long_stanza.endswith('aaa".old_table')
    assert long_key.startswith('xxx') and '...' in long_key
    assert all(len(key) <= 200 and all(ord(char) >= 32 for char in key) for key in doc.unknown_keys)
