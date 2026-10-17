"""The published source parser keeps field errors and their precedence."""
from __future__ import annotations

import pytest

from daecore.config import ConfigError, parse_sources


@pytest.mark.parametrize(('sources', 'message'), [
    ({}, 'daecore.toml: [[sources]] must be an array of tables'),
    ([None], 'sources[0] must be a table'),
    ([{'path': 'docs'}], "sources[0]: missing required field 'name'"),
    ([{'name': 'docs'}], "sources[0]: must declare either 'path' or 'path_glob'"),
    ([{'name': 'docs', 'path': 'docs', 'path_glob': '*.md'}],
     "sources[0]: declare 'path' or 'path_glob', not both"),
    ([{'name': 'docs', 'path': 'docs'}] * 2, "sources has a duplicate name (got 'docs')"),
    ([{'name': 'docs', 'path': 'docs'}] * 2 + [{'path': 'other'}],
     "sources[2]: missing required field 'name'"),
])
def test_source_validation_errors_are_stable(sources, message):
    with pytest.raises(ConfigError) as caught:
        parse_sources(sources)
    assert str(caught.value) == message


def test_internal_provenance_is_opt_in_and_parser_options_are_copied():
    options = {'labels': ['TRAP']}
    raw = {'name': 'docs', 'path': 'docs', 'parser_options': options,
           'origin': 'discovered', 'origin_subtype': 'cascade'}
    with pytest.raises(ConfigError, match='not configurable fields'):
        parse_sources([raw])

    [source] = parse_sources([raw], allow_internal_provenance=True)

    assert (source.origin, source.origin_subtype) == ('discovered', 'cascade')
    assert source.parser == 'auto'
    assert source.parser_options == options
    assert source.parser_options is not options
