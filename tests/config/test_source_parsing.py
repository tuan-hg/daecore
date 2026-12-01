"""The published source parser keeps field errors and their precedence."""
from __future__ import annotations

import pytest

from daecore.config import ConfigError, parse_sources


@pytest.mark.parametrize(('sources', 'message'), [
    ({}, 'daecore.toml: [[sources]] must be an array of tables'),
    ([None], 'sources[0] must be a table'),
    ([{'path': 'docs'}], "sources[0]: missing required field 'name'"),
    ([{'name': 'docs'}], "sources[0]: missing required field 'path'"),
    ([{'name': 'docs', 'path': 'docs', 'files': []}],
     'sources[0].files must be a nonempty list of patterns (got [])'),
    ([{'name': 'docs', 'path': 'docs', 'files': ['*.md', '# note']}],
     "sources[0].files contains a non-rule; use TOML comments outside the array (got '# note')"),
    ([{'name': 'docs', 'path': 'docs'}] * 2, "sources has a duplicate name (got 'docs')"),
    ([{'name': 'docs', 'path': 'docs'}] * 2 + [{'path': 'other'}],
     "sources[2]: missing required field 'name'"),
])
def test_source_validation_errors_are_stable(sources, message):
    with pytest.raises(ConfigError) as caught:
        parse_sources(sources)
    assert str(caught.value) == message


def test_internal_provenance_is_opt_in_and_parser_options_are_copied():
    options = {'title_field': 'name'}
    raw = {'name': 'docs', 'path': 'docs', 'parser_options': options,
           'origin': 'discovered', 'origin_subtype': 'convention'}
    with pytest.raises(ConfigError, match='not configurable fields'):
        parse_sources([raw])

    [source] = parse_sources([raw], allow_internal_provenance=True)

    assert (source.origin, source.origin_subtype) == ('discovered', 'convention')
    assert source.parser == 'auto'
    assert source.parser_options == options
    assert source.parser_options is not options
