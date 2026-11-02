"""Visibility can expand without turning a real narrowing into absence."""
from dataclasses import replace

import pytest

from daecore.ignore_policy import PatternList
from daecore.name_coverage import NameCoverage


def scope(patterns, *, base='', case=False):
    return tuple(('', '', *rule) for rule in PatternList(patterns, base=base, ignore_case=case).matching_rules)


def coverage(patterns='', *, nested=()):
    return NameCoverage('root', 'recipe', True, (), (('', scope(patterns)), *nested), ())


@pytest.mark.parametrize(('before', 'after', 'wider'), [
    ('# comment\n*.py\n', '*.py\n# another\n', True),
    ('other/\n', '!other/\n', True),
    ('*.py\n!keep.py\n', '!keep.py\n', True),
    ('*.py\n', '*.py\n!keep.py\n', True),
    ('*.py\n!keep.py\n', '*.py\n', False),
    ('!keep.py\n*.py\n', '*.py\n!keep.py\n', True),
    ('*.py\n!keep.py\n', '!keep.py\n*.py\n', False),
    ('', 'private/\n', False),
    ('[', '', True),  # A malformed pattern never hid a file.
    ('\\!literal\n', '', True),  # An escaped exclamation is an exclusion.
])
def test_only_proved_expansions_are_comparable(before, after, wider):
    assert coverage(after).covers(coverage(before)) is wider


def test_nested_scope_removal_and_addition_keep_rule_precedence():
    old = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('*.cache', base='package'))),))
    current = coverage('*.tmp')
    assert current.covers(old)
    assert not old.covers(current)
    negated = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('!keep.tmp', base='package'))),))
    assert negated.covers(current)
    assert not current.covers(negated)


def test_scope_case_coordinate_identity_and_unreadable_files_cannot_be_erased():
    old = coverage('*.PY')
    assert not replace(old, scopes=(('', scope('*.PY', case=True)),)).covers(old)
    assert not replace(old, root_identity='other-root').covers(old)
    assert not replace(old, recipe='other-matcher').covers(old)
    assert not replace(old, discovery=False).covers(old)
    excluded = replace(old, excluded=(('code.py', 'binary'),))
    assert not excluded.covers(old)
    assert old.covers(excluded)
    changed_coordinates = replace(old, scopes=(('', tuple(('nested/', '', *rule[2:])
                                                          for rule in scope('*.PY'))),))
    assert not changed_coordinates.covers(old)


def test_declared_sources_expand_only_with_retained_selection():
    first = replace(coverage(), discovery=False, declarations=(('guide.md', False, False, ()),))
    more = replace(first, declarations=(*first.declarations, ('code', True, False, scope('*.py'))))
    assert more.covers(first) and not first.covers(more)
    folder = replace(first, declarations=(('guide.md', True, False, ()),))
    assert not folder.covers(first)


def test_coverage_roundtrip_is_bound_to_its_digest():
    original = coverage('*.py\n!keep.py')
    assert NameCoverage.decode(original.encode(), original.digest) == original
    with pytest.raises(ValueError, match='identity'):
        NameCoverage.decode(original.encode(), 'a' * 64)
