"""A later scope compares with an earlier one, for one name, only when nothing that name could be in left view."""
from dataclasses import replace
from weakref import ref

import pytest

from daecore.ignore_policy import PatternList
from daecore.name_coverage import NameCoverage, coverage_comparison_round
from daecore.named_references import NamedReference

FILE = NamedReference('old.py', frozenset({'filename'}))


def scope(patterns, *, base='', case=False):
    return tuple(('', '', *rule) for rule in PatternList(patterns, base=base, ignore_case=case).matching_rules)


def coverage(patterns='', *, nested=()):
    return NameCoverage('root', '', True, (), (('', scope(patterns)), *nested), ())


def test_comparisons_release_scopes_on_round_exit_and_interruption():
    class ObservableCoverage(NameCoverage):
        pass

    def checked(root):
        current = ObservableCoverage(root, '', True, (), (('', ()),), ())
        assert current.hidden_by(coverage(), FILE) == 'root_changed'
        assert not current.unstable_could_hold(None, FILE)
        return ref(current)

    with coverage_comparison_round():
        outer = checked('outer')
        with pytest.raises(InterruptedError), coverage_comparison_round():
            inner = checked('inner')
            assert inner() is not None
            raise InterruptedError
        assert inner() is None
        assert outer() is not None
    assert outer() is None
    assert checked('standalone')() is None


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
    assert (coverage(after).hidden_by(coverage(before), FILE) is None) is wider


def test_nested_scope_removal_and_addition_keep_rule_precedence():
    old = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('*.cache', base='package'))),))
    current = coverage('*.tmp')
    assert current.hidden_by(old, FILE) is None
    assert old.hidden_by(current, FILE) is not None
    negated = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('!keep.tmp', base='package'))),))
    assert negated.hidden_by(current, FILE) is None
    assert current.hidden_by(negated, FILE) is not None


def test_scope_case_coordinates_and_discovery_cannot_be_erased():
    old = coverage('*.PY')
    assert replace(old, scopes=(('', scope('*.PY', case=True)),)).hidden_by(old, FILE) is not None
    assert replace(old, discovery=False).hidden_by(old, FILE) is not None
    changed_coordinates = replace(old, scopes=(('', tuple(('nested/', '', *rule[2:])
                                                          for rule in scope('*.PY'))),))
    assert changed_coordinates.hidden_by(old, FILE) is not None


@pytest.mark.parametrize(('change', 'reference', 'reason'), [
    (lambda old: replace(old, root_identity='other-root'), FILE, 'root_changed'),
    (lambda old: replace(old, discovery=False), FILE, 'discovery_off'),
    (lambda old: replace(old, declarations=()), FILE, 'declarations_unproved'),
    (lambda old: replace(old, excluded=(('link', 'outside'),)), FILE, 'entry_excluded'),
    (lambda old: replace(old, scopes=coverage('*').scopes, hidden=(('old.py', 'old.py', 'file'),)), FILE,
     'entry_hidden'),
    (lambda old: replace(old, scopes=coverage('*').scopes, hidden=None), FILE, 'scope_unknown'),
    # The first reason that applies is named, and a change no name could be hidden by names none.
    (lambda old: replace(old, root_identity='other-root', discovery=False), FILE, 'root_changed'),
    (lambda old: replace(old, excluded=(('other.py', 'unstable'),)), FILE, None),
], ids=['root', 'discovery', 'declarations', 'excluded', 'hidden', 'unknown', 'first', 'other-file'])
def test_a_scope_names_the_first_change_that_could_hide_a_name(change, reference, reason):
    old = replace(coverage(), declarations=(('guide.md', False, False, ()),), hidden=())
    assert change(old).hidden_by(old, reference) == reason


def test_declared_sources_expand_only_with_retained_selection():
    first = replace(coverage(), discovery=False, declarations=(('guide.md', False, False, ()),))
    more = replace(first, declarations=(*first.declarations, ('code', True, False, scope('*.py'))))
    assert more.hidden_by(first, FILE) is None
    assert first.hidden_by(more, FILE) is not None
    folder = replace(first, declarations=(('guide.md', True, False, ()),))
    assert folder.hidden_by(first, FILE) is not None


def test_a_declared_folder_that_selects_more_files_stays_comparable():
    def declared(patterns):
        return replace(coverage(), discovery=False, declarations=(('src', True, False, scope(patterns)),))

    assert declared('*.py\n*.md\n').hidden_by(declared('*.py\n'), FILE) is None
    assert declared('*.md\n').hidden_by(declared('*.py\n'), FILE) is not None
    assert declared('*.py\n!old.py\n').hidden_by(declared('*.py\n'), FILE) is not None


def test_a_reattached_root_is_a_lasting_change_for_names_seen_before_it():
    """A person can reattach a project to another folder, which may lack what the old one held."""
    old = coverage('*.tmp')
    assert replace(old, root_identity='other-root').hidden_by(old, FILE) is not None


def test_a_file_being_written_counts_once_and_only_where_it_could_hold_the_name():
    old = replace(coverage(), hidden=())
    writing = replace(old, excluded=(('src/old.py', 'unstable'),))
    assert writing.unstable_could_hold(old, FILE)
    assert not writing.unstable_could_hold(old, NamedReference('new.py', frozenset({'filename'})))
    # Already changing at the last check, it hides nothing new; with no earlier check it counts.
    assert not writing.unstable_could_hold(writing, FILE)
    assert writing.unstable_could_hold(None, FILE)
    # Its path is missing from the inventory too, so a comparison must account for it.
    assert writing.hidden_by(old, FILE) is not None
    # One whose target could not be resolved could hold any name.
    lost = replace(old, excluded=(('link.md', 'unstable'), ('link.md', 'unresolved')))
    assert lost.unstable_could_hold(old, NamedReference('new.py', frozenset({'filename'})))


def test_coverage_roundtrip_is_bound_to_its_digest():
    original = coverage('*.py\n!keep.py')
    assert NameCoverage.decode(original.encode(), original.digest) == original
    with pytest.raises(ValueError, match='identity'):
        NameCoverage.decode(original.encode(), 'a' * 64)


@pytest.mark.parametrize(('hidden', 'name', 'kind', 'comparable'), [
    ((), 'other.py', 'filename', True),
    ((('preview.html', 'preview.html', 'directory'),), 'other.py', 'filename', False),
    ((('settings.json', 'settings.json', 'file'),), 'settings.json', 'filename', False),
    ((('settings.json', 'settings.json', 'file'),), 'other.py', 'filename', True),
    ((('settings.json', 'settings.json', 'file'),), '/project/settings.json', 'path', False),
    ((('alias.json', 'src/code.py', 'file'),), 'code.py', 'filename', False),
    ((('alias.json', 'src/settings.json', 'file'),), 'src/settings.json', 'path', False),
])
def test_observed_hidden_entries_must_not_hide_the_reference(hidden, name, kind, comparable):
    old = replace(coverage(), hidden=())
    current = replace(coverage('*'), hidden=hidden)
    assert (current.hidden_by(old, NamedReference(name, frozenset({kind}))) is None) is comparable


def test_missing_frontier_is_not_proof_that_nothing_was_hidden():
    assert coverage('private/').hidden_by(coverage(), FILE) is not None


def test_previously_ignored_directory_does_not_shrink_the_old_coverage():
    old = replace(coverage('private/'), hidden=())
    current = replace(coverage('private/\n*.html'), hidden=(('private', 'private', 'directory'),))
    assert current.hidden_by(old, FILE) is None


def test_a_scope_saved_while_checks_still_read_code_compares_by_its_files():
    """Until 2026-12-22 a scope named its word rules and the code files it could not read. Neither hides a file."""
    saved = replace(coverage(), recipe='d' * 64, excluded=(('large.py', 'oversized'), ('raw.py', 'binary')), hidden=())
    assert NameCoverage.decode(saved.encode(), saved.digest) == saved
    current = replace(coverage(), hidden=())
    assert current.hidden_by(saved, FILE) is None
    assert replace(current, scopes=coverage('*').scopes, hidden=(('old.py', 'old.py', 'file'),)).hidden_by(saved, FILE) is not None


def test_coverage_without_the_new_frontier_field_is_refused():
    import hashlib
    import json

    old = json.dumps(['root', '', True, [], [['', []]], []], separators=(',', ':'))
    with pytest.raises(ValueError, match='malformed'):
        NameCoverage.decode(old, hashlib.sha256(old.encode()).hexdigest())


@pytest.mark.parametrize('pattern', ('\n\ufeffcode.py', 'code.py\r\r'))
def test_parsed_syntax_cannot_be_normalized_twice_to_claim_old_exclusion(pattern):
    from daecore.ignore_policy import IgnoreRules

    assert not IgnoreRules((PatternList(pattern),)).is_ignored('code.py')
    old = replace(coverage(pattern), hidden=())
    current = replace(coverage('code.py'), hidden=(('code.py', 'code.py', 'file'),))
    assert current.hidden_by(old, NamedReference('code.py', frozenset({'filename'}))) is not None
