"""A later scope compares with an earlier one, for one name, only when nothing that name could be in left view."""
from dataclasses import replace
from weakref import ref

import pytest

from daecore import name_presence
from daecore.ignore_policy import PatternList
from daecore.name_coverage import NameCoverage, coverage_comparison_round
from daecore.named_references import NamedReference

CODE = NamedReference('old_name', frozenset({'identifier'}))
FILE = NamedReference('old.py', frozenset({'filename'}))
BEFORE_ESCAPES, AFTER_ESCAPES = (digest for digest, _expands in name_presence.RECIPE_HISTORY[:2])


def scope(patterns, *, base='', case=False):
    return tuple(('', '', *rule) for rule in PatternList(patterns, base=base, ignore_case=case).matching_rules)


def coverage(patterns='', *, nested=(), recipe='recipe'):
    return NameCoverage('root', recipe, True, (), (('', scope(patterns)), *nested), ())


def test_comparisons_release_scopes_on_round_exit_and_interruption():
    class ObservableCoverage(NameCoverage):
        pass

    def checked(root):
        current = ObservableCoverage(root, 'recipe', True, (), (('', ()),), ())
        assert current.hidden_by(coverage(), CODE) == 'root_changed'
        assert not current.unstable_could_hold(None, CODE)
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
    assert coverage(after).comparable(coverage(before), CODE) is wider


def test_nested_scope_removal_and_addition_keep_rule_precedence():
    old = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('*.cache', base='package'))),))
    current = coverage('*.tmp')
    assert current.comparable(old, CODE)
    assert not old.comparable(current, CODE)
    negated = coverage('*.tmp', nested=(('package', (*scope('*.tmp'), *scope('!keep.tmp', base='package'))),))
    assert negated.comparable(current, CODE)
    assert not current.comparable(negated, CODE)


def test_scope_case_coordinates_discovery_and_unreadable_files_cannot_be_erased():
    old = coverage('*.PY')
    assert not replace(old, scopes=(('', scope('*.PY', case=True)),)).comparable(old, CODE)
    assert not replace(old, discovery=False).comparable(old, FILE)
    excluded = replace(old, excluded=(('code.py', 'binary'),))
    # Unread words can hide a code name; the file's path was still listed.
    assert not excluded.comparable(old, CODE) and excluded.comparable(old, FILE)
    assert old.comparable(excluded, CODE)
    changed_coordinates = replace(old, scopes=(('', tuple(('nested/', '', *rule[2:])
                                                          for rule in scope('*.PY'))),))
    assert not changed_coordinates.comparable(old, CODE)


PRUNED = replace(coverage('tests/\n'), hidden=(('tests', 'tests', 'directory'),))
# Retiring the ignore line brings an unreadable file into view without taking any out of it.
EXPOSED = replace(coverage(), hidden=(), excluded=(('tests/cli/escape.py', 'binary'),))


def test_a_file_inside_a_folder_the_earlier_scan_pruned_hides_nothing_by_being_unreadable():
    assert EXPOSED.comparable(PRUNED, CODE)


@pytest.mark.parametrize(('earlier', 'later'), [
    # The earlier scan could read a file outside the pruned folder.
    (PRUNED, replace(EXPOSED, excluded=(('src/escape.py', 'binary'),))),
    # A declared source can reach a file through a link or another spelling.
    (replace(PRUNED, declarations=(('./tests/a.py', False, False, ()),)),
     replace(EXPOSED, declarations=(('./tests/a.py', False, False, ()),))),
    # A pruned folder reached through a link may also have been read where it leads.
    (replace(PRUNED, hidden=(('tests', 'elsewhere', 'directory'),)), EXPOSED),
    # A rule that left out the file by itself may have missed another spelling of it.
    (replace(PRUNED, hidden=(('tests/cli/escape.py', 'tests/cli/escape.py', 'file'),)), EXPOSED),
    # A scan that recorded no pruned entries proves nothing.
    (replace(PRUNED, hidden=None), EXPOSED),
    # Only a file's stable unreadability is exempt: a folder now leading outside could hold anything.
    (PRUNED, replace(EXPOSED, excluded=(('tests/linked', 'outside'),))),
], ids=['readable-before', 'declared', 'linked-folder', 'file-rule', 'unrecorded', 'folder-outside'])
def test_an_unreadable_file_the_earlier_scan_may_have_read_can_still_hide_a_name(earlier, later):
    assert not later.comparable(earlier, CODE)


@pytest.mark.parametrize(('change', 'reference', 'reason'), [
    (lambda old: replace(old, root_identity='other-root'), FILE, 'root_changed'),
    (lambda old: replace(old, discovery=False), FILE, 'discovery_off'),
    (lambda old: replace(old, declarations=()), FILE, 'declarations_unproved'),
    (lambda old: replace(old, recipe='changed'), CODE, 'word_rules_changed'),
    (lambda old: replace(old, excluded=(('code.py', 'binary'),)), CODE, 'entry_excluded'),
    (lambda old: replace(old, scopes=coverage('*').scopes, hidden=(('old.py', 'old.py', 'file'),)), FILE,
     'entry_hidden'),
    (lambda old: replace(old, scopes=coverage('*').scopes, hidden=None), FILE, 'scope_unknown'),
    # The first reason that applies is named, and a change no name could be hidden by names none.
    (lambda old: replace(old, root_identity='other-root', recipe='changed'), CODE, 'root_changed'),
    (lambda old: replace(old, recipe='changed'), FILE, None),
    (lambda old: replace(old, excluded=(('code.py', 'binary'),)), FILE, None),
], ids=['root', 'discovery', 'declarations', 'word-rules', 'excluded', 'hidden', 'unknown', 'first', 'file-words',
        'file-listed'])
def test_a_scope_names_the_first_change_that_could_hide_a_name(change, reference, reason):
    old = replace(coverage(), declarations=(('guide.md', False, False, ()),), hidden=())
    assert change(old).hidden_by(old, reference) == reason
    assert change(old).comparable(old, reference) is (reason is None)


def test_declared_sources_expand_only_with_retained_selection():
    first = replace(coverage(), discovery=False, declarations=(('guide.md', False, False, ()),))
    more = replace(first, declarations=(*first.declarations, ('code', True, False, scope('*.py'))))
    assert more.comparable(first, CODE) and not first.comparable(more, CODE)
    folder = replace(first, declarations=(('guide.md', True, False, ()),))
    assert not folder.comparable(first, FILE)


def test_a_declared_folder_that_selects_more_files_stays_comparable():
    def declared(patterns):
        return replace(coverage(), discovery=False, declarations=(('src', True, False, scope(patterns)),))

    assert declared('*.py\n*.md\n').comparable(declared('*.py\n'), CODE)
    assert not declared('*.md\n').comparable(declared('*.py\n'), CODE)
    assert not declared('*.py\n!old.py\n').comparable(declared('*.py\n'), CODE)


def test_a_reattached_root_is_a_lasting_change_for_names_seen_before_it():
    """A person can reattach a project to another folder, which may lack what the old one held."""
    old = coverage('*.tmp')
    assert not replace(old, root_identity='other-root').comparable(old, CODE)
    assert not replace(old, root_identity='other-root').comparable(old, FILE)


def test_the_current_matching_recipe_is_declared():
    current = name_presence.matching_policy_digest()
    assert current == name_presence.RECIPE_HISTORY[-1][0], (
        f'The matching recipe is now {current}. Add it to RECIPE_HISTORY in daecore/name_presence.py, marked True '
        'only if the new rules still find every code name and flag the old ones found (they only add tokens). '
        'Mark it False otherwise: a name that goes missing as the rules change then waits for a check that can '
        'compare again instead of being judged missing.')


def test_shared_decoding_keeps_names_observed_under_the_previous_recipe():
    current = name_presence.matching_policy_digest()
    assert current != AFTER_ESCAPES
    assert name_presence.recipe_expands(AFTER_ESCAPES, current)


def test_declared_expansions_chain_and_any_other_recipe_change_is_lasting(monkeypatch):
    assert coverage(recipe=AFTER_ESCAPES).comparable(coverage(recipe=BEFORE_ESCAPES), CODE)
    assert not coverage(recipe=BEFORE_ESCAPES).comparable(coverage(recipe=AFTER_ESCAPES), CODE)
    assert not coverage(recipe='unpublished').comparable(coverage(recipe=AFTER_ESCAPES), CODE)
    # Path and file names never depend on the word rules.
    assert coverage(recipe='unpublished').comparable(coverage(recipe=AFTER_ESCAPES), FILE)
    for expands in (True, False):
        monkeypatch.setattr(name_presence, 'RECIPE_HISTORY', (
            ('a' * 64, None), ('b' * 64, expands), ('c' * 64, True)))
        assert name_presence.recipe_expands('a' * 64, 'c' * 64) is expands
        assert name_presence.recipe_expands('b' * 64, 'c' * 64)


def test_a_declared_expansion_excuses_only_the_word_rules():
    old = replace(coverage(recipe=BEFORE_ESCAPES), hidden=())
    # The same check also hid the only file that held the name.
    current = replace(coverage('code.py', recipe=AFTER_ESCAPES), hidden=(('code.py', 'code.py', 'file'),))
    assert not current.comparable(old, CODE)
    assert replace(current, scopes=old.scopes, hidden=()).comparable(old, CODE)


def test_a_name_both_file_and_code_needs_both_ways_of_finding_it_comparable():
    both = NamedReference('old.py', frozenset({'filename', 'identifier'}))
    old = coverage(recipe=AFTER_ESCAPES)
    assert not coverage(recipe='unpublished').comparable(old, both)
    assert not replace(old, excluded=(('code.py', 'oversized'),)).comparable(old, both)
    assert replace(old, excluded=(('code.py', 'oversized'),)).comparable(old, FILE)


def test_a_file_being_written_counts_once_and_only_where_it_could_hold_the_name():
    old = replace(coverage(), hidden=())
    writing = replace(old, excluded=(('src/old.py', 'unstable'),))
    assert writing.unstable_could_hold(old, CODE) and writing.unstable_could_hold(old, FILE)
    assert not writing.unstable_could_hold(old, NamedReference('new.py', frozenset({'filename'})))
    # Already unreadable at the last judgment, it hides nothing new; with no earlier judgment it counts.
    assert not writing.unstable_could_hold(writing, CODE)
    assert writing.unstable_could_hold(None, CODE)
    # Its path is missing from the inventory too, so a comparison must account for it.
    assert not writing.comparable(old, FILE)
    # One whose target could not be resolved could hold any name.
    lost = replace(old, excluded=(('link.md', 'unstable'), ('link.md', 'unresolved')))
    assert lost.unstable_could_hold(old, NamedReference('new.py', frozenset({'filename'})))


def test_coverage_roundtrip_is_bound_to_its_digest():
    original = coverage('*.py\n!keep.py')
    assert NameCoverage.decode(original.encode(), original.digest) == original
    with pytest.raises(ValueError, match='identity'):
        NameCoverage.decode(original.encode(), 'a' * 64)


@pytest.mark.parametrize(('hidden', 'name', 'kind', 'comparable'), [
    ((), 'old_name', 'identifier', True),
    ((('preview.html', 'preview.html', 'file'),), 'old_name', 'identifier', True),
    ((('preview.html', 'preview.html', 'directory'),), 'old_name', 'identifier', False),
    ((('.env.pyc', '.env.pyc', 'file'),), '--old-flag', 'flag', False),
    ((('settings.json', 'settings.json', 'file'),), 'settings.json', 'filename', False),
    ((('settings.json', 'settings.json', 'file'),), 'other.py', 'filename', True),
    ((('settings.json', 'settings.json', 'file'),), '/project/settings.json', 'path', False),
    ((('alias.json', 'src/code.py', 'file'),), 'old_name', 'identifier', False),
    ((('alias.json', 'src/settings.json', 'file'),), 'src/settings.json', 'path', False),
])
def test_observed_hidden_entries_must_not_hide_the_reference(hidden, name, kind, comparable):
    old = replace(coverage(), hidden=())
    current = replace(coverage('*'), hidden=hidden)
    assert current.comparable(old, NamedReference(name, frozenset({kind}))) is comparable


def test_missing_frontier_is_not_proof_that_nothing_was_hidden():
    assert not coverage('private/').comparable(coverage(), CODE)


def test_previously_ignored_directory_does_not_shrink_the_old_coverage():
    old = replace(coverage('private/'), hidden=())
    current = replace(coverage('private/\n*.html'), hidden=(('private', 'private', 'directory'),))
    assert current.comparable(old, CODE)
    assert not replace(current, recipe='changed').comparable(old, CODE)


def test_unreadable_tokens_do_not_hide_an_observed_file_path():
    old = replace(coverage(), hidden=())
    current = replace(old, excluded=(('large.py', 'oversized'),))
    assert current.comparable(old, FILE)
    assert not current.comparable(old, CODE)
    assert not replace(current, excluded=(('link', 'outside'),)).comparable(old, FILE)


def test_coverage_without_the_new_frontier_field_is_refused():
    import hashlib
    import json

    old = json.dumps(['root', 'recipe', True, [], [['', []]], []], separators=(',', ':'))
    with pytest.raises(ValueError, match='malformed'):
        NameCoverage.decode(old, hashlib.sha256(old.encode()).hexdigest())


@pytest.mark.parametrize('pattern', ('\n\ufeffcode.py', 'code.py\r\r'))
def test_parsed_syntax_cannot_be_normalized_twice_to_claim_old_exclusion(pattern):
    from daecore.ignore_policy import IgnoreRules

    assert not IgnoreRules((PatternList(pattern),)).is_ignored('code.py')
    old = replace(coverage(pattern), hidden=())
    current = replace(coverage('code.py'), hidden=(('code.py', 'code.py', 'file'),))
    assert not current.comparable(old, CODE)
