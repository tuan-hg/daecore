"""Comparable name-observation scope, shared by scans and historical readers."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache

from daecore.ignore_policy import coverage_excludes
from daecore.name_presence import hidden_name_possible, recipe_expands

# Excluded code files the scan still listed by path: only their words went unread.
_WORDS_UNREAD = frozenset({'binary', 'oversized', 'not_code'})
# Files left out because they kept changing while read; an unresolved one may lead anywhere.
_BEING_WRITTEN = frozenset({'unstable', 'unresolved'})
# The kinds of name only a file's words can witness.
_WORD_KINDS = frozenset({'identifier', 'flag'})
# Why a later scope could hide a name an earlier one could see, in the order a comparison names the first that
# applies: the root, discovery or a declared source changed; the word rules no longer find everything they did;
# a newly unreadable or newly hidden entry could hold it; or, instead of the last, the scan left no record of
# what its rules hid.
HIDING_REASONS = ('root_changed', 'discovery_off', 'declarations_unproved', 'word_rules_changed', 'entry_excluded',
                  'entry_hidden', 'scope_unknown')


def _compare(function, current, earlier):
    return function(current, earlier)


_compare_scopes = ContextVar('compare_name_scopes', default=_compare)


@contextmanager
def coverage_comparison_round():
    """Reuse pairwise comparisons during this round, including independent overlapping rounds."""
    compare = lru_cache(maxsize=1024)(_compare)
    token = _compare_scopes.set(compare)
    try:
        yield
    finally:
        _compare_scopes.reset(token)
        compare.cache_clear()


def _tuple(value):
    return tuple(map(_tuple, value)) if isinstance(value, list) else value


def _wider_rules(previous, current):
    # A repeated identical rule is governed by its last occurrence. Every
    # current exclusion must already have existed, and every old negation
    # must survive. An exclusion cannot move after a negation that used to
    # override it. These conditions prove non-narrowing even when rules move;
    # no glob-language containment or sampling is used as proof.
    old = {rule: position for position, rule in enumerate(previous)}
    new = {rule: position for position, rule in enumerate(current)}
    exclusions = {rule for rule in new if rule[-3]}
    negations = {rule for rule in old if not rule[-3]}
    if not exclusions.issubset(old) or not negations.issubset(new):
        return False
    return all(not (old[exclude] < old[include] and new[exclude] > new[include])
               for exclude in exclusions for include in negations)


def _rules_at(scopes, path):
    candidates = ((base, rules) for base, rules in scopes
                  if not base or path == base or path.startswith(base + '/'))
    return max(candidates, key=lambda item: len(item[0]))[1]


@dataclass(frozen=True, slots=True)
class NameCoverage:
    """A description of visibility, independent of publication or file contents.

    Scopes contain ordered parsed ignore rules in their original coordinate
    systems. Declarations retain their file/folder distinction. Excluded code
    paths retain the reason bytes could not be examined. A comparison is made
    for one name and proves only that nothing it could be in left view;
    ambiguous changes stay unknown.
    """

    root_identity: str
    recipe: str
    discovery: bool
    declarations: tuple
    scopes: tuple
    excluded: tuple
    hidden: tuple | None = None
    digest: str = field(init=False, compare=False)
    _encoded: str = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        if self.hidden is not None and (not isinstance(self.hidden, tuple) or any(
            not isinstance(item, tuple) or len(item) != 3
            or not all(isinstance(value, str) and value for value in item)
            or item[2] not in {'file', 'directory'} for item in self.hidden
        )):
            raise ValueError('name coverage hidden entries are malformed')
        material = (self.root_identity, self.recipe, self.discovery, self.declarations,
                    self.scopes, self.excluded, self.hidden)
        encoded = json.dumps(material, ensure_ascii=True, separators=(',', ':'))
        object.__setattr__(self, '_encoded', encoded)
        object.__setattr__(self, 'digest', hashlib.sha256(encoded.encode('ascii')).hexdigest())

    def __hash__(self):
        return hash(self.digest)

    def encode(self) -> str:
        return self._encoded

    @classmethod
    def decode(cls, text: str, digest: str) -> NameCoverage:
        try:
            material = _tuple(json.loads(text))
            if not isinstance(material, tuple) or len(material) != 7:
                raise ValueError('name coverage needs observed hidden entries')
            value = cls(*material)
        except (TypeError, ValueError) as exc:
            raise ValueError('name coverage description is malformed') from exc
        if value.digest != digest:
            raise ValueError('name coverage identity does not match its description')
        return value

    def comparable(self, earlier: NameCoverage, reference) -> bool:
        """Whether this scope can tell ``reference`` is missing wherever ``earlier`` could."""
        return self.hidden_by(earlier, reference) is None

    def hidden_by(self, earlier: NameCoverage, reference) -> str | None:
        """The first difference from ``earlier`` that could hide ``reference``, one of ``HIDING_REASONS``, or None
        when this scope can tell it is missing wherever ``earlier`` could.

        Every difference must pass: the same root, discovery still on and every
        declared source still selecting at least what it did; for a code name
        or flag, word rules that only find more; and each newly excluded or
        hidden entry unable to hold the reference. Passing one difference
        excuses no other. A reattached root is a different folder that could
        lack what the old one held, so a first loss there waits, while a name
        already missing keeps its date (``decide_name``).
        """
        if self == earlier:
            return None
        change = _compare_scopes.get()(_change, self, earlier)
        if change.lost is not None:
            return change.lost
        if reference.kinds & _WORD_KINDS and not change.recipe:
            return 'word_rules_changed'
        if any(_entry_may_hold(reference, path, reason) for path, reason in change.excluded):
            return 'entry_excluded'
        if change.hidden is None:
            # The scan did not record what its rules hid, so nothing proves this name is not among it.
            return 'scope_unknown'
        if any(hidden_name_possible(reference, logical, physical, is_dir=kind == 'directory')
               for logical, physical, kind in change.hidden):
            return 'entry_hidden'
        return None

    def unstable_could_hold(self, earlier: NameCoverage | None, reference) -> bool:
        """Whether a file being written during this scan could hold ``reference`` unseen.

        A file already unreadable for that reason in ``earlier`` changes nothing; with no
        earlier scope, every such file counts.
        """
        unstable = _compare_scopes.get()(_newly_unstable, self, earlier)
        return any(_entry_may_hold(reference, path, reason) for path, reason in unstable)


@dataclass(frozen=True, slots=True)
class _Change:
    """What changed between two scopes, independent of any name."""
    # A change that could hide any name: root_changed, discovery_off or declarations_unproved; None when the
    # root is the same, discovery still on and every declared source kept.
    lost: str | None
    recipe: bool  # the word rules find every name the earlier ones found
    excluded: tuple  # newly excluded entries, as (path, reason)
    hidden: tuple | None  # newly hidden entries; None when the scan did not record them


def _newly_unstable(current: NameCoverage, earlier: NameCoverage | None) -> tuple:
    # Computed once for each pair of scopes in a round, however many names it checks.
    before = set() if earlier is None else {entry for entry in earlier.excluded if entry[1] in _BEING_WRITTEN}
    return tuple(entry for entry in current.excluded if entry[1] in _BEING_WRITTEN and entry not in before)


def _declarations_kept(current, earlier):
    """Whether every earlier declared source is still declared, selecting at least what it did."""
    now = {source[:3]: source[3] for source in current.declarations}
    for *selection, rules in earlier.declarations:
        later = now.get(tuple(selection))
        # A source selects the files its rules match, so it widens when it matches no fewer of them.
        if later is None or (later != rules and not _wider_rules(later, rules)):
            return False
    return True


def _change(current: NameCoverage, earlier: NameCoverage) -> _Change:
    # Computed once for each pair of scopes in a round, however many names it checks.
    if current.root_identity != earlier.root_identity:
        lost = 'root_changed'
    elif earlier.discovery and not current.discovery:
        lost = 'discovery_off'
    elif not _declarations_kept(current, earlier):
        lost = 'declarations_unproved'
    else:
        lost = None
    # A file the earlier scan could never read hid nothing from it, whatever now keeps this scan from reading
    # it: a retired ignore line, for one, brings an unreadable file into view without taking any out of it.
    excluded = tuple(sorted(entry for entry in set(current.excluded) - set(earlier.excluded)
                            if not _never_read(earlier, *entry)))
    if not earlier.discovery or _wider_scopes(current, earlier):
        hidden = ()
    elif current.hidden is None:
        hidden = None
    else:
        hidden = _newly_hidden(current, earlier)
    return _Change(lost, recipe_expands(earlier.recipe, current.recipe), excluded, hidden)


def _never_read(earlier, path, reason):
    """Whether the earlier scan could not have read the unreadable file ``path``, short of a hard link.

    Only what that scan recorded counts, never a replay of its rules: it walked without declared sources, which
    can reach a file through a link or another spelling, and it pruned a folder holding this path, a folder it
    reached at its own location. The walk checks both a file's spelling and where it leads, so no link could
    reach a file inside it. A folder or a file whose target is unknown stays a possible hiding place.

    A hard link is the one route paths cannot show: the scan may have read this very file under another name
    that has since gone. Then a name still inside it can start going missing. That takes the link, its removal,
    the retired ignore line and the file turning unreadable all between two checks, and costs at worst a flag to
    review, where counting every such file held back names lost at that moment for good.
    """
    if reason not in _WORDS_UNREAD or earlier.declarations or not earlier.discovery or earlier.hidden is None:
        return False
    return any(kind == 'directory' and logical == physical and path.startswith(logical + '/')
               for logical, physical, kind in earlier.hidden)


def _wider_scopes(current, earlier):
    boundaries = {base for base, _rules in (*earlier.scopes, *current.scopes)}
    return all(_wider_rules(_rules_at(earlier.scopes, base), _rules_at(current.scopes, base))
               for base in boundaries)


def _entry_may_hold(reference, path, reason):
    """Whether an entry this scan newly excluded could hold ``reference`` unseen."""
    if reason in _WORDS_UNREAD:
        # The scan still listed its path, so only a code name or flag could be in it unseen.
        return bool(reference.kinds & _WORD_KINDS)
    if reason == 'unstable':
        # A file being written is left out entirely, path and words.
        return hidden_name_possible(reference, path, path, is_dir=False)
    # An unresolved file, a folder outside the root, an alias cycle or an intrinsic skip could hold anything.
    return True


def _newly_hidden(current, previous):
    # Whether an entry was already excluded depends on the two scopes, not
    # on any memory's spelling. Compute it once for the whole observation
    # round instead of repeating ignore matching for every named reference.
    return tuple((logical, physical, kind) for logical, physical, kind in current.hidden
                 if not any(coverage_excludes(previous.scopes, path, is_dir=kind == 'directory') is True
                            for path in {logical, physical}))


__all__ = ['NameCoverage', 'coverage_comparison_round']
