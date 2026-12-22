"""Comparable name-observation scope, shared by scans and historical readers."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache

from daecore.ignore_policy import coverage_excludes
from daecore.name_presence import hidden_name_possible

# Files left out because they kept changing while listed; an unresolved one may lead anywhere.
_BEING_WRITTEN = frozenset({'unstable', 'unresolved'})
# Why a later scope could hide a name an earlier one could see, in the order a comparison names the first that
# applies: the root, discovery or a declared source changed; a newly excluded or newly hidden entry could hold
# it; or, instead of the last, the scan left no record of what its rules hid.
HIDING_REASONS = ('root_changed', 'discovery_off', 'declarations_unproved', 'entry_excluded', 'entry_hidden',
                  'scope_unknown')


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
    old, new = _last_positions(previous), _last_positions(current)
    exclusions = {rule for rule in new if rule[-3]}
    negations = {rule for rule in old if not rule[-3]}
    if not exclusions.issubset(old) or not negations.issubset(new):
        return False
    return all(not (old[exclude] < old[include] and new[exclude] > new[include])
               for exclude in exclusions for include in negations)


def _last_positions(rules):
    return {rule: position for position, rule in enumerate(rules)}


def _rules_at(scopes, path):
    candidates = ((base, rules) for base, rules in scopes
                  if not base or path == base or path.startswith(base + '/'))
    return max(candidates, key=lambda item: len(item[0]))[1]


def _hidden_entries(value) -> bool:
    return isinstance(value, tuple) and all(isinstance(item, tuple) and _hidden_entry(*item) for item in value)


def _hidden_entry(*fields) -> bool:
    if len(fields) != 3 or not all(isinstance(field, str) and field for field in fields):
        return False
    return fields[2] in {'file', 'directory'}


@dataclass(frozen=True, slots=True)
class NameCoverage:
    """A description of visibility, independent of publication or file contents.

    Scopes contain ordered parsed ignore rules in their original coordinate
    systems. Declarations retain their file/folder distinction. Excluded paths
    retain the reason. A comparison is made
    for one name and proves only that nothing it could be in left view;
    ambiguous changes stay unknown.
    """

    root_identity: str
    # Which words a check read in code, in scopes stored before 2026-12-22; empty since, and never compared.
    recipe: str
    discovery: bool
    declarations: tuple
    scopes: tuple
    excluded: tuple
    hidden: tuple | None = None
    digest: str = field(init=False, compare=False)
    _encoded: str = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        if self.hidden is not None and not _hidden_entries(self.hidden):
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
        declared source still selecting at least what it did; and each newly
        excluded or hidden entry unable to hold the reference. Passing one difference
        excuses no other. A reattached root is a different folder that could
        lack what the old one held, so a first loss there waits, while a name
        already missing keeps its date (``decide_name``).
        """
        if self == earlier:
            return None
        change = _compare_scopes.get()(_change, self, earlier)
        if change.lost is not None:
            return change.lost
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
    excluded = tuple(sorted(set(current.excluded) - set(earlier.excluded)))
    return _Change(_lost(current, earlier), excluded, _hidden_since(current, earlier))


def _lost(current: NameCoverage, earlier: NameCoverage) -> str | None:
    if current.root_identity != earlier.root_identity:
        return 'root_changed'
    if earlier.discovery and not current.discovery:
        return 'discovery_off'
    return None if _declarations_kept(current, earlier) else 'declarations_unproved'


def _hidden_since(current: NameCoverage, earlier: NameCoverage) -> tuple | None:
    if not earlier.discovery or _wider_scopes(current, earlier):
        return ()
    return None if current.hidden is None else _newly_hidden(current, earlier)


def _wider_scopes(current, earlier):
    boundaries = {base for base, _rules in (*earlier.scopes, *current.scopes)}
    return all(_wider_rules(_rules_at(earlier.scopes, base), _rules_at(current.scopes, base))
               for base in boundaries)


def _entry_may_hold(reference, path, reason):
    """Whether an entry this scan newly excluded could hold ``reference`` unseen."""
    if reason == 'unstable':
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
