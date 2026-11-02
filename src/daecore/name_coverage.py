"""Comparable name-observation scope, shared by scans and historical readers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache

from daecore.ignore_policy import coverage_excludes
from daecore.name_presence import hidden_name_possible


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
    paths retain the reason bytes could not be examined. Comparison proves
    only equivalence or expansion; ambiguous changes stay unknown.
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

    def covers(self, previous: NameCoverage) -> bool:
        return _covers(self, previous)

    def observes(self, previous: NameCoverage, reference=None) -> bool:
        """Prove comparable absence for this scan without replacing its anchor."""
        return _observes(self, previous, reference)


def _same_basis(current, previous):
    return (current.root_identity == previous.root_identity and current.recipe == previous.recipe
            and (current.discovery or not previous.discovery)
            and set(previous.declarations).issubset(current.declarations))


@lru_cache(maxsize=1024)
def _covers(current: NameCoverage, previous: NameCoverage) -> bool:
    if current == previous:
        return True
    if (not _same_basis(current, previous)
            or not set(current.excluded).issubset(previous.excluded)):
        return False
    if not previous.discovery:
        return True
    boundaries = {base for base, _rules in (*previous.scopes, *current.scopes)}
    return all(_wider_rules(_rules_at(previous.scopes, base), _rules_at(current.scopes, base))
               for base in boundaries)

def _observes(current, previous, reference):
    if not _same_basis(current, previous) or current.hidden is None:
        return False
    for _path, reason in set(current.excluded) - set(previous.excluded):
        # These entries still supplied their path to the inventory. Only
        # their unread bytes are unknown; containment/cycle failures differ.
        if (reason not in {'binary', 'oversized', 'not_code'} or reference is None
                or reference.kinds & {'identifier', 'flag'}):
            return False
    for logical, physical, kind in _newly_hidden(current, previous):
        if hidden_name_possible(reference, logical, physical, is_dir=kind == 'directory'):
            return False
    return True


@lru_cache(maxsize=1024)
def _newly_hidden(current, previous):
    # Whether an entry was already excluded depends on the two scopes, not
    # on any memory's spelling. Compute it once for the whole observation
    # round instead of repeating ignore matching for every named reference.
    return tuple((logical, physical, kind) for logical, physical, kind in current.hidden
                 if not any(coverage_excludes(previous.scopes, path, is_dir=kind == 'directory') is True
                            for path in {logical, physical}))


__all__ = ['NameCoverage']
