"""Comparable name-observation scope, shared by scans and historical readers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache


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
    digest: str = field(init=False, compare=False)
    _encoded: str = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        material = (self.root_identity, self.recipe, self.discovery, self.declarations, self.scopes, self.excluded)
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
            value = cls(*_tuple(json.loads(text)))
        except (TypeError, ValueError) as exc:
            raise ValueError('name coverage description is malformed') from exc
        if value.digest != digest:
            raise ValueError('name coverage identity does not match its description')
        return value

    def covers(self, previous: NameCoverage) -> bool:
        return _covers(self, previous)


@lru_cache(maxsize=1024)
def _covers(current: NameCoverage, previous: NameCoverage) -> bool:
    if current == previous:
        return True
    if (current.root_identity != previous.root_identity or current.recipe != previous.recipe
            or (previous.discovery and not current.discovery)
            or not set(previous.declarations).issubset(current.declarations)
            or not set(current.excluded).issubset(previous.excluded)):
        return False
    if not previous.discovery:
        return True
    boundaries = {base for base, _rules in (*previous.scopes, *current.scopes)}
    return all(_wider_rules(_rules_at(previous.scopes, base), _rules_at(current.scopes, base))
               for base in boundaries)

__all__ = ['NameCoverage']
