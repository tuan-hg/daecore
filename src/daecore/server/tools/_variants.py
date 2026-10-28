"""Select a tool's complete Python contract before SDK model construction.

The installed functions own the full contract. The absent variant removes
only classifier arguments and their explanatory clauses; implementations and
their guards remain the same. This never edits a published JSON schema after
its validator has been built.
"""
from __future__ import annotations

import inspect
import operator
import types
from functools import reduce, wraps
from typing import Annotated, Literal, TypedDict, Union, get_args, get_origin, get_type_hints

from pydantic import ConfigDict, with_config
from pydantic.fields import FieldInfo

from daecore.agent_use.features import AgentFeatures
from daecore.memory.filtering import CLASSIFIER_FILTER_KEYS
from daecore.server.tools import _arguments as arguments

_CLASSIFIER_GROUPS = frozenset({'label', 'strict_label'})
_CLASSIFIER_REPORTS = frozenset({'classification', 'labels'})

# Derive the smaller closed types from the full types, preserving field order
# and nested validation. There is no second copy of the ordinary filter keys.
FiltersWithoutClassifier = with_config(ConfigDict(extra='forbid'))(TypedDict(
    'FiltersWithoutClassifier',
    {key: value for key, value in get_type_hints(arguments.Filters, include_extras=True).items()
     if key not in CLASSIFIER_FILTER_KEYS},
    total=False,
))
_TYPES = {
    arguments.Filters: FiltersWithoutClassifier,
    arguments.GroupDimension: Literal[tuple(v for v in get_args(arguments.GroupDimension)
                                          if v not in _CLASSIFIER_GROUPS)],
    arguments.StatsSection: Literal[tuple(v for v in get_args(arguments.StatsSection)
                                        if v not in _CLASSIFIER_REPORTS)],
    arguments.InspectSection: Literal[tuple(section for section in get_args(arguments.InspectSection) if section != 'scores')],
}

# Exact clauses, rather than word filtering: words in authored evidence or
# unrelated model-attribution arguments must never be rewritten.
_ARGUMENT_TEXT = {
    ('browse', 'filters'): ((
        "`label`, with `strict` (default true: the current classifier's contract cut, which only records it "
        "scored can pass; false: the broader stored labels). `scored`: whether the current classifier scored "
        'the record; with a `label`, false needs `strict: false`. ', ''),),
    ('browse', 'include'): ((
        'each applicable classification state, citation count, lifecycle and tier; a complete classification '
        'is a stored stamp, not a claim about truth or currency.',
        'each applicable citation count, lifecycle and tier.'),),
    ('fetch_stats', 'filters'): ((
        ' Its `strict` decides which records a `label` filter selects; the report counts both cuts either way.', ''),),
    ('fetch_stats', 'group_by'): (
        ('label (stored labels), strict_label (contract cut), ', ''),
        ('Unknown attribution, or the strict label of a record the current classifier never scored, is',
         'Unknown attribution is'),
    ),
    ('fetch_stats', 'include'): (
        ('classification (current records labeled under the current classifier contract); ', ''),
        ('labels (loose stored labels, strict current-classifier contract labels and unscored records; '
         'one record can carry several); ', ''),
    ),
    ('inspect', 'include'): (
        ('scores (stored scores, labels and classifier identities); ', ''),
        ('(source occurrence details), scores.', '(source occurrence details).'),
    ),
}
_TOOL_TEXT = {
    'browse': (
        ('origin, labels, lifecycle or links', 'origin, lifecycle or links'),
        ('`label` with `strict`, and `scored`;\n', ''),
        ('a content preview, labels, and', 'a content preview and'),
        ('Labels come from the classifier, strongest first: `observation` when none\n'
         'clears the cut, null when unscored.\n', ''),
    ),
    'fetch_stats': (
        ('provider, label, lifecycle,', 'provider, lifecycle,'),
        ('source_provider, label, strict_label, lifecycle, tier', 'source_provider, lifecycle, tier'),
        ('attribution, classification, citations, labels, links and snapshot',
         'attribution, citations, links and snapshot'),
        ('Overlapping labels or contributions', 'Overlapping contributions'),
        ("`label` with `strict` (default true) counts the classifier's contract cut.\n", ''),
    ),
    'inspect': (
        ('events, delivered_queries, scores, lineage', 'events, delivered_queries, lineage'),
        ('context, hashes, occurrence and scores', 'context, hashes and occurrence'),
        ('dates, labels, citations', 'dates, citations'),
        ('Dates,\nhashes and labels establish', 'Dates and\nhashes establish'),
    ),
    'recall': (('`focus` (default `general`) changes only how items are presented, never\n'
                'their ranking or wording, so never repeat a query under another focus.\n', ''),),
    'remember': (('Daecore classifies saved text and manages\n'
                  'lifecycle; no type tags or calls made just to earn credit are needed.',
                  'Daecore manages\nlifecycle; no calls made just to earn credit are needed.'),),
    'update_citations': (('creator, classification, lifecycle', 'creator, lifecycle'),),
    'annotate_memory': (('tier, classification and ranking', 'tier and ranking'),),
}


def _replace(text: str, changes) -> str:
    for before, after in changes:
        if before not in text:
            raise RuntimeError(f'classifier contract clause is missing: {before!r}')
        text = text.replace(before, after)
    return text


def _annotation(annotation, changes=()):
    if annotation in _TYPES:
        return _TYPES[annotation]
    origin, parts = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        metadata = [
            FieldInfo.merge_field_infos(item, description=_replace(item.description, changes))
            if isinstance(item, FieldInfo) and item.description is not None and changes else item
            for item in parts[1:]
        ]
        return Annotated[_annotation(parts[0]), *metadata]
    if origin in (Union, types.UnionType):
        return reduce(operator.or_, (_annotation(part) for part in parts))
    if origin is not None and origin is not Literal:
        return origin[tuple(_annotation(part) for part in parts)]
    return annotation


def tool_for_features(function, features: AgentFeatures):
    """A fresh narrowed callable, or the unchanged installed contract."""
    if features.classifier_installed:
        return function
    name = function.__name__
    annotations = get_type_hints(function, include_extras=True)
    signature = inspect.signature(function)
    parameters = [
        parameter.replace(annotation=_annotation(annotations.get(key, parameter.annotation),
                                                 _ARGUMENT_TEXT.get((name, key), ())))
        for key, parameter in signature.parameters.items()
        if not (name == 'recall' and key == 'focus')
    ]
    signature = signature.replace(parameters=parameters, return_annotation=annotations.get('return', signature.return_annotation))

    @wraps(function)
    def selected(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        return function(**bound.arguments)

    selected.__signature__ = signature
    selected.__annotations__ = {key: parameter.annotation for key, parameter in signature.parameters.items()}
    selected.__annotations__['return'] = signature.return_annotation
    selected.__doc__ = _replace(inspect.cleandoc(function.__doc__ or ''), _TOOL_TEXT.get(name, ()))
    return selected
