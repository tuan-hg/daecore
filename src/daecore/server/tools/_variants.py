"""Give a tool its complete Python contract before SDK model construction.

Tool functions state the core contract. With the classifier installed, this
widens one with what the classifier package declares; implementations and their
guards stay the same. It never edits a published JSON schema after its
validator has been built.
"""
from __future__ import annotations

import inspect
import operator
import types
from functools import reduce, wraps
from typing import Annotated, Literal, Union, get_args, get_origin, get_type_hints

from pydantic.fields import FieldInfo

from daecore import read_vocabulary as vocabulary
from daecore.agent_use.features import AgentFeatures
from daecore.classifier import agent_contract as classifier
from daecore.server import reply_contracts
from daecore.server.tools import _arguments as arguments

# Core type -> the classifier's wider one. There is no second copy of the
# ordinary keys and values: each wider query is the vocabulary's rows with the
# classifier's rows in their place.
_WHERE = vocabulary.placed(vocabulary.WHERE, classifier.READ_FIELDS, after=classifier.LABEL_FILTERS_FOLLOW)
_GROUP = vocabulary.placed(vocabulary.GROUP, classifier.GROUP_DIMENSIONS, after=classifier.GROUP_DIMENSIONS_FOLLOW)
_WIDER = {
    arguments.BrowseQuery: arguments.query_type(
        'browse', where=_WHERE, group=_GROUP, parts=reply_contracts.include_sections('browse')),
    arguments.StatsQuery: arguments.query_type(
        'fetch_stats', where=_WHERE, group=_GROUP, parts=reply_contracts.include_sections('fetch_stats')),
    arguments.InspectSection: reply_contracts.InspectSection,
}


def _replace(text: str, changes) -> str:
    for before, after in changes:
        if text.count(before) != 1:
            raise RuntimeError(f'classifier contract clause must match the core wording once: {before!r}')
        text = text.replace(before, after)
    return text


def _widened(annotation, changes=()):
    if annotation in _WIDER:
        return _WIDER[annotation]
    origin, parts = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        metadata = [
            FieldInfo.merge_field_infos(item, description=_replace(item.description, changes))
            if isinstance(item, FieldInfo) and item.description is not None and changes else item
            for item in parts[1:]
        ]
        return Annotated[_widened(parts[0]), *metadata]
    if origin in (Union, types.UnionType):
        return reduce(operator.or_, (_widened(part) for part in parts))
    if origin is not None and origin is not Literal:
        return origin[tuple(_widened(part) for part in parts)]
    return annotation


def tool_for_features(function, features: AgentFeatures):
    """A fresh callable publishing the core contract, or the classifier's when installed."""
    name = function.__name__
    installed = features.classifier_installed
    annotations = get_type_hints(function, include_extras=True)
    signature = inspect.signature(function)

    def published(key, parameter):
        annotation = annotations.get(key, parameter.annotation)
        return _widened(annotation, classifier.ARGUMENT_TEXT.get((name, key), ())) if installed else annotation

    parameters = [
        parameter.replace(annotation=published(key, parameter))
        for key, parameter in signature.parameters.items()
        if installed or key not in classifier.ARGUMENTS.get(name, ())
    ]
    signature = signature.replace(parameters=parameters, return_annotation=annotations.get('return', signature.return_annotation))

    @wraps(function)
    def selected(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        return function(**bound.arguments)

    selected.__signature__ = signature
    selected.__annotations__ = {key: parameter.annotation for key, parameter in signature.parameters.items()}
    selected.__annotations__['return'] = signature.return_annotation
    description = inspect.cleandoc(function.__doc__ or '')
    selected.__doc__ = _replace(description, classifier.TOOL_TEXT.get(name, ())) if installed else description
    return selected
