"""What installing the classifier adds to the agent contract.

Tool source states the core contract and names none of this. With the
classifier installed, the server widens each tool with the arguments, filter
keys, sections and clauses below, so a new use of labels changes this module and
leaves the tools alone. A clause pairs exact core wording with its installed
wording, and core wording that no longer matches once refuses startup, so the
two cannot drift apart.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from daecore import read_vocabulary as vocabulary
from daecore.classifier.facets import CLASSIFIER_LABELS
from daecore.classifier.labels import FOCUS_PROFILES

Focus = Literal[tuple(FOCUS_PROFILES)]


# The classifier's rows of the read vocabulary. Labels describe passages as well as memory.
READ_FIELDS = (
    vocabulary.Field('label', 'choice', values=CLASSIFIER_LABELS),
    vocabulary.Field('strict', 'flag'),
    vocabulary.Field('scored', 'flag'),
)

# Where each addition sits in the core contract, so the installed one reads as one list.
LABEL_FILTERS_FOLLOW = 'recorded_to'
GROUP_DIMENSIONS = ('label', 'strict_label')
GROUP_DIMENSIONS_FOLLOW = 'source_provider'

FocusArgument = Annotated[Focus, Field(description=(
    'Presentation only: changes neither the ranking nor source wording, so do not repeat a '
    'query under other focuses. `general` (default) or one of `decision`, `constraint`, `mechanism`, '
    "`procedure`, `trap`. Each item's `labels` come from the classifier, strongest first: "
    '`observation` when none applies, null when the current classifier has not scored it (unknown, '
    "not absent). A focus adds `focus_strength`, its label's stored score, where the classifier's "
    'broader label names the focus; without that label in `labels` it is a possible match. A label marks '
    'what a passage does, not that it is true or complete. How to read each: '
    + ' '.join(f'`{name}`: {profile["guide"]}' for name, profile in FOCUS_PROFILES.items())
))]
# Arguments published only with the classifier, by tool.
ARGUMENTS = {'recall': frozenset({'focus'})}

# Per argument: (exact core clause, installed clause).
ARGUMENT_TEXT = {
    ('inspect', 'include'): (
        ('lifecycle-credit flags); lineage',
         'lifecycle-credit flags); scores (stored scores, labels and classifier identities); lineage'),
        ('(source occurrence details).', '(source occurrence details), scores.'),
    ),
}
# Per tool description: (exact core clause, installed clause).
TOOL_TEXT = {
    'browse': (
        ('- `created_by` is who', "- `label` uses the classifier's cut, or stored labels with `strict`\n"
                                  '  false; `scored` tests whether this classifier scored a record.\n'
                                  '- `created_by` is who'),
        ('With `full_text`, bodies', '`labels` run strongest first: `observation` if none clears the cut,\n'
                                     'null if unscored. With `full_text`, bodies'),
        ('`record_facts` adds citation count', '`record_facts` adds classification, citation count'),
    ),
    'fetch_stats': (
        ('- A record counts once per bucket.',
         "- `label` uses the current classifier's cut unless `strict` is false,\n"
         '  which uses stored labels. `label` groups by stored labels and\n'
         '  `strict_label` by that cut, a record with several labels counting in\n'
         '  each. To list a named `label` bucket, browse with that label and\n'
         '  `strict` false; a `strict_label` bucket lists with the label alone, its\n'
         '  unscored null bucket with `scored` false.\n'
         '- A record counts once per bucket.'),
        ('`snapshot`, the revisions read.',
         '`classification`, labeled and unlabeled records; `labels`, loose and\n'
         '  strict labels and unscored records; `snapshot`, the revisions read.'),
    ),
    'inspect': (
        ('dates, citations', 'dates, labels, citations'),
        ('Dates and\nhashes establish', 'Dates,\nhashes and labels establish'),
    ),
    'remember': (('Daecore manages\nlifecycle; no calls made just to earn credit are needed.',
                  'Daecore classifies saved text and manages\n'
                  'lifecycle; no type tags or calls made just to earn credit are needed.'),),
    'update_citations': (('creator, lifecycle', 'creator, classification, lifecycle'),),
    'annotate_memory': (('tier and ranking', 'tier, classification and ranking'),),
}

# Only these structural fields belong to the classifier. The same paths govern
# rendering and public schemas; opaque retained data is untouched.
_CLASSIFIED_ITEMS = tuple((field, '[]', name) for field in ('items', 'pending')
                          for name in ('roles', 'focus_strength', 'classification'))
CLASSIFIER_ONLY_PATHS = {
    tool: (*_CLASSIFIED_ITEMS, ('record_facts', '[]', 'classification'))
    for tool in ('recall', 'recent_context', 'browse')
} | {
    'inspect': (('roles',), ('scores',), ('classification',)),
    'fetch_stats': (('classification',), ('labels',)),
    'health': (('models', 'classifier'),),
}
CLASSIFIER_ONLY_SECTIONS = frozenset({'classification', 'labels', 'scores'})

__all__ = [
    'ARGUMENTS',
    'ARGUMENT_TEXT',
    'CLASSIFIER_ONLY_PATHS',
    'CLASSIFIER_ONLY_SECTIONS',
    'GROUP_DIMENSIONS',
    'GROUP_DIMENSIONS_FOLLOW',
    'LABEL_FILTERS_FOLLOW',
    'TOOL_TEXT',
    'FocusArgument',
    'READ_FIELDS',
]
