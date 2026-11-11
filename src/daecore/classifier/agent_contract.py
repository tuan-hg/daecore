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
    ('browse', 'filters'): ((
        '(undated ones fall outside). ',
        "(undated ones fall outside). `label`, with `strict` (default true: the current classifier's contract "
        'cut, which only records it scored can pass; false: the broader stored labels). `scored`: whether the '
        'current classifier scored the record; with a `label`, false needs `strict: false`. '),),
    ('browse', 'include'): ((
        'each applicable citation count, lifecycle and tier.',
        'each applicable classification state, citation count, lifecycle and tier; a complete classification '
        'is a stored stamp, not a claim about truth or currency.'),),
    ('fetch_stats', 'filters'): ((
        'count only under `retired` or `all`.',
        'count only under `retired` or `all`. Its `strict` decides which records a `label` filter selects; '
        'the report counts both cuts either way.'),),
    ('fetch_stats', 'group_by'): (
        ('source_provider, lifecycle, ', 'source_provider, label (stored labels), strict_label (contract cut), lifecycle, '),
        ('Unknown attribution is', 'Unknown attribution, or the strict label of a record the current classifier '
                                   'never scored, is'),
    ),
    ('fetch_stats', 'include'): (
        ('names the client); citations',
         'names the client); classification (labeled and unlabeled counts under the current classifier contract); '
         'citations'),
        ('at least one citation); links',
         'at least one citation); labels (loose stored labels, strict current-classifier contract labels and '
         'unscored records; one record can carry several); links'),
    ),
    ('inspect', 'include'): (
        ('lifecycle-credit flags); lineage',
         'lifecycle-credit flags); scores (stored scores, labels and classifier identities); lineage'),
        ('(source occurrence details).', '(source occurrence details), scores.'),
    ),
}
# Per tool description: (exact core clause, installed clause).
TOOL_TEXT = {
    'browse': (
        ('Filters: id_prefix', 'Filters: label selects a facet; strict (default true) uses the current\n'
                              "classifier's cut; false uses stored labels. scored selects whether this\n"
                              'classifier scored the record; scored:false with label requires strict:false.\n'
                              'id_prefix'),
        ('and time_basis. Passages', 'and time_basis. Labels are strongest first: observation when none clears\n'
                                    'the cut, null when unscored. Passages'),
        ('record_facts (citation count, lifecycle, tier)', 'record_facts (classification, citation count, lifecycle, tier)'),
    ),
    'fetch_stats': (
        ('source_provider, lifecycle, tier,\norigin_workspace, named_file.',
         'source_provider, label, strict_label, lifecycle, tier,\norigin_workspace, named_file.'),
        ('choose attribution,\ncitations, links or snapshot.', 'choose attribution,\nclassification, citations, labels, links or snapshot.'),
        ('Filters include id_prefix', "Filters also accept label, strict (default true: the current classifier's\n"
                                     'cut; false: stored labels), and scored; scored:false with label needs\n'
                                     'strict:false. Filters include id_prefix'),
        ('Reports state their population.', 'Reports state their population. classification counts labeled/unlabeled;\n'
                                           'labels counts loose and strict labels plus unscored records.'),
    ),
    'inspect': (
        ('events, delivered_queries, lineage', 'events, delivered_queries, scores, lineage'),
        ('context, hashes and occurrence', 'context, hashes, occurrence and scores'),
        ('dates, citations', 'dates, labels, citations'),
        ('Dates and\nhashes establish', 'Dates,\nhashes and labels establish'),
    ),
    'recall': (('an end date drops replacements and write-ups saved later.\n',
                'an end date drops replacements and write-ups saved later.\n'
                '`focus` (default `general`) changes only how items are presented, never\n'
                'their ranking or wording, so never repeat a query under another focus.\n'),),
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
