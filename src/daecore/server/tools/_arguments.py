"""Argument types and descriptions that several tools publish in their input schemas.

A tool's input schema is the contract for its arguments: each argument's
description says what it means and anything about its values or default that
the schema's structure cannot, and the description of the tool says when to use
it, how to read its reply and what no schema can say, without restating its
arguments. Codex removes argument descriptions from an input schema over 5,000
bytes, so every schema stays within that budget.

The two exact reads take this furthest: their `query` names every key and
allowed value once, in the schema's own structure, and carries no text per key.
The query types are built from the read vocabulary, so a field is served
exactly as the code that reads it declares it.

Every object argument is closed and every closed value set is an enum, so an
agent reads the accepted shape instead of guessing it. The value sets restate
the constants of the code that reads them, and the key sets the keys it reads;
a contract test keeps each pair equal, and that code still checks what a
schema cannot say, such as date order.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal, NotRequired, TypedDict, get_args

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, WithJsonSchema, with_config

from daecore import read_vocabulary as vocabulary
from daecore.classifier.agent_contract import CLASSIFIER_ONLY_SECTIONS
from daecore.link_contract import CitationStatus as CitationStatus
from daecore.link_contract import LinkDirection as LinkDirection
from daecore.memory.records.contracts import CORRECTION_REASON_MAX
from daecore.server import reply_contracts
from daecore.server.refusals import InvalidField
from daecore.server.tool_inventory import KEEP_NULL

# A null that matches records whose attribution is unknown.
_UnknownOrName = Annotated[str | None, WithJsonSchema({'type': ['string', 'null'], **KEEP_NULL})]

InspectSection = Literal[tuple(section for section in get_args(reply_contracts.InspectSection)
                               if section not in CLASSIFIER_ONLY_SECTIONS)]
IdPrefix = Literal[vocabulary.RECORDS]
ActivityPrefix = Literal[vocabulary.ACTIVITY]
AnnotationOperation = Literal['add', 'edit', 'withdraw', 'acknowledge']
CorrectionOperation = Literal['replace', 'retire', 'merge']


@with_config(ConfigDict(extra='forbid'))
class Citation(TypedDict):
    target_id: NotRequired[str]
    target_path: NotRequired[str]
    source_quote: NotRequired[str | None]
    target_quote: NotRequired[str | None]


@with_config(ConfigDict(extra='forbid'))
class Readopt(TypedDict):
    retirement_revision: Annotated[str, Field(description=(
        'The exact retirement_revision from inspection or the refused exact save you reviewed.'
    ))]
    correction_reason: Annotated[str, Field(description=(
        f'Why this retained wording applies again; nonempty, at most {CORRECTION_REASON_MAX} characters '
        'after trimming outer whitespace. Longer reasons are refused.'
    ))]


@with_config(ConfigDict(extra='forbid'))
class NumberRange(TypedDict, total=False):
    min: int
    max: int


def _number(row):
    """A number is asked for by a range, or by one of its buckets when it has them."""
    return Literal[row.values] | NumberRange if row.values else NumberRange


@with_config(ConfigDict(extra='forbid'))
class NumberOrder(TypedDict):
    by: Literal[vocabulary.NUMBERS]
    desc: NotRequired[bool]


@with_config(ConfigDict(extra='forbid'))
class Measure(TypedDict):
    op: Literal[vocabulary.MEASURES]
    of: Literal[vocabulary.NUMBERS]


def conditions_type(name: str, rows) -> type:
    """The closed argument type for a set of vocabulary rows that agents see, in their order."""
    return with_config(ConfigDict(extra='forbid'))(TypedDict(name, {
        row.name: _ANNOTATIONS[row.shape](row) for row in rows if row.agents
    }, total=False))


# How each shape of field is written by a caller.
_ANNOTATIONS = {
    'choice': lambda row: Literal[row.values],
    'choices': lambda row: list[Literal[row.values]],
    'text': lambda row: str,
    'exact': lambda row: str,
    'name': lambda row: _UnknownOrName,
    'workspace': lambda row: str,
    'day': lambda row: str,
    'flag': lambda row: bool,
    'number': _number,
    'words': lambda row: str | None,
    'author': lambda row: AttributionFilter,
    'contribution': lambda row: ContributionFilter,
    'return_window': lambda row: ReturnWindows[row.name],
    'links': lambda row: list[LinksFilter],
}

AttributionFilter = conditions_type('AttributionFilter', vocabulary.AUTHOR)
ContributionFilter = conditions_type('ContributionFilter', vocabulary.CONTRIBUTION)
LinksFilter = conditions_type('LinksFilter', vocabulary.LINK)
ReturnWindows = {name: conditions_type(name, parts) for name, parts in vocabulary.RETURN_WINDOWS.items()}


def query_type(tool: str, *, where, group, parts) -> type:
    """The closed request ``tool`` takes: the keys the vocabulary gives it, each with its allowed values.

    ``where`` is the rows a condition may name, ``group`` the dimensions a
    count may split by, and ``parts`` the optional parts of the answer. A null
    selection, grouping or list of parts reads as one left out.
    """
    parts = list[Literal[tuple(parts)]] | None
    keys = {
        'from': Annotated[Literal[vocabulary.ROWS] | None, Field(description=(
            'records (default) or matching links'))],
        'where': conditions_type('Where', where) | None,
        'order': Literal[vocabulary.ORDERS] | NumberOrder,
        'include': parts,
        'group': Annotated[list[Literal[tuple(group)]] | None, Field(max_length=vocabulary.GROUP_MAX)],
        'measure': Measure | None,
        'reports': parts,
    }
    return with_config(ConfigDict(extra='forbid'))(TypedDict(
        f'{tool}_query', {key: keys[key] for key in vocabulary.REQUEST[tool]}, total=False))


def _core_parts(tool: str) -> tuple[str, ...]:
    return tuple(part for part in reply_contracts.include_sections(tool) if part not in CLASSIFIER_ONLY_SECTIONS)


BrowseQuery = query_type('browse', where=vocabulary.WHERE, group=vocabulary.GROUP, parts=_core_parts('browse'))
StatsQuery = query_type('fetch_stats', where=vocabulary.WHERE, group=vocabulary.GROUP,
                        parts=_core_parts('fetch_stats'))


def _without_json_quotes(choice):
    """The word inside a JSON-encoded choice such as `"all"`.

    A value that is a word or a list invites hosts to JSON-encode it. The SDK
    decodes a list sent that way but leaves a quoted word as it came.
    """
    if isinstance(choice, str) and len(choice) > 1 and choice[0] == choice[-1] == '"':
        return choice[1:-1]
    return choice


def _own_workspace_when_null(choice):
    """Null leaves the choice to the request's own workspace, spelled `current` from here on, so a
    page cursor, an audit row and the code that reads the choice each see one value."""
    return 'current' if choice is None else choice


def _workspaces(description: str):
    """The one workspace choice every read takes, said in ``description``."""
    return Annotated[
        Literal['current', 'all'] | list[str] | None,
        BeforeValidator(_without_json_quotes),
        AfterValidator(_own_workspace_when_null),
        Field(description=description),
    ]


Workspaces = _workspaces(
    "Whose source documents count: `current` (default: the request's own workspace, named in the "
    "reply's `workspace`), `all`, or a list of exact enabled workspace names; any other is refused. "
    "Broaden only for a reason in the task; an empty result alone is not one. Saved and imported memory "
    "are installation-global whatever this says."
)
# The exact reads say what the choice means in their descriptions, and keep their schema for the query.
ReadWorkspaces = _workspaces(
    '`current` (default), `all` or enabled workspace names: whose documents count.'
)

# Every argument that takes memory text ends with this: it binds at the moment of writing,
# on every host, and two of those tools have no room left in their own descriptions.
WORK_NAMING = (
    'Name work by its date and what changed, not by a commit hash, which tells a later reader '
    'nothing and does not survive rewritten history.'
)

Model = Annotated[str | None, Field(description=(
    'The model making this change, as your request, session or instructions name it; a display name such '
    'as "Claude Opus 5.5" counts, and case, spaces, dots and dashes do not matter. Pass null only when '
    'nothing names it, never a guess from the host name, a default setting or another agent.'
), json_schema_extra=KEEP_NULL)]

MemoryRevision = Annotated[str, Field(description=(
    'The exact memory_revision your last read or write of this memory returned; a `support` repair block '
    'carries it too. Before changing its text or notes, read it whole: inspect a `shortened` one first. A '
    'changed, removed or recreated instance refuses the write; after that refusal, inspect it again before '
    'deciding. Never shorten or manufacture this token.'
))]


def revision_problem(value: object, field: str) -> InvalidField | None:
    """A reviewed-state token that is not one a read issued, named by ``field``.

    Part of a request's shape: a tool checks it before reading anything, so a
    token in an earlier format is refused the same way whatever the memory's state.
    """
    from daecore.memory.records.revisions import MemoryRevisionError, require_revision_token

    try:
        require_revision_token(value, field=field)
    except MemoryRevisionError as exc:
        return InvalidField(exc.field or field, str(exc))
    return None


@with_config(ConfigDict(extra='forbid'))
class CorrectionTarget(TypedDict):
    id: Annotated[str, Field(description=(
        'An owned `mem_` memory: the short form shown or a unique prefix of at least 8 characters.'
    ))]
    memory_revision: MemoryRevision


@with_config(ConfigDict(extra='forbid'))
class ReviewedReference(TypedDict):
    reference: Annotated[str, Field(description='A missing or acknowledged code reference exactly as inspect shows it.')]
    disappearance: Annotated[str, Field(description=(
        "Its `disappearance` as inspect shows it: which disappearance you checked."
    ))]


@with_config(ConfigDict(extra='forbid'))
class ExistingMemory(TypedDict):
    id: str
    memory_revision: str


ExistingReplacement = Annotated[ExistingMemory | None, Field(description=(
    'In place of new_content: an owned memory already saved that takes over, by `id` with the '
    '`memory_revision` you reviewed. Use it when what is now true is already saved: the correction links '
    'the two. Never a target. It keeps its own citations; remove unwanted ones with update_citations.'
))]

_CITATIONS = (
    'Evidence this text rests on, up to 32 objects, each naming its target by exactly one of `target_id` (a '
    '`mem_`, `imp_`, `corp_` or `doc_` id a read tool returned) or `target_path` (a file in an enabled '
    'workspace, optionally `path#heading`). Absolute paths must match the indexed path exactly. Relative paths '
    'use your workspace. Optional quotes are `source_quote` '
    '(words occurring exactly once in this text) and '
    '`target_quote` (source words occurring once in the cited passage, memory or file, or once under the '
    'cited heading; without added display titles); the spacing and line breaks '
    'between quoted words need not match, and a document quote is kept as the document spaces it. A '
    'citation of a document, a passage or an imported memory needs a `target_quote`, or it is refused '
    '(`quote_required`): copy the phrase or sentence the claim rests on, as the document writes it. It is then '
    'flagged only when those words, their spacing, the text right beside them or the headings above them '
    'change. A `mem_` citation may leave the quote out, and then cites the whole memory. A '
    'records file (CSV, JSON, JSONL, NDJSON or log) is cited whole and takes no target quote. A file no index '
    'holds, such as a source file, is never cited, only watched: this text must name its path, or the call is '
    "refused. A watched path takes no quote, stays watched while the text names it, and the reply's "
    '`watched_files` gives its entry and whether the last scan saw it (`present`, `not_seen` or `unknown`). '
    'A citation is a '
    'link, never proof. Cite only what the text rests on; to refer to a memory it replaces, overturns or only '
    'names, write its id in the text instead (a mention, never evidence).'
)
Citations = Annotated[list[Citation] | None, Field(description=_CITATIONS)]
# A correction's list, where omitted and [] differ: omitting evidence keeps what still holds.
CarriedCitations = Annotated[list[Citation] | None, Field(description=(
    f'{_CITATIONS} Omitted, the citations of the memories being corrected that still resolve carry over, as '
    'they were made, one bound to quoted words only if the new text holds them once; a list, even [], takes '
    'their place.'
))]
# A list whose absence cites nothing.
CitationList = Annotated[Sequence[Citation], Field(description=_CITATIONS)]


@with_config(ConfigDict(extra='forbid'))
class CitationEdit(TypedDict):
    edge_id: str
    target_id: NotRequired[str]
    target_path: NotRequired[str]
    source_quote: NotRequired[str | None]
    target_quote: NotRequired[str | None]


CitationEdits = Annotated[list[CitationEdit] | None, Field(description=(
    "This memory's citations to change in place, up to 32 objects: `edge_id`, one of its citations as inspect "
    'or a `support` block shows it, with its new `target_id` or `target_path` and its quotes (`source_quote`, '
    '`target_quote`), '
    'read as in `add`. A changed one is replaced under a new edge id; to bind one again to its source as it '
    'reads now, name it in `renew`.'
))]

__all__ = [
    'AnnotationOperation', 'AttributionFilter', 'BrowseQuery', 'CarriedCitations', 'Citation', 'CitationEdit',
    'CitationEdits', 'CitationList', 'CitationStatus', 'Citations', 'CorrectionOperation', 'CorrectionTarget',
    'ExistingReplacement',
    'ContributionFilter', 'IdPrefix',
    'InspectSection', 'LinkDirection', 'LinksFilter', 'Model',
    'MemoryRevision', 'ReadWorkspaces', 'Readopt', 'StatsQuery', 'Workspaces',
    'conditions_type', 'query_type', 'revision_problem',
]
