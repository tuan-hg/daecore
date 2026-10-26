"""Argument types and descriptions that several tools publish in their input schemas.

A tool's description says what it is for and what it returns; its schema says
what each argument means and which values it takes. Hosts cut long tool
descriptions (Claude Code at 2,048 characters by default), so argument detail
lives beside the argument instead of competing for that space.

Every object argument is closed and every closed value set is an enum, so an
agent reads the accepted shape instead of guessing it. The value sets restate
the constants of the code that reads them, and the key sets the keys it reads;
a contract test keeps each pair equal, and that code still checks what a
schema cannot say, such as date order.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import AfterValidator, ConfigDict, Field, with_config

from daecore.memory.records.contracts import CORRECTION_REASON_MAX

IdPrefix = Literal['mem_', 'imp_', 'corp_']
RecordState = Literal['current', 'retired', 'all']
Facet = Literal['trap', 'decision', 'constraint', 'mechanism', 'procedure', 'observation']
Lifecycle = Literal['active', 'dormant']
Tier = Literal['short', 'long']
MatchMode = Literal['all', 'any', 'phrase']
ContributionAction = Literal['created', 'reaffirmed', 'readopted', 'reinforced', 'annotated', 'superseded', 'reverted', 'cited']
LinkType = Literal['cites', 'links_to', 'replaced_by', 'any']
LinkDirection = Literal['out', 'in', 'both']
CitationStatus = Literal['current', 'modified', 'stale', 'unresolved']
Order = Literal['newest_first', 'oldest_first']
GroupDimension = Literal[
    'id_prefix', 'creator_client', 'creator_model', 'contributor_client', 'contributor_model',
    'contributor_action', 'source_provider', 'facet', 'strict_facet', 'lifecycle', 'tier', 'origin_workspace',
]
Focus = Literal['general', 'decision', 'constraint', 'mechanism', 'procedure', 'trap']
BrowseSection = Literal['record_facts', 'full_text', 'totals']
StatsSection = Literal['attribution', 'classification', 'citations', 'facets', 'links', 'snapshot']
# Inspect's sections for either lane; the tool refuses a name from the other one.
InspectSection = Literal[
    'events', 'delivered_queries', 'scores', 'lineage', 'lifecycle', 'hashes', 'bodies', 'provenance',
    'context', 'occurrence',
]
AnnotationOperation = Literal['add', 'edit', 'withdraw']


@with_config(ConfigDict(extra='forbid'))
class Citation(TypedDict):
    target_id: str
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
class AttributionFilter(TypedDict, total=False):
    # A null matches unknown attribution.
    client: str | None
    model: str | None


# `from` is a keyword, so this one is declared by its keys.
ContributionFilter = with_config(ConfigDict(extra='forbid'))(TypedDict('ContributionFilter', {
    'client': NotRequired[str | None],
    'model': NotRequired[str | None],
    'action': NotRequired[ContributionAction],
    'from': NotRequired[str],
    'to': NotRequired[str],
}))


@with_config(ConfigDict(extra='forbid'))
class LinksFilter(TypedDict, total=False):
    type: LinkType
    direction: LinkDirection
    status: CitationStatus
    moved: Literal[True]
    absent: bool


@with_config(ConfigDict(extra='forbid'))
class Filters(TypedDict, total=False):
    id_prefix: list[IdPrefix]
    state: RecordState
    created_by: AttributionFilter
    contributed_by: ContributionFilter
    source_provider: str
    recorded_from: str
    recorded_to: str
    facet: Facet
    strict: bool
    scored: bool
    lifecycle: Lifecycle
    tier: Tier
    origin_workspace: str
    contains: str | None
    match: MatchMode
    links: LinksFilter
    archived: bool


def _own_workspace_when_null(choice):
    """Null leaves the choice to the request's own workspace, spelled `current` from here on, so a
    page cursor, an audit row and the code that reads the choice each see one value."""
    return 'current' if choice is None else choice


Workspaces = Annotated[
    Literal['current', 'all'] | list[str] | None,
    AfterValidator(_own_workspace_when_null),
    Field(description=(
        "Whose source documents count: `current` or null (default: the request's own workspace, named in the "
        "reply's `workspace`), `all`, or a list of exact enabled workspace names; any other is refused. "
        "Broaden only for a reason in the task; an empty result alone is not one. Saved and imported memory "
        "are installation-global whatever this says."
    )),
]

Model = Annotated[str | None, Field(description=(
    'Required: the exact ID of the model making this change. Check current-request or session model '
    'metadata first; pass null only when that evidence is missing or ambiguous, never a guess from the '
    'host name, a default setting or another agent. A supported host may attach call-bound model '
    'evidence; both are kept as provenance, never treated as verified identity.'
))]

MemoryRevision = Annotated[str, Field(description=(
    'The exact memory_revision from the memory you reviewed. A changed, removed or recreated instance '
    'refuses the write; inspect again before deciding. Never shorten or manufacture this token.'
))]
ReplacementRevision = Annotated[str | None, Field(description=(
    'When new_content matches an existing memory, its reviewed memory_revision is required too. '
    'Leave null for a new replacement or a retirement.'
))]

_CITATIONS = (
    'Evidence this text rests on, up to 32 objects: `target_id` (a `mem_`, `imp_`, `corp_` or `doc_` id a '
    'read tool returned), optional `source_quote` (words occurring exactly once in this text) and optional '
    '`target_quote` (unambiguous source words, without added display titles); the spacing and line breaks '
    'between quoted words need not match. Without a target quote, `mem_` '
    'cites its body, `corp_` or `imp_` its containing section, and `doc_` a heading subtree or whole file. A '
    'records file (CSV, JSON, JSONL, NDJSON or log) is cited whole and takes no target quote. A citation is a '
    'link, never proof.'
)
Citations = Annotated[list[Citation] | None, Field(description=_CITATIONS)]
# A correction's list, where null and [] differ: omitting evidence keeps what still holds.
CarriedCitations = Annotated[list[Citation] | None, Field(description=(
    f'{_CITATIONS} Null carries the citations of the memories being corrected that still resolve, as they were '
    'made; [] carries none.'
))]
# A strict tool's list: every argument is sent, and an empty one cites nothing.
CitationList = Annotated[Sequence[Citation], Field(description=_CITATIONS)]

__all__ = [
    'AnnotationOperation', 'AttributionFilter', 'BrowseSection', 'CarriedCitations', 'Citation', 'CitationList',
    'CitationStatus', 'Citations',
    'ContributionAction', 'ContributionFilter', 'Facet', 'Filters', 'Focus', 'GroupDimension', 'IdPrefix',
    'InspectSection', 'Lifecycle', 'LinkDirection', 'LinkType', 'LinksFilter', 'MatchMode', 'Model', 'Order',
    'MemoryRevision', 'Readopt', 'ReplacementRevision', 'RecordState', 'StatsSection', 'Tier', 'Workspaces',
]
