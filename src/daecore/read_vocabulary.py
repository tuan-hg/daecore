"""The one list of what exact reads select and group by, and of how a request is written.

Each row names a field, its shape, the kinds of record that carry it and,
where its values are closed, what they are. The selection compiler, the
grouping dimensions and the argument schema served to agents all read these
rows, so no reader restates a field. Rows hold no SQL and import no storage:
readers register their behavior by field name.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from daecore.link_contract import (
    CITATION_STATUSES,
    DEFAULT_LINK_KINDS,
    LINK_DIRECTIONS,
    LINK_OWNERS,
    LINK_RESOLUTIONS,
)

Shape = Literal['choice', 'choices', 'text', 'name', 'workspace', 'day', 'flag', 'number', 'words', 'author',
                'contribution', 'links', 'exact', 'return_window']

MEMORY = ('mem_', 'imp_')
# What a read selects when it names no kind: memory and source passages.
RECORDS = (*MEMORY, 'corp_')
# A whole indexed document. It is read only when named, so it is never counted beside its own passages.
DOCUMENT = 'doc_'
# The kinds read from the source index. They are always current and carry no memory-only field.
SOURCES = ('corp_', DOCUMENT)
KINDS = (*RECORDS, DOCUMENT)
# The kinds of change recent_context lists: memory, and documents whole rather than by passage.
ACTIVITY = (*MEMORY, DOCUMENT)
# The kinds that write and receive links. A passage never writes one: a document's link is its whole file's.
LINKED = (*MEMORY, DOCUMENT)

# The value of a field for a record that cannot carry it: selectable and countable, and never the same as unknown.
INAPPLICABLE = 'inapplicable'
STATES = ('current', 'retired')
# How a retired memory ended; anything current has no retirement. Only owned memory is retired.
RETIRED_HOW = ('replaced', 'merged', 'retired_outright', 'unknown', INAPPLICABLE)

# What a contribution did, as agents name it.
CONTRIBUTION_ACTIONS = ('created', 'reaffirmed', 'readopted', 'reinforced', 'annotated', 'corrected', 'reverted',
                        'cited')
NAME_MATCHES = ('clear', 'possible')
RETURN_COUNTS = ('times_returned_by_recall', 'distinct_returns')
RETURN_MONTH = 'last_returned_by_recall_month'
RETURN_CLIENT = 'recall_returns_to_client'
RETURN_GROUPS = (*RETURN_COUNTS, RETURN_MONTH, RETURN_CLIENT)
NO_RETURNS = 'none'
RETURN_CLIENT_PREFIX = 'client:'
# The buckets a count splits a number into: each label with its first value and the value after its last.
_COUNTS = {'0': (0, 1), '1': (1, 2), '2-4': (2, 5), '5-9': (5, 10), '10+': (10, None)}
BUCKETS: dict[str, dict[str, tuple[int, int | None]]] = {
    'size': {'<500': (0, 500), '500-1999': (500, 2000), '2000-7999': (2000, 8000), '8000+': (8000, None)},
    'lineage_members': {'1': (1, 2), '2': (2, 3), '3-4': (3, 5), '5-9': (5, 10), '10+': (10, None)},
    # The distinct held items a record links, as a link condition's items and the link_items split name them.
    **dict.fromkeys(('items', *RETURN_COUNTS), _COUNTS),
}
# How a whole document was read into the index.
FORMATS = ('markdown', 'text', 'records')
# Rolling spans of local days that end today: 7, 30 and 365 days, and the year so far.
RECORDED_WINDOWS = ('past_week', 'past_month', 'past_year', 'year_to_date')
# The calendar splits of a record's date, in local time; a week is named by its Monday.
DATE_GROUPS = ('week', 'month', 'year')


@dataclass(frozen=True, slots=True)
class Field:
    """One selectable fact.

    ``carried_by`` names the kinds of record that can hold the fact; a
    condition on a field a kind cannot carry leaves that kind out, unless it
    asks for ``inapplicable``, which selects exactly such records. ``values``
    closes a choice, and for a number names the buckets a condition may give
    in place of a range. ``requires`` names the field that must accompany this
    one, and ``part_of`` the field whose condition this one only shapes.
    ``agents`` says whether the schema served to agent hosts shows it.
    """

    name: str
    shape: Shape
    carried_by: tuple[str, ...] = RECORDS
    values: tuple[str, ...] = ()
    requires: str | None = None
    part_of: str | None = None
    agents: bool = True
    limit: int = 200


LATEST_RETURN = 'last_returned_by_recall'
LATEST_RETURN_FIRST = 'last_returned_by_recall_first'
RETURN_DAYS = (Field('from', 'day'), Field('to', 'day'))
RETURN_WINDOWS = {'returned_by_recall': (*RETURN_DAYS, Field('client', 'name')), LATEST_RETURN: RETURN_DAYS}

WHERE: tuple[Field, ...] = (
    Field('id_prefix', 'choices', KINDS, values=KINDS),
    Field('state', 'choice', KINDS, values=(*STATES, 'all')),
    Field('retired_how', 'choices', MEMORY, values=RETIRED_HOW),
    # Who recorded a memory: only owned memory has an author. An import has the tool it came from instead.
    Field('created_by', 'author', ('mem_',)),
    Field('contributed_by', 'contribution', MEMORY),
    *(Field(name, 'return_window', ('mem_',)) for name in RETURN_WINDOWS),
    *(Field(name, 'number', ('mem_',)) for name in RETURN_COUNTS),
    Field('source_provider', 'text', ('imp_',)),
    Field('recorded_from', 'day', KINDS),
    Field('recorded_to', 'day', KINDS),
    Field('dated', 'flag', KINDS),
    Field('recorded_within', 'choice', KINDS, values=RECORDED_WINDOWS),
    Field('origin_workspace', 'workspace', KINDS),
    Field('contains', 'words', KINDS, limit=2_000),
    Field('match', 'choice', KINDS, values=('all', 'any', 'phrase'), part_of='contains'),
    # A record's own text in characters, counted from where any frame its parser or source added ends.
    Field('size', 'number', KINDS, values=tuple(BUCKETS['size'])),
    # The memories that share a correction history, as the reader may see them.
    Field('lineage_members', 'number', MEMORY, values=tuple(BUCKETS['lineage_members'])),
    # The citations an owned memory makes, and the passages a whole document was cut into.
    Field('citations', 'number', ('mem_',)),
    Field('passages', 'number', (DOCUMENT,)),
    Field('links', 'links', LINKED),
    Field('named_file', 'text', MEMORY, limit=4096),
    Field('named_file_match', 'choice', MEMORY, values=NAME_MATCHES, requires='named_file'),
    # Memories whose written code names are gone from every workspace: the review queue health counts.
    Field('code_references', 'choice', MEMORY, values=('flagged',)),
    # A path is matched as stored, spaces included, so it is never trimmed as other text is.
    Field('source_path', 'exact', SOURCES, limit=4096),
    Field('format', 'choices', (DOCUMENT,), values=FORMATS),
    Field('heading', 'text', (DOCUMENT,), limit=1000),
)

# The parts of an author condition; a null name selects records whose client or model is unknown.
# A client matches its stored name or that name's first word; with exact, its stored name alone.
AUTHOR: tuple[Field, ...] = (Field('client', 'name', MEMORY), Field('exact', 'flag', MEMORY, requires='client'),
                             Field('model', 'name', MEMORY))
# The parts of a contribution condition, which all match one retained event.
CONTRIBUTION: tuple[Field, ...] = (
    *AUTHOR,
    Field('action', 'choice', MEMORY, values=CONTRIBUTION_ACTIONS),
    Field('from', 'day', MEMORY),
    Field('to', 'day', MEMORY),
)

# The keys of one link condition. A status, a resolution, a target and the document a target is in
# describe links the record itself writes; the owner, the text a link is written in, is read both ways.
# Items counts the distinct held items linked, occurrences the links.
LINK: tuple[Field, ...] = (
    Field('kind', 'choice', LINKED, values=(*DEFAULT_LINK_KINDS, 'any')),
    Field('direction', 'choice', LINKED, values=LINK_DIRECTIONS),
    Field('owner', 'choices', LINKED, values=LINK_OWNERS),
    Field('status', 'choices', ('mem_',), values=CITATION_STATUSES),
    Field('resolution', 'choices', LINKED, values=LINK_RESOLUTIONS),
    Field('target', 'exact', LINKED, limit=128),
    Field('target_in', 'exact', LINKED, limit=128),
    Field('items', 'number', LINKED, values=tuple(BUCKETS['items'])),
    Field('occurrences', 'number', LINKED),
    Field('absent', 'flag', LINKED),
)

# The splits by a record's links, each named for the key of the one link condition that lists its bucket
# back. Two of them in one count take their values from one link, never from two. A record without a
# link of any kind falls in NO_LINK, which absent lists.
LINK_GROUPS: dict[str, str] = {'link_kind': 'kind', 'link_status': 'status', 'link_resolution': 'resolution',
                               'link_items': 'items', 'link_target': 'target', 'link_owner': 'owner'}
NO_LINK = 'none'

GROUP: tuple[str, ...] = (
    'id_prefix', 'state', 'retired_how', 'recorded_within', *DATE_GROUPS, 'creator_client', 'creator_model',
    'contributor_client', 'contributor_model', 'contributor_action', 'source_provider', 'origin_workspace', 'size',
    'lineage_members', *LINK_GROUPS, 'named_file', 'document', 'format', *RETURN_GROUPS,
)
GROUP_MAX = 2

ORDERS = ('newest_first', 'oldest_first', LATEST_RETURN_FIRST)
# Numbers accepted by each operation.
NUMBERS = tuple(row.name for row in WHERE if row.shape == 'number')
# What a count can report of a number in place of how many records there are.
MEASURES = ('sum', 'avg', 'min', 'max')

# What one row of a read is: a selected record, or one link a selected record has.
ROWS = ('records', 'links')
# The keys of a request, by the read that takes it: a list is ordered and a count is grouped or measured.
REQUEST: dict[str, tuple[str, ...]] = {
    'browse': ('from', 'where', 'order', 'include'),
    'fetch_stats': ('from', 'where', 'group', 'measure', 'reports'),
}


def placed(rows: Iterable, added: Iterable, *, after: str) -> tuple:
    """``rows`` with ``added`` inserted behind the row named ``after``.

    A package that widens the list, as the classifier does, states where its
    rows sit, so every reader sees one order.
    """
    rows, added = tuple(rows), tuple(added)
    names = [getattr(row, 'name', row) for row in rows]
    if names.count(after) != 1:
        raise ValueError(f'the read vocabulary has no single row named {after!r}')
    at = names.index(after) + 1
    return (*rows[:at], *added, *rows[at:])


def bucket(name: str, value: int) -> str:
    """The bucket of the number ``name`` that holds ``value``."""
    return next(label for label, (first, end) in BUCKETS[name].items() if value >= first and (end is None or value < end))


def return_client_bucket(client: str | None) -> str | None:
    """Keep app names distinct from buckets for no recall returns and inapplicable records."""
    if client is not None and (client in (NO_RETURNS, INAPPLICABLE) or client.startswith(RETURN_CLIENT_PREFIX)):
        return RETURN_CLIENT_PREFIX + client
    return client


def field(rows: Iterable[Field], name: str) -> Field:
    """The row named ``name``."""
    return next(row for row in rows if row.name == name)


__all__ = ['AUTHOR', 'BUCKETS', 'CONTRIBUTION', 'CONTRIBUTION_ACTIONS', 'DATE_GROUPS', 'DOCUMENT', 'GROUP', 'GROUP_MAX',
           'FORMATS', 'INAPPLICABLE', 'KINDS', 'LINK', 'LINKED', 'LINK_GROUPS', 'MEASURES', 'MEMORY', 'NO_LINK',
           'LATEST_RETURN', 'LATEST_RETURN_FIRST', 'NAME_MATCHES', 'NO_RETURNS', 'NUMBERS', 'ORDERS',
           'RECORDED_WINDOWS', 'RECORDS', 'RETURN_CLIENT', 'RETURN_CLIENT_PREFIX', 'RETURN_COUNTS', 'RETURN_GROUPS',
           'RETURN_MONTH', 'RETURN_WINDOWS', 'REQUEST', 'RETIRED_HOW', 'SOURCES', 'STATES', 'WHERE', 'Field', 'Shape',
           'bucket', 'field', 'placed', 'return_client_bucket']
