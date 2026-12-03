"""Small, factual evidence labels for the recall package."""
from typing import Annotated, NotRequired, TypedDict

from pydantic import ConfigDict, Field, with_config

from daecore.classifier.labels import (
    DEFAULT_FOCUS,
    FOCUS_PROFILES,
    FOCUS_VALUES,
    broadly_labeled,
    evidence_roles,
    focus_strength,
    qualified_posteriors,
    strict_roles,
)
from daecore.memory.read_facts import MemoryReadFacts
from daecore.retrieval._contract_primitives import OTHER_FILES_SHOWN
from daecore.time_utils import Calendar

# The longest heading path a recall item shows before cutting it.
_HEADING_PATH_CHARS = 120


class FileLocation(TypedDict):
    workspace_id: str
    source_path: str


@with_config(ConfigDict(json_schema_extra={'allOf': [
    {'if': {'properties': {'count': {'const': n} if n < OTHER_FILES_SHOWN else {'minimum': n}}},
     'then': {'properties': {'files': {'minItems': n, 'maxItems': n}}}}
    for n in range(1, OTHER_FILES_SHOWN + 1)
]}))
class OtherLocations(TypedDict):
    count: Annotated[int, Field(ge=1)]
    files: Annotated[list[FileLocation], Field(min_length=1, max_length=OTHER_FILES_SHOWN,
                                               json_schema_extra={'uniqueItems': True})]


class PresentedEvidence(MemoryReadFacts):
    rank: int
    id: str
    roles: list[str] | None
    memory_revision: NotRequired[str]
    # A passage's or imported memory's workspace, which the reply names publicly.
    workspace_id: NotRequired[str | None]
    source_path: NotRequired[str]
    also_in: NotRequired[OtherLocations]
    section_path: NotRequired[str]
    recorded_at: str
    time_basis: str
    first_recorded_at: NotRequired[str]
    # The stored score of a requested focus whose broader label names it.
    focus_strength: NotRequired[float]
    below_relevance_threshold: NotRequired[bool]
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    metadata_omitted: NotRequired[bool]
    # The workspaces that saved a memory's exact text, when more than one did;
    # the reply names them publicly.
    origin_workspace_ids: NotRequired[list[str]]
    # Connections an agent can investigate, by kind (cites, points_to, mentions) and
    # direction (out, in, both): a memory's own; for a passage, the links
    # its file writes.
    links: NotRequired[dict[str, str]]
    file_links: NotRequired[dict[str, str]]


def evidence_reference(item: dict) -> str:
    """An occurrence reference, distinct from the shared text used for ranking.

    A source occurrence is not a memory. Keep the two internal domains separate
    and give presentation consumers one name, without inventing another ID.
    """
    memory_id, chunk_id = item.get('memory_id'), item.get('chunk_id')
    if memory_id and chunk_id and memory_id != chunk_id:
        raise ValueError('evidence has conflicting occurrence references')
    reference = memory_id or chunk_id
    if not isinstance(reference, str) or not reference:
        raise ValueError('evidence requires an inspection reference')
    return reference


def evidence_kind(reference: str) -> str:
    return 'owned_memory' if reference.startswith('mem_') else 'imported_memory' if reference.startswith('imp_') else 'corpus'


def present_evidence(item: dict, rank: int, focus: str, *, calendar: Calendar | None = None) -> PresentedEvidence:
    """One recall item's card; ``calendar`` shows its times (UTC by default)."""
    reference = evidence_reference(item)
    result: PresentedEvidence = {'rank': rank, 'id': reference, 'roles': evidence_roles(item)}
    if item.get('memory_revision') is not None:
        result['memory_revision'] = item['memory_revision']
    strength = focus_strength(item, focus)
    if strength is not None:
        result['focus_strength'] = strength
    result.update({key: item[key] for key in MemoryReadFacts.__annotations__ if key in item})
    for flag, present in (
        ('below_relevance_threshold', item.get('usefulness_probability') is not None and item.get('selection_confident') is not True),
        ('shortened', not item.get('excerpt_exact', True)),
    ):
        if present:
            result[flag] = True
    if result.get('shortened'):
        result['original_chars'] = item['original_length']
    result['workspace_id'] = item.get('workspace_id')
    # The excerpt starts at the passage's own words, so the file and heading
    # path the parser framed it with are named here once. The file path is a
    # locator: collapsing its whitespace or cutting it can name a different
    # file, so it is shown whole. A long heading path is cut with an ellipsis;
    # exact inspection keeps the complete one.
    if item.get('source_path'):
        result['source_path'] = str(item['source_path'])
    if item.get('section_path'):
        heading = ' '.join(str(item['section_path']).split())
        if len(heading) > _HEADING_PATH_CHARS:
            result['metadata_omitted'] = True
            heading = heading[:_HEADING_PATH_CHARS - 1] + '…'
        result['section_path'] = heading
    if item.get('origin_workspace_ids'):
        result['origin_workspace_ids'] = list(item['origin_workspace_ids'])
    from daecore.evidence_dates import shown_date
    from daecore.time_utils import UTC_CALENDAR

    calendar = calendar or UTC_CALENDAR
    result.update(shown_date(item, calendar))
    return result


# Removal order: link summaries first, then the heading path. A passage's file
# path is the locator a reader opens, so it is never removed; correction,
# support (including names), origin cues and dates are required as well.
# Note text fills spare room after evidence; its disclosure header is required.
OPTIONAL_METADATA = ('also_in', 'file_links', 'links', 'section_path')


def focus_map(items: list[dict], focus: str) -> dict[str, list[int]]:
    """One reading map over the returned prefix; positions are never reranked.

    A role lists the passages the classifier's strict cut labels with it. A
    focused map also lists the `possible` passages, whose broader labels name
    the focus but which the strict cut did not confirm, and the `unlabeled`
    ones that carry no current labels, so an unknown never reads as absent.
    A role is evidence about the passage's type, not proof of an unstated
    prerequisite, cause, rationale or conflict.
    """
    relevant = FOCUS_PROFILES[focus]['roles'] if focus != DEFAULT_FOCUS else FOCUS_VALUES[1:]
    result: dict[str, list[int]] = {}
    for position, item in enumerate(items, 1):
        rank = item.get('rank', position)
        roles = set(strict_roles(item))
        for role in relevant:
            if role in roles:
                result.setdefault(role, []).append(rank)
        if focus != DEFAULT_FOCUS:
            if focus not in roles and broadly_labeled(item, focus):
                result.setdefault('possible', []).append(rank)
            if qualified_posteriors(item) is None:
                result.setdefault('unlabeled', []).append(rank)
        if item.get('correction'):
            result.setdefault('corrected', []).append(rank)
    return result
