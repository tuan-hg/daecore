"""Small, factual evidence labels for the recall package."""
from typing import NotRequired, TypedDict

from daecore.memory.citation_upkeep import CitationRepair
from daecore.time_utils import Calendar


# Focus is caller-declared PRESENTATION intent. It selects the reading guide and cue
# emphasis only: it never changes the query, candidates, scores, order,
# delivered identities, or source wording. Packet sizing may shorten excerpts.
# Omitted focus becomes `general`.
class FocusProfile(TypedDict):
    guide: str
    roles: tuple[str, ...]


# Each focus's roles for the composer's position map, and its reading guide for recall's `focus` help.
FOCUS_PROFILES: dict[str, FocusProfile] = {
    'general': {
        'roles': (),
        'guide': 'Use the evidence and its source; labels and past use do not establish truth.',
    },
    'decision': {
        'roles': ('decision', 'constraint'),
        'guide': (
            'Read for the choice, stated reasons and alternatives. `corrected` marks memories that replaced '
            'earlier ones; their `correction` names what they replace and any recorded reason, and inspect shows '
            'the history.'
        ),
    },
    'constraint': {
        'roles': ('constraint',),
        'guide': (
            'Check what the requirement applies to, its source and exceptions before treating it as binding.'
        ),
    },
    'mechanism': {
        'roles': ('mechanism', 'trap'),
        'guide': (
            'Trace inputs, behavior and dependencies. Trap labels point to passages that may describe '
            'failure conditions.'
        ),
    },
    'procedure': {
        'roles': ('procedure', 'constraint', 'trap'),
        'guide': (
            'Read prerequisites, steps, checks and recovery in each source\'s own order: a section path places '
            'a passage in its file, and passages from different files form no sequence. Constraint and trap '
            'labels flag related conditions, not verified instructions.'
        ),
    },
    'trap': {
        'roles': ('trap', 'mechanism', 'procedure'),
        'guide': (
            'Separate trigger, symptom and cause from the documented fix. Mechanism and procedure labels mark '
            'related explanations or actions, not a verified cause or fix.'
        ),
    },
}
DEFAULT_FOCUS = 'general'
FOCUS_VALUES: tuple[str, ...] = tuple(FOCUS_PROFILES)


class PresentedCorrection(TypedDict):
    replaces: NotRequired[list[str]]
    replaced_forgotten: NotRequired[int]
    reason: NotRequired[str]


class PresentedNote(TypedDict):
    content: str
    at: str


class PresentedAnnotations(TypedDict):
    """One memory's note disclosure: the exact active count and the shown notes.

    ``total`` counts eligible active notes; the shown count is the length
    of ``items``. Whenever notes are omitted the hint names the inspection
    path. Previews may be dropped, but the count and hint are required:
    a response that cannot hold even this disclosure is refused explicitly.
    """

    total: int
    items: list[PresentedNote]
    hint: NotRequired[str]


class PresentedEvidence(TypedDict):
    rank: int
    id: str
    roles: list[str] | None
    memory_revision: NotRequired[str]
    # A passage's or imported memory's workspace, which the reply names publicly.
    workspace_id: NotRequired[str | None]
    source_path: NotRequired[str]
    section_path: NotRequired[str]
    recorded_at: NotRequired[str]
    time_basis: NotRequired[str]
    first_recorded_at: NotRequired[str]
    annotations: NotRequired[PresentedAnnotations]
    correction: NotRequired[PresentedCorrection]
    # A memory that replaced others; size trimming never removes it.
    corrected: NotRequired[bool]
    # The stored score of a requested focus whose broader label names it.
    focus_strength: NotRequired[float]
    below_relevance_threshold: NotRequired[bool]
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    metadata_omitted: NotRequired[bool]
    # The workspaces that saved a memory's exact text, when more than one did;
    # the reply names them publicly.
    origin_workspace_ids: NotRequired[list[str]]
    # What happened to the memory's cited support: changed, gone or moved.
    support: NotRequired[CitationRepair]
    # Connections an agent can investigate, by type (cites, links_to) and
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


def attach_label(item: dict, labels) -> None:
    """Give one selected item its stored classifier label, when there is one.

    ``labels`` maps input fingerprints to labels under the current contract.
    An item without one keeps no label fields, so its roles read as unknown.
    """
    for key in ('content_types', 'facet_posteriors', 'classifier_version', 'tau_version'):
        item.pop(key, None)
    label = (labels or {}).get(item.get('classifier_input_digest'))
    if label is not None:
        item.update(
            content_types=list(label.content_types),
            facet_posteriors=dict(label.posteriors),
            classifier_version=label.classifier_version,
            tau_version=label.tau_version,
        )


def _qualified_posteriors(item: dict) -> dict | None:
    """One authority for complete, finite scores from the current model."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    values = item.get('facet_posteriors')
    tau_version = item.get('tau_version')
    if (item.get('classifier_version') != CLASSIFIER_BUNDLE.classifier_version
            or not isinstance(tau_version, str) or not tau_version
            or not isinstance(values, dict)
            or any(not isinstance(values.get(role), int | float)
                   or isinstance(values[role], bool)
                   or not 0 <= values[role] <= 1
                   for role in CLASSIFIER_BUNDLE.contract_tau)):
        return None
    return values


def strong_facets(item: dict) -> list[str] | None:
    """The facet labels the contract cut gives one classified item.

    None when the item carries no qualified posteriors from the pinned
    classifier, so a reader cannot say what the strict cut would label
    it; ``['observation']`` when it is qualified and clears no facet.
    """
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    values = _qualified_posteriors(item)
    if values is None:
        return None
    return sorted(role for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items()
                  if values[role] >= threshold) or ['observation']


def evidence_roles(item: dict) -> list[str] | None:
    """Current contract labels, strongest stored score first; unknown stays null."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    values = _qualified_posteriors(item)
    if values is None:
        return None
    roles = [role for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items()
             if values[role] >= threshold]
    return sorted(roles, key=lambda role: (-values[role], role)) or ['observation']


def strict_roles(item: dict) -> list[str]:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    values = _qualified_posteriors(item)
    return ([] if values is None else
            sorted(role for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items() if values[role] >= threshold))


def present_evidence(item: dict, rank: int, focus: str, *, calendar: Calendar | None = None) -> PresentedEvidence:
    """One recall item's card; ``calendar`` shows its times (UTC by default)."""
    reference = evidence_reference(item)
    kind = evidence_kind(reference)
    result: PresentedEvidence = {'rank': rank, 'id': reference, 'roles': evidence_roles(item)}
    if item.get('memory_revision') is not None:
        result['memory_revision'] = item['memory_revision']
    if item.get('annotations_summary'):
        # Notes are admitted into ``items`` by the packet assembler under
        # the response-wide bounds; the total is fixed here from the same
        # canonical snapshot the item was read from.
        result['annotations'] = {'total': len(item['annotations_summary']), 'items': []}
    if focus != DEFAULT_FOCUS and _broadly(item, focus):
        # Without the label in `roles`, a possible match.
        result['focus_strength'] = round(float(item['facet_posteriors'][focus]), 2)
    correction = item.get('correction')
    if correction:
        result['corrected'] = True
        detail: PresentedCorrection = {}
        predecessors = correction.get('corrected_memory_ids')
        if predecessors is None:
            predecessor = correction.get('corrected_memory_id')
            predecessors = [predecessor] if predecessor else []
        # Erasure removes a forgotten memory's link, counts it, and leaves the reason.
        if predecessors:
            detail['replaces'] = list(predecessors)
        if correction.get('forgotten'):
            detail['replaced_forgotten'] = correction['forgotten']
        if correction.get('reason'):
            detail['reason'] = correction['reason']
        if detail:
            result['correction'] = detail
    for flag, present in (
        ('below_relevance_threshold', item.get('usefulness_probability') is not None and item.get('selection_confident') is not True),
        ('shortened', not item.get('excerpt_exact', True)),
    ):
        if present:
            result[flag] = True
    if result.get('shortened'):
        result['original_chars'] = item['original_length']
    if kind != 'owned_memory':
        result['workspace_id'] = item.get('workspace_id')
    # The excerpt starts at the passage's own words, so the file and heading
    # path the parser framed it with are named here once.
    for field, limit in (('source_path', 160), ('section_path', 120)):
        value = item.get(field)
        if value:
            # A path is a locator: collapsing whitespace or adding an ellipsis
            # can name a different file. Exact inspection retains the complete
            # path when the compact recall label cannot fit.
            value = str(value) if field == 'source_path' else ' '.join(str(value).split())
            if len(value) > limit:
                result['metadata_omitted'] = True
                if field == 'source_path':
                    continue
                value = value[:limit - 1] + '…'
            result[field] = value
    if item.get('origin_workspace_ids'):
        result['origin_workspace_ids'] = list(item['origin_workspace_ids'])
    if kind != 'corpus' and item.get('recorded_at'):
        # A memory's times show under every focus, to the second: when it was
        # saved (owned) or its text was written (imported). Corrections
        # separately preserve when the owned claim was first recorded, shown
        # when that second is earlier; instants compare before either is shown.
        from daecore.time_utils import UTC_CALENDAR, parse_time

        calendar = calendar or UTC_CALENDAR
        recorded = parse_time(item['recorded_at'])
        result['recorded_at'] = calendar.show(recorded)
        result['time_basis'] = item['time_basis']
        first = parse_time(item['first_recorded_at']) if item.get('first_recorded_at') else None
        if first is not None and first.replace(microsecond=0) < recorded.replace(microsecond=0):
            result['first_recorded_at'] = calendar.show(first)
    return result


# Removal order sacrifices connection and secondary labels before the primary
# source citation.
# Correction details may be large after a merge. The item's `corrected` marker
# and the response-level inspection hint remain even when the details do not fit.
# Note text is trimmed separately; its disclosure header is required.
OPTIONAL_METADATA = ('file_links', 'links', 'origin_workspace_ids', 'first_recorded_at', 'recorded_at',
                     'section_path', 'correction', 'workspace_id', 'source_path')

# Per-memory note preview bounds and the response-wide bound on every note block.
NOTES_PER_MEMORY_MAX = 2
NOTE_TEXT_PER_MEMORY_MAX = 512
NOTE_PREVIEWS_CHARS_MAX = 2_048


def _broadly(item: dict, role: str) -> bool:
    """Whether the current classifier's broader, recall-leaning stored labels
    name ``role`` for this passage."""
    labels = item.get('content_types')
    return (_qualified_posteriors(item) is not None and isinstance(labels, list | tuple)
            and role in labels and all(label in (*FOCUS_VALUES[1:], 'observation') for label in labels))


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
            if focus not in roles and _broadly(item, focus):
                result.setdefault('possible', []).append(rank)
            if _qualified_posteriors(item) is None:
                result.setdefault('unlabeled', []).append(rank)
        if item.get('correction'):
            result.setdefault('corrected', []).append(rank)
    return result
