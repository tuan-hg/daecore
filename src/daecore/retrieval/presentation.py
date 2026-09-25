"""Small, factual evidence labels for the recall package."""
from typing import NotRequired, TypedDict


# Focus is caller-declared PRESENTATION intent. It selects the reading guide and cue
# emphasis only: it never changes the query, candidates, scores, order,
# delivered identities, or evidence excerpts. Omitted focus becomes `general`.
class FocusProfile(TypedDict):
    guide: str
    roles: tuple[str, ...]


FOCUS_PROFILES: dict[str, FocusProfile] = {
    'general': {
        'roles': (),
        'guide': 'Use the evidence and its source; labels and past use do not establish truth.',
    },
    'decision': {
        'roles': ('decision', 'constraint'),
        'guide': (
            'Read for the choice, stated reasons and alternatives. Check correction history when an earlier decision matters.'
        ),
    },
    'constraint': {
        'roles': ('constraint',),
        'guide': 'Check what the requirement applies to, its source and exceptions before treating it as binding.',
    },
    'mechanism': {
        'roles': ('mechanism', 'trap'),
        'guide': 'Trace inputs, behavior and dependencies. Trap labels point to passages that may describe failure conditions.',
    },
    'procedure': {
        'roles': ('procedure', 'constraint', 'trap'),
        'guide': (
            'Read prerequisites, steps, checks and recovery in the source order. Constraint and trap labels flag related conditions, not verified instructions.'
        ),
    },
    'trap': {
        'roles': ('trap', 'mechanism', 'procedure'),
        'guide': (
            'Separate trigger, symptom and cause from the documented fix. Mechanism and procedure labels mark related explanations or actions.'
        ),
    },
}
DEFAULT_FOCUS = 'general'
FOCUS_VALUES: tuple[str, ...] = tuple(FOCUS_PROFILES)


class PresentedCorrection(TypedDict):
    replaces: NotRequired[list[str]]
    reason: NotRequired[str]


class PresentedNote(TypedDict):
    content: str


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
    rank: int | str
    id: str
    source_path: NotRequired[str]
    section_path: NotRequired[str]
    recorded_at: NotRequired[str]
    revised_at: NotRequired[str]
    annotations: NotRequired[PresentedAnnotations]
    correction: NotRequired[PresentedCorrection]
    below_relevance_threshold: NotRequired[bool]
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    historical_versions: NotRequired[int]
    metadata_omitted: NotRequired[bool]
    corroboration_count: NotRequired[int]
    # What happened to the memory's cited support: changed, gone or moved.
    support: NotRequired[str]


class LabelCoverage(TypedDict):
    total: int
    classified: int
    strong: int
    broad: NotRequired[int]


class FocusCoverage(TypedDict):
    """Label coverage, not a judgment that the question has been answered.

    Strong uses the contract thresholds. Broad uses the stored recall-leaning
    stamp and includes strong matches; unavailable stamps are never zeroes.
    """
    state: str
    returned: LabelCoverage
    candidates: NotRequired[LabelCoverage]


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


def _qualified_posteriors(item: dict) -> dict | None:
    """One authority for complete, finite scores from the current model."""
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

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
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    values = _qualified_posteriors(item)
    if values is None:
        return None
    return sorted(role for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items()
                  if values[role] >= threshold) or ['observation']


def strict_roles(item: dict) -> list[str]:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    values = _qualified_posteriors(item)
    return ([] if values is None else
            sorted(role for role, threshold in CLASSIFIER_BUNDLE.contract_tau.items() if values[role] >= threshold))


def focus_coverage(items: list[dict], candidates: list[dict] | None, focus: str) -> FocusCoverage:
    """Count already-hydrated labels once; never scan the corpus or run a model."""
    from daecore.inference.classifier import CLASSIFIER_BUNDLE

    def count(rows):
        total = classified = strong = broad = 0
        broad_available = True
        for row in rows:
            for item in row.get('historical_versions') or [row]:
                total += 1
                values = _qualified_posteriors(item)
                if values is None:
                    broad_available = False
                    continue
                classified += 1
                matched = values[focus] >= CLASSIFIER_BUNDLE.contract_tau[focus]
                strong += matched
                stamped = item.get('content_types')
                if (not isinstance(stamped, list | tuple) or not stamped
                        or any(role not in (*FOCUS_VALUES[1:], 'observation') for role in stamped)
                        or (matched and focus not in stamped)):
                    broad_available = False
                else:
                    broad += focus in stamped
        result: LabelCoverage = {'total': total, 'classified': classified, 'strong': strong}
        if broad_available:
            result['broad'] = broad
        return result

    returned = count(items)
    pool = count(candidates) if candidates is not None else None
    if returned['strong']:
        state = 'identified'
    elif returned.get('broad', 0):
        state = 'possible'
    elif pool and pool['strong']:
        state = 'outside_returned'
    elif returned['classified'] < returned['total'] or (pool and pool['classified'] < pool['total']):
        state = 'unclassified'
    else:
        state = 'not_identified'
    summary: FocusCoverage = {'state': state, 'returned': returned}
    if pool is not None:
        summary['candidates'] = pool
    return summary


def present_evidence(item: dict, rank: int | str, focus: str) -> PresentedEvidence:
    reference = evidence_reference(item)
    kind = evidence_kind(reference)
    result: PresentedEvidence = {'rank': rank, 'id': reference}
    if item.get('historical_versions'):
        result['historical_versions'] = len(item['historical_versions'])
    else:
        # A historical group is only a slot; its versions own these facts.
        if item.get('annotations_summary'):
            # Notes are admitted into ``items`` by the packet assembler under
            # the response-wide bounds; the total is fixed here from the same
            # canonical snapshot the item was read from.
            result['annotations'] = {'total': len(item['annotations_summary']), 'items': []}
        correction = item.get('correction')
        if correction:
            detail: PresentedCorrection = {}
            predecessors = correction.get('corrected_memory_ids')
            if predecessors is None:
                predecessor = correction.get('corrected_memory_id')
                predecessors = [predecessor] if predecessor else []
            # Erasure can remove some or all links while leaving the reason.
            if predecessors:
                detail['replaces'] = list(predecessors)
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
    for field, limit in (('source_path', 160), ('section_path', 120)):
        if field == 'section_path' and focus == DEFAULT_FOCUS:
            continue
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
    corroborated = item.get('corroboration_count')
    if isinstance(corroborated, int) and corroborated > 1:
        result['corroboration_count'] = corroborated
    if focus in {'decision', 'constraint', 'trap'}:
        if kind != 'corpus' and item.get('created_at'):
            result['recorded_at'] = str(item['created_at'])[:10]
        if item.get('revised_at'):
            revised = str(item['revised_at'])[:10]
            if revised != result.get('recorded_at'):
                result['revised_at'] = revised
    return result


# Removal order sacrifices secondary labels before the primary source citation.
# Correction details may be large after a merge. Their reading-map positions
# and response-level inspection hint remain even when the details do not fit.
# Note text is trimmed separately; its disclosure header is required.
OPTIONAL_METADATA = ('recorded_at', 'revised_at', 'section_path', 'correction', 'source_path')

# Per-memory note preview bounds and the response-wide bound on every note block.
NOTES_PER_MEMORY_MAX = 2
NOTE_TEXT_PER_MEMORY_MAX = 512
NOTE_PREVIEWS_CHARS_MAX = 2_048


def focus_map(items: list[dict], focus: str) -> dict[str, list[int]]:
    """One reading map over the returned prefix; positions are never reranked.

    A role is evidence about the passage's type, not proof of an unstated
    prerequisite, cause, rationale or conflict. Historical slots use only the
    labels of their returned versions, never the current head's labels.
    """
    relevant = FOCUS_PROFILES[focus]['roles'] if focus != DEFAULT_FOCUS else FOCUS_VALUES[1:]
    result: dict[str, list[int]] = {}
    for position, item in enumerate(items, 1):
        rank = item.get('rank', position)
        passages = item.get('historical_versions') or [item]
        roles = set().union(*(strict_roles(passage) for passage in passages))
        for role in relevant:
            if role in roles:
                result.setdefault(role, []).append(rank)
        if any(passage.get('correction') for passage in passages):
            result.setdefault('corrected', []).append(rank)
    return result
