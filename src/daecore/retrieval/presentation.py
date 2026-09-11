"""Small, factual evidence labels shared by readable and structured recall."""
import math
from html import escape
from typing import NotRequired, TypedDict


# Focus is caller-declared PRESENTATION intent. It selects headings and cue
# emphasis only: it never changes the query, candidates, scores, order,
# delivered identities, or evidence excerpts. Omitted focus becomes `general`.
class FocusProfile(TypedDict):
    heading: str
    guide: str
    roles: tuple[str, ...]


FOCUS_PROFILES: dict[str, FocusProfile] = {
    'general': {
        'roles': (),
        'heading': 'Relevant evidence',
        'guide': 'Use the evidence and its source; labels and past use do not establish truth.',
    },
    'decision': {
        'roles': ('decision', 'constraint'),
        'heading': 'Choices and rationale',
        'guide': (
            'Read for the choice, stated reasons and alternatives. Check correction history when an earlier decision matters.'
        ),
    },
    'constraint': {
        'roles': ('constraint',),
        'heading': 'Applicable requirements',
        'guide': 'Check what the requirement applies to, its source and exceptions before treating it as binding.',
    },
    'mechanism': {
        'roles': ('mechanism', 'trap'),
        'heading': 'Mechanism and behavior',
        'guide': 'Trace inputs, behavior and dependencies. Trap labels point to passages that may describe failure conditions.',
    },
    'procedure': {
        'roles': ('procedure', 'constraint', 'trap'),
        'heading': 'Procedure and steps',
        'guide': (
            'Read prerequisites, steps, checks and recovery in the source order. Constraint and trap labels flag related conditions, not verified instructions.'
        ),
    },
    'trap': {
        'roles': ('trap', 'mechanism', 'procedure'),
        'heading': 'Failures and mitigations',
        'guide': (
            'Separate trigger, symptom and cause from the documented fix. Mechanism and procedure labels mark related explanations or actions.'
        ),
    },
}
DEFAULT_FOCUS = 'general'
FOCUS_VALUES: tuple[str, ...] = tuple(FOCUS_PROFILES)

class PresentedEvidence(TypedDict):
    rank: int | str
    reference: str
    kind: str
    source_path: NotRequired[str]
    section_path: NotRequired[str]
    recorded_at: NotRequired[str]
    revised_at: NotRequired[str]
    annotations: NotRequired[int]
    corrected: NotRequired[bool]
    best_available: NotRequired[bool]
    shortened: NotRequired[bool]
    historical_versions: NotRequired[int]
    metadata_omitted: NotRequired[bool]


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
    if (item.get('classifier_version') != CLASSIFIER_BUNDLE.classifier_version
            or not item.get('tau_version')
            or not isinstance(values, dict)
            or any(not isinstance(values.get(role), int | float)
                   or isinstance(values[role], bool)
                   or not math.isfinite(values[role]) or not 0 <= values[role] <= 1
                   for role in CLASSIFIER_BUNDLE.contract_tau)):
        return None
    return values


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
    result: PresentedEvidence = {'rank': rank, 'reference': reference, 'kind': evidence_kind(reference)}
    if item.get('historical_versions'):
        result['historical_versions'] = len(item['historical_versions'])
    for flag, present in (
        ('corrected', bool(item.get('correction'))),
        ('best_available', item.get('usefulness_probability') is not None and item.get('selection_confident') is not True),
        ('shortened', not item.get('excerpt_exact', True)),
    ):
        if present:
            result[flag] = True
    for field, limit in (('source_path', 160), ('section_path', 120)):
        if field == 'section_path' and focus == DEFAULT_FOCUS:
            continue
        value = item.get(field)
        if value:
            value = ' '.join(str(value).split())
            if len(value) > limit:
                value = value[:limit - 1] + '…'
                result['metadata_omitted'] = True
            result[field] = value
    if focus in {'decision', 'constraint', 'trap'}:
        if result['kind'] != 'corpus' and item.get('created_at'):
            result['recorded_at'] = str(item['created_at'])[:10]
        if item.get('revised_at'):
            revised = str(item['revised_at'])[:10]
            if revised != result.get('recorded_at'):
                result['revised_at'] = revised
        if item.get('annotations_summary'):
            result['annotations'] = len(item['annotations_summary'])
    return result


def metadata_lines(item: PresentedEvidence) -> list[str]:
    """Optional facts only; the evidence block owns its reference and warnings."""
    lines = []
    location = [item[key] for key in ('source_path', 'section_path') if item.get(key)]
    if location:
        lines.append('Source: ' + ' › '.join(location))
    facts = []
    for key, label in (('recorded_at', 'recorded'), ('revised_at', 'revised')):
        if item.get(key):
            facts.append(f'{label} {item[key]}')
    if item.get('annotations'):
        facts.append(f"{item['annotations']} attached note(s)")
    if facts:
        lines.append(' · '.join(facts))
    return [escape(line, quote=False) for line in lines]


# Removal order sacrifices secondary labels before the primary source citation.
OPTIONAL_METADATA = ('annotations', 'recorded_at', 'revised_at', 'section_path', 'source_path')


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


def focus_map_lines(mapping: dict[str, list[int]], focus: str, coverage: FocusCoverage | None = None) -> list[str]:
    lines = []
    if mapping:
        lines.append('Reading map: ' + ' · '.join(
            f"{role}: {', '.join(f'#{rank}' for rank in ranks)}" for role, ranks in mapping.items()))
    if focus != DEFAULT_FOCUS and focus not in mapping:
        state = coverage['state'] if coverage else 'not_identified'
        if state == 'outside_returned':
            count = coverage['candidates']['strong']
            lines.append(f'{count} candidates had a strong {focus} label outside the returned results; the label alone does not establish relevance.')
        elif state == 'possible':
            lines.append(f'The broader classifier threshold identifies possible {focus} evidence; no strong label cleared the stricter threshold.')
        elif state == 'unclassified':
            lines.append(f'{focus.capitalize()} coverage is unknown: some passages lack usable classifier labels.')
        else:
            lines.append(f'No confident {focus} label identified in these results; this does not establish absence.')
    return lines
