"""What a stored classifier label means to a reader.

Every reader of labels comes here: whether a label is current, which labels it
carries, how it orders them and how a focus reads them. Nothing here runs a
model. The pinned thresholds and the contract identity belong to the model
role, and this module is the one reader of them, so a better model changes what
these functions return without changing any caller. Labels describe evidence;
they never decide ranking, trust, lifecycle or selection.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, TypedDict

# Selectors answered by the optional classifier; they never decide erasure membership.
LABEL_FILTER_KEYS = frozenset({'label', 'strict', 'scored'})


def _pin():
    """The pinned model's identity and contract cut."""
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    return CLASSIFIER_BUNDLE


def current_contract() -> str | None:
    """The contract digest labels must carry to be current; None when no classifier can run."""
    from daecore.inference.roles import classifier

    return classifier.current_contract()


def strict_labels() -> tuple[str, ...]:
    """Every label the contract cut can give, in report order."""
    return (*_pin().contract_tau, 'observation')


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


def qualified_posteriors(item: dict) -> dict | None:
    """One authority for complete, finite scores from the current model."""
    values = item.get('facet_posteriors')
    tau_version = item.get('tau_version')
    if (item.get('classifier_version') != _pin().classifier_version
            or not isinstance(tau_version, str) or not tau_version
            or not isinstance(values, dict)
            or any(not isinstance(values.get(role), int | float)
                   or isinstance(values[role], bool)
                   or not 0 <= values[role] <= 1
                   for role in _pin().contract_tau)):
        return None
    return values


def strong_facets(item: dict) -> list[str] | None:
    """The facet labels the contract cut gives one classified item.

    None when the item carries no qualified posteriors from the pinned
    classifier, so a reader cannot say what the strict cut would label
    it; ``['observation']`` when it is qualified and clears no facet.
    """
    values = qualified_posteriors(item)
    if values is None:
        return None
    return sorted(role for role, threshold in _pin().contract_tau.items()
                  if values[role] >= threshold) or ['observation']


def evidence_roles(item: dict) -> list[str] | None:
    """Current contract labels, strongest stored score first; unknown stays null."""
    values = qualified_posteriors(item)
    if values is None:
        return None
    roles = [role for role, threshold in _pin().contract_tau.items()
             if values[role] >= threshold]
    return sorted(roles, key=lambda role: (-values[role], role)) or ['observation']


def strict_roles(item: dict) -> list[str]:
    values = qualified_posteriors(item)
    return ([] if values is None else
            sorted(role for role, threshold in _pin().contract_tau.items() if values[role] >= threshold))


def broadly_labeled(item: dict, role: str) -> bool:
    """Whether the current classifier's broader, recall-leaning stored labels
    name ``role`` for this passage."""
    labels = item.get('content_types')
    return (qualified_posteriors(item) is not None and isinstance(labels, list | tuple)
            and role in labels and all(label in (*FOCUS_VALUES[1:], 'observation') for label in labels))


def focus_strength(item: dict, focus: str) -> float | None:
    """The stored score of a focus the broader labels name.

    Without the label in the item's strict labels, this is a possible match.
    """
    if focus == DEFAULT_FOCUS or not broadly_labeled(item, focus):
        return None
    return round(float(item['facet_posteriors'][focus]), 2)


class ClassificationState(str, Enum):
    """Whether a record's text is labeled by the current classifier.

    ``COMPLETE`` means a label exists for its exact text under the current
    classifier contract; ``PENDING`` means labeling has not reached it yet;
    ``UNAVAILABLE`` means no classifier is staged.
    """

    COMPLETE = "complete"
    PENDING = "pending"
    UNAVAILABLE = "unavailable"


def classification_state(*, contract: str | None, labeled: bool) -> ClassificationState:
    """Classify the read's exact input under its captured inference contract."""
    if contract is None:
        return ClassificationState.UNAVAILABLE
    return ClassificationState.COMPLETE if labeled else ClassificationState.PENDING


def label_payload(store, digest: bytes, *, contract: str | None) -> dict[str, Any]:
    """Optional labels for display; a failed read cannot invent a negative label."""
    labels = {}
    readable = contract is None
    if contract is not None and store is not None:
        try:
            labels = store.facet_labels([digest], contract=contract)
            readable = True
        except Exception:  # noqa: BLE001 -- display still returns the exact evidence with unknown labels
            pass
    label = labels.get(digest)
    return {
        'content_types': list(label.content_types) if label is not None else None,
        'facet_posteriors': dict(label.posteriors) if label is not None else None,
        'classifier_version': label.classifier_version if label is not None else None,
        'tau_version': label.tau_version if label is not None else None,
        'classification': classification_state(contract=contract, labeled=label is not None).value if readable else None,
    }


def scored_sql(*, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr) -> tuple[str, list[Any]]:
    """SQL for complete numeric scores on a current-contract label.

    The caller first selects the full inference contract. These checks keep
    the SQL cut consistent with ``strong_facets`` on the displayed scores.
    Never null, so its negation selects exactly the rows it excludes.
    """
    # json_type preserves the distinction between numbers and JSON booleans,
    # which json_extract alone loses. The inclusive range excludes nonfinite
    # values; COALESCE makes missing scores false even under NOT.
    qualified = ' AND '.join(
        f"({posterior_type_expr(role)} IN ('integer', 'real') AND {posterior_expr(role)} BETWEEN 0 AND 1)"
        for role in _pin().contract_tau
    )
    return (
        f"COALESCE(({version_expr} = ? AND typeof({tau_expr}) = 'text' AND {tau_expr} <> '' AND {qualified}), 0)",
        [_pin().classifier_version],
    )


def strong_facet_sql(
    facet: str, *, version_expr: str, tau_expr: str, posterior_expr, posterior_type_expr,
) -> tuple[str, list[Any]]:
    """SQL for the contract cut of one facet over a scored row.

    ``observation`` is a scored row that clears no facet.
    ``posterior_expr(role)`` renders one stored posterior.
    """
    thresholds = _pin().contract_tau
    scored, params = scored_sql(version_expr=version_expr, tau_expr=tau_expr, posterior_expr=posterior_expr,
                                 posterior_type_expr=posterior_type_expr)
    if facet == 'observation':
        clears = ' OR '.join(f'{posterior_expr(role)} >= ?' for role in thresholds)
        return f'({scored} AND NOT ({clears}))', [*params, *thresholds.values()]
    return f'({scored} AND {posterior_expr(facet)} >= ?)', [*params, thresholds[facet]]


def label_expressions(alias: str = 'label') -> dict:
    """The score columns of a label already selected under the current contract."""
    return {
        'version_expr': f'{alias}.classifier_version',
        'tau_expr': f'{alias}.tau_version',
        'posterior_expr': lambda role: f"json_extract({alias}.posteriors, '$.{role}')",
        'posterior_type_expr': lambda role: f"json_type({alias}.posteriors, '$.{role}')",
    }


__all__ = [
    'DEFAULT_FOCUS',
    'FOCUS_PROFILES',
    'FOCUS_VALUES',
    'LABEL_FILTER_KEYS',
    'ClassificationState',
    'FocusProfile',
    'attach_label',
    'broadly_labeled',
    'classification_state',
    'current_contract',
    'evidence_roles',
    'focus_strength',
    'label_expressions',
    'label_payload',
    'qualified_posteriors',
    'scored_sql',
    'strict_labels',
    'strict_roles',
    'strong_facet_sql',
    'strong_facets',
]
