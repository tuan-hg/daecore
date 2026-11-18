"""Bounded descriptive model provenance, never an authorization credential."""
from __future__ import annotations

import unicodedata
from copy import deepcopy

MODEL_ATTRIBUTION_KEY = 'model_attribution'
MODEL_NAME_MAX = 200

# Filters and groups compare models by this key: ASCII case and the separators
# `-`, `_`, `.` and space are ignored, so one model declared in several
# spellings, such as "Claude Opus 5.5" and "claude-opus-5-5", meets itself.
# Stored values keep the spelling they were declared with.
_MODEL_KEY_TABLE = str.maketrans(
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz', '-_. ',
)


def model_key(value: str) -> str:
    return value.translate(_MODEL_KEY_TABLE)


def model_key_sql(expression: str) -> str:
    """The same key in SQL; SQLite's ``lower`` folds ASCII case only, as ``model_key`` does."""
    return f"lower(replace(replace(replace(replace({expression}, '-', ''), '_', ''), '.', ''), ' ', ''))"


def model_name(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('model must be a string or null')
    if any(unicodedata.category(char) == 'Cc' for char in value):
        raise ValueError('model must not contain control characters')
    value = value.strip()
    if not value:
        raise ValueError('model must name the authoring model, or be null when it is unknown')
    if len(value) > MODEL_NAME_MAX:
        raise ValueError(f'model must be at most {MODEL_NAME_MAX} characters')
    return value


def validate_host_report(value: object) -> dict:
    """Validate a report attached to one call; host labels are not attestation."""
    fields = {'host', 'basis', 'model', 'session_id', 'turn_id', 'agent_id', 'tool_call_id'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('host model report has an invalid shape')
    # The contract describes evidence, not a vendor/model pairing. Another
    # harness can supply the same per-call report without changing storage or
    # the resolver, and a Claude-compatible harness may use any model family.
    if (not isinstance(value['basis'], str)
            or value['basis'] not in {'execution_step', 'assistant_message'}):
        raise ValueError('unsupported host model evidence')
    if value['model'] is None or model_name(value['model']) != value['model']:
        raise ValueError('host model report must name an exact model')
    for key in ('host', 'session_id', 'turn_id', 'agent_id', 'tool_call_id'):
        part = value[key]
        if part is None and key in {'agent_id', 'turn_id'}:
            continue
        if (not isinstance(part, str) or not part or part != part.strip()
                or len(part) > 200 or any(unicodedata.category(c) == 'Cc' for c in part)):
            raise ValueError(f'invalid host model {key}')
    if value['basis'] == 'execution_step' and value['turn_id'] is None:
        raise ValueError('execution-step model evidence must identify its generating turn')
    return dict(value)


def validate_model_attribution(value: object, *, model: str | None) -> dict:
    """Old events omit this optional evidence; new events retain it unchanged."""
    if not isinstance(value, dict):
        raise ValueError('model attribution must be an object')
    fields = {'source', 'declared_model'}
    source = value.get('source')
    if source == 'host_reported':
        fields.add('host_report')
    if set(value) != fields:
        raise ValueError('model attribution has an invalid shape')
    declared = model_name(value['declared_model'])
    if declared != value['declared_model']:
        raise ValueError('declared model evidence must be normalized')
    if source == 'host_reported':
        effective = validate_host_report(value['host_report'])['model']
    elif source == ('unknown' if declared is None else 'caller_declared'):
        effective = declared
    else:
        raise ValueError('invalid model attribution source')
    if model != effective:
        raise ValueError('event model disagrees with its attribution evidence')
    return deepcopy(value)


def validate_event_attribution(metadata: dict) -> None:
    if MODEL_ATTRIBUTION_KEY in metadata:
        if 'model' not in metadata:
            raise ValueError('model attribution requires an event model field')
        validate_model_attribution(metadata[MODEL_ATTRIBUTION_KEY], model=metadata['model'])


def validate_writer_evidence(metadata: dict) -> None:
    """Check the writer fields retained for one decision. Older decisions may lack some or all fields."""
    from daecore.memory.records.authorship import ATTRIBUTION_FIELDS

    if not isinstance(metadata, dict) or set(metadata).difference((*ATTRIBUTION_FIELDS, MODEL_ATTRIBUTION_KEY)):
        raise ValueError('unknown decision author fields')
    if any(metadata.get(key) is not None and not isinstance(metadata[key], str) for key in ATTRIBUTION_FIELDS):
        raise ValueError('a decision author field must be text or null')
    validate_event_attribution(metadata)
