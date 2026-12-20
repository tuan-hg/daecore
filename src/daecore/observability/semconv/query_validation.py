"""Check query delivery counts and channel claims against the recorded rows."""

from __future__ import annotations

from .schemas import QUERY_RESULT_SCHEMA_VERSION


def validate_query(record, issue):
    version = record.get('result_schema_version')
    chunks = record.get('chunks')
    if (
        type(version) is not int
        or version != QUERY_RESULT_SCHEMA_VERSION
        or not isinstance(chunks, list)
    ):
        return []
    issues = []

    def add(code, message, field_name):
        issues.append(issue(code, message, field_name))

    delivered, computed = _count_chunks(chunks, add)
    if record.get('chunk_count') != sum(delivered.values()):
        add(
            'count_mismatch',
            "field 'chunk_count' must equal the number of delivered chunks",
            'chunk_count',
        )
    status = record.get('channel_status')
    if not isinstance(status, dict):
        add('missing_field', "query schema v2 requires field 'channel_status'", 'channel_status')
        return issues
    for channel in ('corpus', 'memory'):
        _check_channel(status.get(channel), channel, (delivered[channel], computed[channel]), add)
    return issues


def _count_chunks(chunks, add):
    delivered = {'corpus': 0, 'memory': 0}
    computed = {'corpus': 0, 'memory': 0}
    for index, chunk in enumerate(chunks):
        field = f'chunks[{index}]'
        if not isinstance(chunk, dict):
            add('invalid_type', f"field '{field}' must be dict", field)
            continue
        shown = chunk.get('shown')
        if shown not in ('delivered', 'computed_only'):
            add(
                'invalid_value',
                f"field '{field}.shown' must be 'delivered' or 'computed_only'",
                f'{field}.shown',
            )
            continue
        memory = (
            isinstance(chunk.get('memory_id'), str) or chunk.get('source') == 'generated_memory'
        )
        target = computed if shown == 'computed_only' else delivered
        target['memory' if memory else 'corpus'] += 1
    return delivered, computed


def _check_counts(status, field, observed, add):
    for key, count in zip(('delivered_rows', 'computed_only_rows'), observed, strict=True):
        value = status.get(key)
        name = f'{field}.{key}'
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            add('invalid_type', f"field '{name}' must be a non-negative int", name)
        elif value != count:
            add('count_mismatch', f"field '{name}' does not match logged chunks", name)


def _check_channel(status, channel, observed, add):
    field = f'channel_status.{channel}'
    if not isinstance(status, dict):
        add('missing_field', f"query schema v2 requires field '{field}'", field)
        return
    _check_counts(status, field, observed, add)
    attempted = status.get('attempted')
    if not isinstance(attempted, bool):
        add('invalid_type', f"field '{field}.attempted' must be bool", f'{field}.attempted')
    elif not attempted and any(observed):
        add(
            'invalid_value',
            f"field '{field}.attempted' cannot be false when rows exist",
            f'{field}.attempted',
        )
    if not isinstance(status.get('degraded'), bool):
        add('invalid_type', f"field '{field}.degraded' must be bool", f'{field}.degraded')
    reason = status.get('degradation_reason')
    if reason is not None and not isinstance(reason, str):
        add(
            'invalid_type',
            f"field '{field}.degradation_reason' must be str",
            f'{field}.degradation_reason',
        )
