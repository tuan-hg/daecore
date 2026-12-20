"""Malformed delivery statuses must leave the rest of the sealed log readable."""

from __future__ import annotations

import json

import pytest

from daecore.observability.semconv import verify_event_logs
from daecore.observability.telemetry_seal import (
    archive_sealed_segment,
    configure_telemetry_key,
    seal_line,
)
from tests._helpers.query_log import channel_status


def _row(shown, key):
    entry = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'result_schema_version': 2,
        'tool': 'recall',
        'query': 'deployment failure',
        'chunk_count': 1,
        'duration_ms': 1,
        'chunks': [{'chunk_id': 'c1', 'source': 'docs', 'shown': shown}],
        'channel_status': channel_status(corpus=1),
    }
    return seal_line(json.dumps(entry), key) + '\n'


@pytest.mark.parametrize('shown', [[], {}, None, 1, 'unknown'])
@pytest.mark.parametrize('archived', [False, True])
def test_bad_status_reports_its_location_and_continues(tmp_path, shown, archived):
    key = b'k' * 32
    configure_telemetry_key(key)
    path = tmp_path / 'queries.jsonl'
    bad = _row(shown, key)
    good = _row('delivered', key)
    if archived:
        roll = tmp_path / 'queries.jsonl.1'
        roll.write_text(bad, encoding='utf-8')
        source = archive_sealed_segment(roll, base_path=path)
        path.write_text(good, encoding='utf-8')
        assert verify_event_logs(tmp_path).ok
    else:
        source = path
        path.write_text(bad + good, encoding='utf-8')

    report = verify_event_logs(tmp_path, include_query_archive=archived)
    assert report.records_checked == 2
    assert [(i.file, i.line, i.code, i.field) for i in report.issues] == [
        (source.name, 1, 'invalid_value', 'chunks[0].shown'),
        (source.name, 1, 'count_mismatch', 'chunk_count'),
        (source.name, 1, 'count_mismatch', 'channel_status.corpus.delivered_rows'),
    ]
