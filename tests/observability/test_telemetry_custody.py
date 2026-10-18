"""Telemetry reads and archival never follow substituted storage aliases."""
import hashlib
import os

import pytest

from daecore.observability.rotate import read_rotated_lines
from daecore.observability.telemetry_seal import (
    ARCHIVE_SEGMENT_SUFFIX,
    TelemetrySealError,
    archive_dir,
    archive_sealed_segment,
    seal_line,
)


@pytest.mark.parametrize('suffix', ['', '.1'])
def test_rotated_read_refuses_a_hard_link_to_another_file(tmp_path, suffix):
    protected = tmp_path / 'protected'
    protected.write_text('private outside content\n', encoding='utf-8')
    log = tmp_path / 'events.jsonl'
    os.link(protected, tmp_path / (log.name + suffix))
    with pytest.raises(OSError, match='regular file'):
        read_rotated_lines(log)
    assert protected.read_text() == 'private outside content\n'


def test_archival_refuses_a_redirected_archive_directory(tmp_path):
    log, roll, outside = tmp_path / 'queries.jsonl', tmp_path / 'roll', tmp_path / 'outside'
    outside.mkdir()
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(outside), str(archive_dir(log)))
    else:
        archive_dir(log).symlink_to(outside, target_is_directory=True)
    content = (seal_line('private query', b'k' * 32) + '\n').encode()
    roll.write_bytes(content)
    with pytest.raises((OSError, TelemetrySealError)):
        archive_sealed_segment(roll, base_path=log)
    assert roll.read_bytes() == content
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize('linked', ['source', 'existing-archive'])
def test_archival_refuses_linked_sources_and_duplicate_targets(tmp_path, linked):
    log, roll, protected = tmp_path / 'queries.jsonl', tmp_path / 'roll', tmp_path / 'protected'
    content = (seal_line('private query', b'k' * 32) + '\n').encode()
    protected.write_bytes(content)
    if linked == 'source':
        os.link(protected, roll)
    else:
        roll.write_bytes(content)
        archive_dir(log).mkdir()
        target = archive_dir(log) / (hashlib.sha256(content).hexdigest() + ARCHIVE_SEGMENT_SUFFIX)
        os.link(protected, target)
    with pytest.raises((OSError, TelemetrySealError)):
        archive_sealed_segment(roll, base_path=log)
    assert roll.read_bytes() == protected.read_bytes() == content


@pytest.mark.parametrize('suffix', ['', '.1'])
def test_archive_inclusive_query_read_refuses_linked_ring_segment(tmp_path, monkeypatch, suffix):
    import json

    from daecore.observability import telemetry_seal
    from daecore.observability.semconv import verify_event_logs

    log, protected = tmp_path / 'queries.jsonl', tmp_path / 'protected'
    key = b'k' * 32
    content = (seal_line(json.dumps({'id': 'q-outside', 'ts': '2026-10-13T00:00:00Z',
                                    'query': 'outside history', 'chunks': []}), key) + '\n').encode()
    protected.write_bytes(content)
    os.link(protected, tmp_path / (log.name + suffix))
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(log))
    monkeypatch.setattr(telemetry_seal, 'telemetry_key', lambda: key)
    report = verify_event_logs(tmp_path, include_query_archive=True)
    assert not report.ok and report.records_checked == 0
    assert [issue.code for issue in report.issues] == ['read_error']
    assert 'regular file' in report.issues[0].message
    assert protected.read_bytes() == content


@pytest.mark.parametrize('kind', ['live', 'roll', 'archive'])
@pytest.mark.parametrize('after_plan', [False, True])
def test_deep_event_identity_refuses_linked_segments(tmp_path, kind, after_plan):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )

    base = tmp_path / 'queries.jsonl'
    if kind == 'archive':
        archive_dir(base).mkdir()
        path = archive_dir(base) / ('a' * 64 + ARCHIVE_SEGMENT_SUFFIX)
    else:
        path = tmp_path / ('daemon_events.jsonl' + ('.1' if kind == 'roll' else ''))
    path.write_bytes(b'owned test history\n')
    health = next(h for h in build_builtin_catalog().health_contracts.values()
                  if h.provider_id == 'observability.event-schema.provider')
    provider = EventSchemaCampaignProvider(EventSchemaProvider(tmp_path), tmp_path)
    if after_plan:
        provider.plan(health)
    os.link(path, tmp_path / 'outside-link')
    with pytest.raises(OSError, match='regular file'):
        if after_plan:
            provider.identity_digest(health)
        else:
            provider.plan(health)
