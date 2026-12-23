"""Sealed telemetry: envelope integrity and lossless archive rotation."""
from __future__ import annotations

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests._helpers.query_log import channel_status, read_query_entries

TEST_KEY = b'k' * 32
OTHER_KEY = b'x' * 32


def _pin_key(key: bytes = TEST_KEY) -> bytes:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(key)
    return key


def _entry(entry_id: str, query: str = 'deployment failure') -> dict:
    return {
        'id': entry_id,
        'ts': '2026-07-28T00:00:00.000Z',
        'tool': 'recall_memory',
        'query': query,
        'chunk_count': 0,
        'duration_ms': 1,
        'chunks': [],
    }


def test_sealed_line_roundtrip_and_tamper_rejection() -> None:
    from daecore.observability.telemetry_seal import (
        is_sealed_line,
        open_line,
        seal_line,
    )

    plaintext = json.dumps(_entry('q-1'))
    sealed = seal_line(plaintext, TEST_KEY)

    assert is_sealed_line(sealed)
    assert 'deployment failure' not in sealed
    assert open_line(sealed, TEST_KEY) == plaintext
    assert open_line(sealed, OTHER_KEY) is None
    assert open_line(sealed[:-4] + 'AAAA', TEST_KEY) is None
    assert open_line(plaintext, TEST_KEY) is None
    assert open_line(sealed, None) is None


def _sealed_by_0_3_12(plaintext: str) -> str:
    """A log line as versions up to 0.3.12 wrote it: sealed without compression."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = b'n' * 12
    return 'dtl1:' + base64.b64encode(
        nonce + AESGCM(TEST_KEY).encrypt(nonce, plaintext.encode(), b'daecore-telemetry-line-v1')).decode()


def test_older_uncompressed_lines_stay_readable_beside_new_ones_that_take_far_less_space(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        open_line,
        read_archive_segment_lines,
        seal_line,
    )

    _pin_key()
    chunk = {'source': 'docs', 'section_path': '## Deployment', 'score': 0.5, 'shown': 'computed_only'}
    entry = _entry('q-wide') | {'chunk_count': 40, 'chunks': [
        chunk | {'chunk_id': f'corp_{n:016x}', 'source_path': f'docs/guides/deployment-{n}.md'} for n in range(40)]}
    text = json.dumps(entry)
    old, new = _sealed_by_0_3_12(text), seal_line(text, TEST_KEY)
    assert open_line(old + '\n', TEST_KEY) == open_line(new + '\n', TEST_KEY) == text
    assert len(new) * 3 < len(old)

    path = tmp_path / 'queries.jsonl'
    path.write_text(f'{old}\n{new}\n', encoding='utf-8')
    segment = archive_sealed_segment(path, base_path=path)
    assert read_archive_segment_lines(segment) == [old, new]
    path.write_text(f'{new}\n{old}\n', encoding='utf-8')
    report = verify_event_logs(tmp_path, include_query_archive=True)
    assert (report.records_checked, {issue.code for issue in report.issues} & {'unreadable_sealed_line'}) == (4, set())


def test_a_line_opens_only_as_the_kind_it_was_sealed_as() -> None:
    """The prefix decides whether a record is unpacked, so the seal covers it."""
    from daecore.observability.telemetry_seal import open_line, seal_line

    new, old = seal_line('{}', TEST_KEY), _sealed_by_0_3_12('{}')
    assert open_line('dtl1:' + new[5:], TEST_KEY) is None
    assert open_line('dtl2:' + old[5:], TEST_KEY) is None


def _pin_none_key() -> None:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(None)


def test_append_recall_drops_event_when_no_key_is_available(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.observability import query_log

    _pin_none_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))

    entry_id = query_log.append_recall(
        tool='recall_memory',
        query='never plaintext',
        results=[],
        duration_ms=1.0,
        channel_status=channel_status(),
    )

    assert entry_id is None
    assert not path.exists()
    assert 'telemetry key unavailable' in capsys.readouterr().err


def test_append_recall_writes_only_sealed_lines(tmp_path, monkeypatch) -> None:
    from daecore.observability import query_log
    from daecore.observability.telemetry_seal import is_sealed_line

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))

    entry_id = query_log.append_recall(
        tool='recall_memory',
        query='content never rests plaintext',
        results=[],
        duration_ms=2.0,
        channel_status=channel_status(),
    )

    assert entry_id is not None
    raw = path.read_text(encoding='utf-8')
    assert 'content never rests plaintext' not in raw
    assert all(is_sealed_line(line) for line in raw.splitlines() if line.strip())
    entries, total = read_query_entries()
    assert total == 1
    assert entries[0]['query'] == 'content never rests plaintext'


def test_append_recall_drops_telemetry_when_sealing_crashes(
    tmp_path, monkeypatch, capsys,
) -> None:
    """A crypto-library failure must not escape into the recall response."""
    from daecore.observability import query_log

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))

    def _crash(_plaintext: str, _key: bytes) -> str:
        raise RuntimeError('crypto backend failed')

    monkeypatch.setattr(query_log, 'seal_line', _crash)

    entry_id = query_log.append_recall(
        tool='recall_memory',
        query='recall still succeeds',
        results=[],
        duration_ms=1.0,
        channel_status=channel_status(),
    )

    assert entry_id is None
    assert not path.exists()
    assert 'append failed' in capsys.readouterr().err


def test_rotation_archives_the_evicted_roll_instead_of_deleting(tmp_path) -> None:
    from daecore.observability.rotate import append_with_rotation
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        archive_segment_paths,
        open_line,
        read_archive_segment_lines,
        seal_line,
    )

    path = tmp_path / 'queries.jsonl'
    oldest = path.with_suffix('.jsonl.1')
    graduating = json.dumps(_entry('q-graduating'))
    oldest.write_text(seal_line(graduating, TEST_KEY) + '\n', encoding='utf-8')
    path.write_text('x' * 200 + '\n', encoding='utf-8')

    append_with_rotation(
        path,
        seal_line(json.dumps(_entry('q-live')), TEST_KEY) + '\n',
        max_bytes=64,
        max_rolls=1,
        on_evict=lambda old: archive_sealed_segment(old, base_path=path),
    )

    segments = archive_segment_paths(path)
    assert len(segments) == 1
    archived_lines = read_archive_segment_lines(segments[0])
    assert len(archived_lines) == 1
    assert open_line(archived_lines[0], TEST_KEY) == graduating
    # The former live file rotated into the .1 slot; nothing was lost.
    assert path.with_suffix('.jsonl.1').exists()


def test_failed_archival_keeps_the_roll_and_skips_rotation(
    tmp_path, capsys,
) -> None:
    from daecore.observability.rotate import append_with_rotation

    path = tmp_path / 'queries.jsonl'
    oldest = path.with_suffix('.jsonl.1')
    oldest.write_text('sealed-history\n', encoding='utf-8')
    path.write_text('x' * 200 + '\n', encoding='utf-8')

    def _refuse(_roll):
        raise RuntimeError('archive volume offline')

    append_with_rotation(
        path,
        'appended-line\n',
        max_bytes=64,
        max_rolls=1,
        on_evict=_refuse,
    )

    # Retention first: the roll survives, the live file grew past the
    # threshold, and the append itself still landed.
    assert oldest.read_text(encoding='utf-8') == 'sealed-history\n'
    assert path.read_text(encoding='utf-8').endswith('appended-line\n')
    assert 'archival failed' in capsys.readouterr().err


def test_archive_publication_is_content_addressed_and_idempotent(tmp_path) -> None:
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        archive_segment_paths,
        seal_line,
    )

    path = tmp_path / 'queries.jsonl'
    roll = tmp_path / 'roll.jsonl'
    content = seal_line(json.dumps(_entry('q-archived')), TEST_KEY) + '\n'
    roll.write_text(content, encoding='utf-8')

    first = archive_sealed_segment(roll, base_path=path)
    assert not roll.exists()
    assert first.read_text(encoding='utf-8') == content

    # A retry with the same bytes converges on the same archive member rather
    # than publishing a duplicate under a random name.
    roll.write_text(content, encoding='utf-8')
    second = archive_sealed_segment(roll, base_path=path)

    assert second == first
    assert not roll.exists()
    assert archive_segment_paths(path) == (first,)


@pytest.mark.parametrize('line,problem', [
    ('{"query":"plaintext"}', 'unsealed'), ('dtl2:not base64', 'malformed'), ('dtl2:QUJD', 'malformed'),
    ('dtl2:\u00e9', 'not a sealed'),
])
def test_archive_publication_refuses_unsealed_content(tmp_path, line, problem) -> None:
    from daecore.observability.telemetry_seal import (
        TelemetrySealError,
        archive_sealed_segment,
        archive_segment_paths,
        seal_line,
    )

    path = tmp_path / 'queries.jsonl'
    roll = tmp_path / 'roll.jsonl'
    roll.write_text(f'{seal_line("{}", TEST_KEY)}\n\n{line}\n', encoding='utf-8')

    with pytest.raises(TelemetrySealError, match=f'line 3 .*{problem}'):
        archive_sealed_segment(roll, base_path=path)

    assert roll.exists()
    assert archive_segment_paths(path) == ()


def test_archive_publish_failure_keeps_the_source_for_retry(
    tmp_path, monkeypatch,
) -> None:
    import daecore.observability.telemetry_seal as telemetry_seal
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        archive_segment_paths,
        seal_line,
    )

    path = tmp_path / 'queries.jsonl'
    roll = tmp_path / 'roll.jsonl'
    roll.write_text(
        seal_line(json.dumps(_entry('q-archived')), TEST_KEY) + '\n',
        encoding='utf-8',
    )

    def _sharing_violation(_source, _target, **_kwargs) -> None:
        raise PermissionError('sharing violation')

    monkeypatch.setattr(telemetry_seal.os, 'replace', _sharing_violation)

    with pytest.raises(PermissionError, match='sharing violation'):
        archive_sealed_segment(roll, base_path=path)

    assert roll.exists()
    assert archive_segment_paths(path) == ()


def test_include_archive_refuses_partial_results_when_a_segment_is_unreadable(
    tmp_path, monkeypatch,
) -> None:
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        seal_line,
    )

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    roll = tmp_path / 'graduating-roll.jsonl'
    first = seal_line(json.dumps(_entry('q-archived-1')), TEST_KEY)
    second = seal_line(json.dumps(_entry('q-archived-2')), TEST_KEY)
    roll.write_text(
        first + '\n' + second + '\n',
        encoding='utf-8',
    )
    segment = archive_sealed_segment(roll, base_path=path)
    # Each surviving envelope still authenticates; only the segment hash can
    # detect that a complete retained record disappeared.
    segment.write_text(first + '\n', encoding='utf-8')

    from daecore.observability.semconv import verify_event_logs

    report = verify_event_logs(tmp_path, include_query_archive=True)
    assert not report.ok and report.records_checked == 0
    assert [(issue.code, issue.file) for issue in report.issues] == [('unreadable_archive_segment', segment.name)]


def test_a_roll_archived_during_the_listing_is_counted_exactly_once(tmp_path, monkeypatch):
    from daecore.observability import semconv, telemetry_seal
    from daecore.observability.rotate import append_with_rotation

    _pin_key()
    path = tmp_path / 'queries.jsonl'

    def write(number):
        line = telemetry_seal.seal_line(json.dumps(_entry(f'q-{number}')), TEST_KEY)
        append_with_rotation(path, line + '\n', max_bytes=len(line) + 1, lock_timeout_seconds=0,
                             on_evict=lambda roll: telemetry_seal.archive_sealed_segment(roll, base_path=path))

    # Keep the live file and three rolls full before the next append.
    for number in range(4):
        write(number)
    list_archives = telemetry_seal.archive_segment_paths

    def graduate_during_listing(base):
        paths = list_archives(base)
        if not paths:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(write, 4).result()
        return paths

    monkeypatch.setattr(telemetry_seal, 'archive_segment_paths', graduate_during_listing)
    report = semconv.verify_event_logs(tmp_path, include_query_archive=True)
    assert len(list_archives(path)) == 1
    assert report.ok and report.records_checked == report.files_checked == 5


def test_archive_verification_keeps_one_snapshot_without_blocking_rotation(
    tmp_path, monkeypatch,
) -> None:
    from daecore.observability import semconv, telemetry_seal
    from daecore.observability.telemetry_seal import (
        archive_sealed_segment,
        seal_line,
    )
    from daecore.path_lock import serialized_path

    _pin_key()
    path = tmp_path / 'queries.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(path))
    archived = _entry('q-archived')
    archived['ts'] = '2026-07-27T00:00:00.000Z'
    live = {**archived, 'id': 'q-live', 'ts': '2026-07-28T00:00:00.000Z', 'chunk_count': 'invalid'}
    roll = tmp_path / 'graduating-roll.jsonl'
    roll.write_text(
        seal_line(json.dumps(archived), TEST_KEY) + '\n',
        encoding='utf-8',
    )
    archive_sealed_segment(roll, base_path=path)
    path.write_text(
        seal_line(json.dumps(live), TEST_KEY) + '\n',
        encoding='utf-8',
    )
    baseline = semconv.verify_event_logs(tmp_path, include_query_archive=True)
    assert not baseline.ok and len(baseline.issues) == 1

    reader_entered_archive = threading.Event()
    release_reader = threading.Event()
    writer_acquired_lock = threading.Event()
    real_read_segment = telemetry_seal.read_archive_segment_lines

    def _blocked_read(segment):
        reader_entered_archive.set()
        assert release_reader.wait(2)
        return real_read_segment(segment)

    monkeypatch.setattr(telemetry_seal, 'read_archive_segment_lines', _blocked_read)

    def _graduate_live() -> None:
        with serialized_path(path):
            writer_acquired_lock.set()
            archive_sealed_segment(path, base_path=path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        read_future = pool.submit(semconv.verify_event_logs, tmp_path, include_query_archive=True)
        assert reader_entered_archive.wait(2)
        write_future = pool.submit(_graduate_live)
        assert writer_acquired_lock.wait(2)
        write_future.result(timeout=2)
        release_reader.set()
        report = read_future.result(timeout=2)

    assert report.records_checked == 2 and report.files_checked == 2
    # Omitting the captured live row or reading its new archive twice changes this verdict.
    assert report.issues == baseline.issues


def test_archive_verification_releases_each_segment_before_reading_the_next(tmp_path, monkeypatch):
    import weakref

    from daecore.observability import telemetry_seal
    from daecore.observability.semconv import verify_event_logs

    _pin_key()
    base = tmp_path / 'queries.jsonl'
    for segment in range(5):
        roll = tmp_path / 'graduate.jsonl'
        roll.write_text(''.join(telemetry_seal.seal_line(json.dumps(_entry(f'q-{segment}-{row}')), TEST_KEY) + '\n'
                                for row in range(3)), encoding='utf-8')
        telemetry_seal.archive_sealed_segment(roll, base_path=base)
    read = telemetry_seal.read_archive_segment_lines
    retained = []

    class Line(str):
        pass

    def observed(path):
        # The consumer can still hold its last loop value, but not a prior segment.
        assert sum(reference() is not None for reference in retained) <= 1
        lines = [Line(line) for line in read(path)]
        retained.extend(weakref.ref(line) for line in lines)
        return lines

    monkeypatch.setattr(telemetry_seal, 'read_archive_segment_lines', observed)
    report = verify_event_logs(tmp_path, include_query_archive=True)
    assert report.ok and report.records_checked == 15 and report.files_checked == 5
    assert all(reference() is None for reference in retained)
