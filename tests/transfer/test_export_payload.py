"""Export files carry complete, authenticated member sequences."""
import errno
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import date
from functools import partial
from itertools import islice

import pytest

from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operation_files import publication
from daecore.operation_files.work_area import WorkArea
from daecore.transfer import contracts, members
from daecore.transfer.contracts import TransferRefusal
from daecore.transfer.export_file import (
    HEADER_BYTES,
    ExportCode,
    ExportFileReader,
)
from daecore.transfer.export_payload import (
    ExportManifest,
    export_destinations,
    read_export_payload,
    write_export_payload,
)
from tests._helpers.records import make_record
from tests.transfer._job_inputs import manifest_for, record_and_event, writer_for


@contextmanager
def transaction(db, directory, _manifest, _header):
    with db:
        yield directory, lambda line: db.execute('INSERT INTO staged VALUES (?)', (line,))


def intake(path, code, db):
    with path.open('rb') as stream:
        reader = ExportFileReader(stream)
        reader.unlock(code)
        return read_export_payload(reader, stage=partial(transaction, db, path.parent))


def test_export_round_trip_across_split_manifest_and_utf8(tmp_path):
    code = ExportCode.generate()
    lines = record_and_event()
    manifest = replace(manifest_for(lines, records=1, preserved_records=1, events=1), device_label='界' * 255)
    plaintext = manifest.line() + b''.join(lines)
    assert len(manifest.line()) > 1024
    assert any(plaintext[pos] & 0xC0 == 0x80 for pos in range(1024, len(plaintext), 1024))
    path = tmp_path / 'move.daecore'
    with path.open('xb') as stream:
        write_export_payload(writer_for(stream, code), manifest, iter(lines))
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE staged(line BLOB)')
        received, facts = intake(path, code, db)
        assert received == manifest
        assert len(facts.incarnations) == len(facts.timeline) == 1
        assert [row[0] for row in db.execute('SELECT line FROM staged ORDER BY rowid')] == lines


def test_snapshot_file_proves_native_conversion_absorption_and_correction(homes, tmp_path):
    import secrets

    from daecore.config import load_config
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.time_utils import utc_now
    from daecore.transfer.snapshot import capture_source_snapshot

    seeded = homes.seed_source()
    homes.add_native_records([seeded['records'][0].content], seeded=seeded)
    homes.supersede_on_source(seeded['records'][-1].id, 'Use the revised procedure.')
    path = tmp_path / 'memories.daecore'
    code = ExportCode.generate()
    with homes.as_source():
        config = load_config()
        master = bytes(resolve_master(config=config, home=homes.source).key)
        snapshot = capture_source_snapshot(
            config, export_id=secrets.token_hex(16), created_at=utc_now(),
            staging_path=tmp_path / 'snapshot.enc', transfer_key=derive_transfer_key(master), master_key=master,
        )
        with closing(snapshot.staging), path.open('xb') as stream:
            manifest = ExportManifest.for_snapshot(snapshot, device_label='home')
            write_export_payload(writer_for(stream, code), manifest, snapshot.member_lines())

    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE staged(line BLOB)')
        received, facts = intake(path, code, db)
        assert received == manifest
        assert len(facts.incarnations) == received.counts['records'] == 5
        assert received.counts['preserved_records'] == 4
        assert received.counts['converted_native_records'] == 2
        assert received.counts['combined_native_duplicates'] == 1
        assert received.counts['corrections'] == 1
        assert sum(received.counts[k] for k in ('records', 'events', 'corrections')) == db.total_changes


def assert_refused(tmp_path, plaintext, expected, *, cut=None, staged_prefix=False):
    path = tmp_path / 'file.daecore'
    secret = ExportCode.generate()
    with path.open('xb') as stream:
        writer = writer_for(stream, secret)
        writer.write(plaintext)
        writer.finish()
    if cut is not None:
        with path.open('rb+') as stream:
            length = stream.seek(0, 2)
            stream.truncate(cut(length))
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE staged(line BLOB)')
        with pytest.raises(TransferRefusal) as refused:
            intake(path, secret, db)
        assert refused.value.code == expected
        if staged_prefix:
            assert db.total_changes > 0  # A real insert was rolled back.
        assert db.execute('SELECT COUNT(*) FROM staged').fetchone() == (0,)
    return refused.value


@pytest.mark.parametrize('cut', [
    pytest.param(lambda length: length - 1, id='truncated-tag'),
    pytest.param(lambda length: HEADER_BYTES + (length - HEADER_BYTES - 1) // (1024 + 16) * (1024 + 16),
                 id='missing-last-chunk'),
])
def test_damaged_tail_rolls_back_preceding_authenticated_members(tmp_path, cut):
    lines = record_and_event()
    lines.insert(0, members.encode_member('record', make_record('a small first record').to_dict()))
    manifest = manifest_for(lines, records=2, preserved_records=2, events=1)
    assert_refused(tmp_path, manifest.line() + b''.join(lines), 'export_file_damaged', cut=cut, staged_prefix=True)


@pytest.mark.parametrize('limit', ['member', 'manifest', 'total-declared', 'total-actual', 'facts-actual', 'facts-declared'])
def test_export_bounds_apply_to_claims_and_streamed_bytes(tmp_path, monkeypatch, limit):
    lines = record_and_event()
    manifest = manifest_for(lines, records=1, preserved_records=1, events=1)
    header = manifest.line()
    if limit == 'member':
        monkeypatch.setattr(contracts, 'MAX_MEMBER_BYTES', len(lines[0]) - 1)
    elif limit == 'manifest':
        monkeypatch.setattr(contracts, 'MAX_MEMBER_BYTES', len(manifest.line()) - 1)
    elif limit == 'total-declared':
        monkeypatch.setattr(contracts, 'MAX_TOTAL_BYTES', manifest.total_bytes - 1)
    elif limit == 'total-actual':
        manifest = replace(manifest, total_bytes=len(lines[0]))
        header = manifest.line()
        monkeypatch.setattr(contracts, 'MAX_TOTAL_BYTES', manifest.total_bytes)
    elif limit == 'facts-actual':
        monkeypatch.setattr(members, 'MAX_VALIDATION_FACTS', 3)
    else:
        monkeypatch.setattr(contracts, 'MAX_VALIDATION_FACTS', 2)
    assert_refused(tmp_path, header + b''.join(lines), 'limit_exceeded')


@pytest.mark.parametrize('field', ['manifest', 'member'])
def test_nesting_is_bounded_in_both_export_line_types(tmp_path, field):
    nested = (b'[' * (contracts.MAX_JSON_NESTING + 1) + b']' * (contracts.MAX_JSON_NESTING + 1))
    if field == 'manifest':
        assert_refused(tmp_path, nested + b'\n', 'manifest_invalid')
    else:
        line = b'{"member":"record","record":{"metadata":' + nested + b'}}\n'
        assert_refused(tmp_path, manifest_for([line], records=1, preserved_records=1).line() + line, 'payload_invalid')


@pytest.mark.parametrize(('change', 'refusal'), [
    ({'payload_sha256': '0' * 64}, 'payload_invalid'),
    ({'encrypted_schema_version': ENCRYPTED_SCHEMA_VERSION + 1}, 'payload_schema_mismatch'),
    ({'export_id': 'a' * 64}, 'manifest_invalid'),
    ({'created_at': 'yesterday'}, 'manifest_invalid'),
])
def test_export_manifest_fields_bind_the_file(tmp_path, change, refusal):
    manifest = replace(manifest_for([]), **change)
    assert_refused(tmp_path, manifest.line(), refusal)


@pytest.mark.parametrize(('step', 'update', 'repair'), [
    (1, 'update this device', 'daecore update'),
    (-1, 'update the device that exported it', None),
], ids=['newer-file', 'older-file'])
def test_a_schema_mismatch_names_the_device_to_update(tmp_path, step, update, repair):
    # A newer file needs this device updated; an older one needs its exporting device updated and a new
    # export, because opening the refused file again would fail the same way.
    manifest = replace(manifest_for([]), encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION + step)
    refused = assert_refused(tmp_path, manifest.line(), 'payload_schema_mismatch')
    assert update in refused.reason
    assert ('export again' in refused.reason) is (step < 0)
    assert refused.repair == repair


@pytest.mark.parametrize('label', ['device\u202espoof', 'device\x1b[2J', 'device\x1b]52;c;Zm9v\x07',
                                   'device\x9b2J', 'device\nApproved'], ids=['bidi', 'erase', 'clipboard', 'csi', 'newline'])
def test_display_controls_in_the_exporting_device_label_refuse_intake(tmp_path, label):
    manifest = replace(manifest_for([]), device_label=label)
    assert_refused(tmp_path, manifest.line(), 'manifest_invalid')


def test_export_manifest_requires_canonical_json(tmp_path):
    assert_refused(tmp_path, b'{"total_bytes":0,' + manifest_for([]).line()[1:], 'manifest_invalid')


@pytest.mark.parametrize('error', ['short', 'overrun', 'unterminated'])
def test_member_bytes_must_cover_exactly_the_declared_lines(tmp_path, error):
    lines = record_and_event()
    manifest = manifest_for(lines, records=1, preserved_records=1, events=1)
    if error == 'unterminated':
        lines[-1] = lines[-1].rstrip(b'\n')
        manifest = manifest_for(lines, records=1, preserved_records=1, events=1)
    else:
        manifest = replace(manifest, total_bytes=manifest.total_bytes + (1 if error == 'short' else -1))
    assert_refused(tmp_path, manifest.line() + b''.join(lines), 'payload_invalid')


@pytest.mark.parametrize('counts', [
    {'records': 1, 'preserved_records': 1},
    {'records': 1, 'events': 1, 'converted_native_records': 1},
])
def test_member_counts_and_conversion_split_must_match_the_stream(tmp_path, counts):
    lines = record_and_event()
    assert_refused(tmp_path, manifest_for(lines, **counts).line() + b''.join(lines), 'count_mismatch')


def test_stream_publication_reuses_complete_file_on_collisions(tmp_path):
    folder = tmp_path / 'output'
    folder.mkdir()
    names = list(islice(export_destinations(folder, date(2026, 1, 20)), 3))
    assert [name.name for name in names] == [
        'daecore-memories-2026-01-20.daecore', 'daecore-memories-2026-01-20-2.daecore',
        'daecore-memories-2026-01-20-3.daecore',
    ]
    names[0].write_bytes(b'first')
    names[1].write_bytes(b'second')
    area = WorkArea.for_publication(tmp_path / 'home', names[0], in_destination=True)
    with publication.staged_file(area) as staged:
        assert staged.path.parent.parent == folder
        assert staged.path.stat().st_dev == folder.stat().st_dev
        staged.handle.write(b'complete ')
        staged.handle.write(b'ciphertext')
        assert staged.publish_new(iter(names)) == names[2]
    assert [name.read_bytes() for name in names] == [b'first', b'second', b'complete ciphertext']


@pytest.mark.parametrize('error', [errno.EOPNOTSUPP, errno.ENOSPC])
def test_only_unsupported_publication_suggests_copying_the_export(homes, monkeypatch, error):
    import os
    from pathlib import Path

    homes.seed_source(owned=1, imported=False)
    first, _ = homes.export()
    original = first.path.read_bytes()
    operation = 'rename' if os.name == 'nt' else 'link'
    publish = getattr(os, operation)

    def unsupported(source, destination, **options):
        if Path(destination).suffix == '.daecore' and Path(source).name.startswith('atomic-file-'):
            raise OSError(error, 'publication failed')
        return publish(source, destination, **options)

    monkeypatch.setattr(os, operation, unsupported)
    failed, code = homes.export()
    assert not failed.ok and failed.refusal_code == 'export_failed'
    assert failed.path is None and code is None
    if error == errno.EOPNOTSUPP:
        assert 'Export to a local folder, then copy the encrypted file' in failed.detail
    else:
        assert 'copy the encrypted file' not in failed.detail
    assert list(homes.exchange.glob('*.daecore')) == [first.path]
    assert first.path.read_bytes() == original
    assert not list(homes.exchange.rglob('atomic-file-*.tmp'))


def test_failure_mid_export_leaves_no_final_file(tmp_path):
    code = ExportCode.generate()
    lines = record_and_event()
    manifest = manifest_for(lines, records=1, preserved_records=1, events=1)
    path = tmp_path / 'move.daecore'
    area = WorkArea.for_publication(tmp_path / 'home', path, in_destination=True)

    def interrupted():
        yield lines[0]
        raise OSError('source stream interrupted')

    with pytest.raises(OSError, match='source stream interrupted'), publication.staged_file(area) as staged:
        write_export_payload(writer_for(staged.handle, code), manifest, interrupted())
        staged.publish_new([path])
    assert not path.exists()


@pytest.mark.parametrize('kind', [[], {}, None, 1])
def test_malformed_member_kind_is_a_payload_refusal(kind):
    with pytest.raises(TransferRefusal) as caught:
        members.decode_member(json.dumps({'member': kind}).encode())
    assert caught.value.code == 'payload_invalid'


def test_unknown_member_types_are_refused_on_intake_and_encoding() -> None:
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.members import decode_member, encode_member

    with pytest.raises(TransferRefusal, match='unknown member kind'):
        encode_member('edge', {})
    with pytest.raises(TransferRefusal, match='unknown member kind'):
        decode_member(b'{"member":"edge","edge":{}}\n')


@pytest.mark.parametrize('invalid', ['older-format', 'no-projects', 'extra-field', 'unsafe-remote', 'path-label',
                                     'duplicate', 'order', 'missing-descriptor', 'unreferenced'])
def test_file_intake_rejects_invalid_project_manifests_before_staging_commits(tmp_path, invalid):
    from daecore.workspace.project_links import PortableProject
    from tests._helpers.records import make_created_event

    record = make_record('Project scoped record', workspace_id='ws-a')
    lines = [members.encode_member('record', record.to_dict()), members.encode_member('event', make_created_event(record.id, at=record.created_at).to_dict())]
    p = PortableProject('ws-a', 'Atlas', None, 'First device')
    raw = json.loads(replace(manifest_for(lines, records=1, preserved_records=1, events=1), projects=(p,)).line())
    rows = raw['projects']
    if invalid == 'older-format':
        raw['version'] = 1
    elif invalid == 'no-projects':
        del raw['projects']
    elif invalid == 'extra-field':
        rows[0]['linked_id'] = 'ws-local'
    elif invalid == 'unsafe-remote':
        rows[0]['remote'] = 'https://user:secret@git.example/team/atlas'
    elif invalid == 'path-label':
        rows[0]['from_label'] = 'C:/private'
    elif invalid == 'duplicate':
        rows.extend(rows.copy())
    elif invalid == 'order':
        rows.insert(0, replace(p, original_id='ws-z').export_fields())
    elif invalid == 'missing-descriptor':
        rows.clear()
    else:
        rows.append(replace(p, original_id='ws-z').export_fields())
    code = 'manifest_invalid'
    if invalid == 'older-format':
        code = 'export_version_unsupported'
    elif invalid in {'missing-descriptor', 'unreferenced'}:
        code = 'payload_invalid'
    assert_refused(tmp_path, contracts.canonical_json(raw) + b'\n' + b''.join(lines), code)
