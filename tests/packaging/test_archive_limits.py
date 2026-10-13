"""Malformed archive metadata is refused before payload or large allocation."""
import gzip
import io
import struct
import tarfile
import zipfile

import pytest


@pytest.fixture
def limits(residue):
    import archive_safety
    return archive_safety


def zip_file(path, contents):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, body in contents.items():
            archive.writestr(name, body)
    return path


def test_zip_directory_budget_precedes_zipfile_allocation(limits, tmp_path, monkeypatch):
    path = zip_file(tmp_path / 'input.whl', {'a': b'x'})
    raw = bytearray(path.read_bytes())
    fields = list(struct.unpack(zipfile.structEndArchive, raw[-zipfile.sizeEndCentDir:]))
    fields[zipfile._ECD_SIZE] = limits.MAX_METADATA_BYTES + 1
    raw[-zipfile.sizeEndCentDir:] = struct.pack(zipfile.structEndArchive, *fields)
    path.write_bytes(raw)
    monkeypatch.setattr(zipfile, 'ZipFile', lambda *_a, **_k: pytest.fail('central directory reached allocation'))
    with pytest.raises(limits.ArchiveLimitError, match='central directory'):
        with limits.bounded_zip(path):
            pytest.fail('oversized directory was admitted')


@pytest.mark.parametrize('budget', ['member', 'total', 'entries'])
def test_zip_budgets_refuse_before_decompression(limits, tmp_path, monkeypatch, budget):
    path = zip_file(tmp_path / 'input.whl', {'a': b'x' * 700, 'b': b'y' * 700})
    options = {'member': {'max_member_bytes': 699}, 'total': {'max_expanded_bytes': 1399},
               'entries': {'max_entries': 1}}[budget]
    monkeypatch.setattr(zipfile.ZipFile, 'open', lambda *_a, **_k: pytest.fail('payload was opened'))
    with pytest.raises(limits.ArchiveLimitError, match='budget'):
        with limits.bounded_zip(path, **options):
            pytest.fail('over-budget archive was admitted')


def test_zip_actual_entry_count_cannot_hide_behind_a_false_end_record(limits, tmp_path):
    path = zip_file(tmp_path / 'input.whl', {'a': b'a', 'b': b'b'})
    raw = bytearray(path.read_bytes())
    fields = list(struct.unpack(zipfile.structEndArchive, raw[-zipfile.sizeEndCentDir:]))
    fields[zipfile._ECD_ENTRIES_TOTAL] = fields[zipfile._ECD_ENTRIES_THIS_DISK] = 0
    raw[-zipfile.sizeEndCentDir:] = struct.pack(zipfile.structEndArchive, *fields)
    path.write_bytes(raw)
    with pytest.raises(limits.ArchiveLimitError, match='entry count'):
        with limits.bounded_zip(path, max_entries=1):
            pytest.fail('false count was trusted')


def test_zip_exact_budget_has_a_readable_positive_control(limits, tmp_path):
    path = zip_file(tmp_path / 'input.whl', {'a': b'x' * 700, 'b': b'y' * 700})
    with limits.bounded_zip(path, max_entries=2, max_member_bytes=700, max_expanded_bytes=1400) as archive:
        for info in archive.infolist():
            with archive.open(info) as stream:
                assert limits.read_member(stream, info.file_size) == {'a': b'x' * 700, 'b': b'y' * 700}[info.filename]


def test_zip_second_parse_keeps_the_metadata_allocation_cap(limits, tmp_path, monkeypatch):
    path = tmp_path / 'mutable.whl'
    with zipfile.ZipFile(path, 'w') as writer:
        writer.writestr('payload', b'x' * (limits.MAX_METADATA_BYTES + 1024))
    constructor = zipfile.ZipFile

    def substitute(file, *args, **kwargs):
        with path.open('r+b') as stream:
            stream.seek(-zipfile.sizeEndCentDir, 2)
            fields = list(struct.unpack(zipfile.structEndArchive, stream.read()))
            fields[zipfile._ECD_SIZE] = limits.MAX_METADATA_BYTES + 1
            stream.seek(-zipfile.sizeEndCentDir, 2)
            stream.write(struct.pack(zipfile.structEndArchive, *fields))
        return constructor(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, 'ZipFile', substitute)
    with pytest.raises(limits.ArchiveLimitError, match='metadata read'):
        with limits.bounded_zip(path):
            pytest.fail('substituted metadata was admitted')


def tar_file(path, *, pax=None, size=1, kind=tarfile.REGTYPE):
    with tarfile.open(path, 'w:gz', format=tarfile.PAX_FORMAT) as archive:
        info = tarfile.TarInfo('package/data')
        info.size = size
        info.type = kind
        info.pax_headers = pax or {}
        archive.addfile(info, io.BytesIO(b'x' * size))
    return path


def test_tar_extended_header_budget_precedes_header_body_parsing(limits, tmp_path, monkeypatch):
    path = tmp_path / 'input.tar.gz'
    header = tarfile.TarInfo('large-header')
    header.type = tarfile.XHDTYPE
    header.size = limits.MAX_EXTENDED_HEADER_BYTES + 1
    path.write_bytes(gzip.compress(header.tobuf() + b'\0' * 1024))
    monkeypatch.setattr(tarfile.TarInfo, '_proc_pax', lambda *_a, **_k: pytest.fail('extended body was parsed'))
    with pytest.raises(limits.ArchiveLimitError, match='extended header'):
        with limits.bounded_tar(path):
            pytest.fail('oversized header was admitted')


@pytest.mark.parametrize('pax', [None, {'size': '4096'}])
def test_tar_size_budget_checks_plain_and_pax_sizes(limits, tmp_path, monkeypatch, pax):
    path = tar_file(tmp_path / 'input.tar.gz', pax=pax, size=1 if pax else 4096)
    monkeypatch.setattr(limits, 'MAX_MEMBER_BYTES', 1024)
    monkeypatch.setattr(tarfile.TarFile, 'extractfile', lambda *_a, **_k: pytest.fail('payload was opened'))
    with pytest.raises(limits.ArchiveLimitError, match='member'):
        with limits.bounded_tar(path) as archive:
            list(archive)


@pytest.mark.parametrize('pax', [
    {'GNU.sparse.map': '0,1000000000'}, {'GNU.sparse.size': '1000000000'},
    {'GNU.sparse.major': '1', 'GNU.sparse.minor': '0', 'GNU.sparse.realsize': '1000000000'},
])
def test_tar_sparse_extensions_refuse_before_sparse_map_expansion(limits, tmp_path, pax):
    path = tar_file(tmp_path / 'input.tar.gz', pax=pax)
    with pytest.raises(limits.ArchiveLimitError, match='sparse'):
        with limits.bounded_tar(path) as archive:
            list(archive)


def test_ordinary_pax_metadata_and_member_read_remain_supported(limits, tmp_path):
    path = tar_file(tmp_path / 'input.tar.gz', pax={'comment': 'valid packaging metadata'})
    with limits.bounded_tar(path) as archive:
        for info in archive:
            with archive.extractfile(info) as stream:
                assert limits.read_member(stream, info.size) == b'x'


@pytest.mark.parametrize('kind', ['cumulative', 'retained', 'nesting'])
def test_tar_metadata_budgets_cover_accumulation_and_recursive_headers(limits, tmp_path, monkeypatch, kind):
    path = tmp_path / 'metadata.tar.gz'
    if kind == 'nesting':
        header = tarfile.TarInfo('long-name')
        header.type = tarfile.GNUTYPE_LONGNAME
        header.size = 512
        chain = (header.tobuf() + b'name\0'.ljust(512, b'\0')) * 17
        path.write_bytes(gzip.compress(chain + tarfile.TarInfo('member').tobuf() + b'\0' * 1024))
    else:
        monkeypatch.setattr(limits, 'MAX_METADATA_BYTES', 6000)
        options = {'pax_headers': {'comment': 'x' * 512}} if kind == 'retained' else {}
        with tarfile.open(path, 'w:gz', format=tarfile.PAX_FORMAT, **options) as writer:
            for number in range(15):
                info = tarfile.TarInfo(f'file-{number}')
                if kind == 'cumulative':
                    info.pax_headers = {'comment': 'x' * 500}
                writer.addfile(info)
    with pytest.raises(limits.ArchiveLimitError, match='metadata|nesting'):
        with limits.bounded_tar(path) as archive:
            list(archive)


def test_residue_line_and_result_processing_is_bounded(residue, monkeypatch):
    class NoWholeSplit(str):
        def splitlines(self, *args, **kwargs):
            pytest.fail('residue scanner materialized all lines')

    assert residue.scan_text('notes.txt', NoWholeSplit('clean\n' * 10_000)) == []
    monkeypatch.setattr(residue, 'MAX_SCAN_HITS', 2)
    with pytest.raises(residue.ArchiveError, match='result budget'):
        residue.scan_members('archive', [('notes.txt', ((residue.OLD_BRAND + '\n') * 3).encode())])


@pytest.mark.parametrize(('suffix', 'payload'), [('bin', b'content'), ('txt', b'\xff')])
def test_residue_report_budget_includes_binary_and_undecodable_paths(residue, monkeypatch, suffix, payload):
    monkeypatch.setattr(residue, 'MAX_SCAN_HITS', 2)
    members = [(f'eval/{index}.{suffix}', payload) for index in range(3)]
    with pytest.raises(residue.ArchiveError, match='result budget'):
        residue.scan_members('archive', members)
