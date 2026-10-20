"""The bounded README-only rewrite of a previously qualified compiled wheel."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import stat
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile


def _digest(data):
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')


def replace_readme(source, destination, readme: str, *, expected_sha256: str) -> None:
    """Preserve every packaged byte except METADATA's body and its RECORD row."""
    created = False
    try:
        # Hash the exact private bytes consumed below, even if a cache entry
        # is replaced or edited while it is being read.
        with source.open('rb') as handle:
            encoded = handle.read(128 * 1024 * 1024 + 1)
        if len(encoded) > 128 * 1024 * 1024 or hashlib.sha256(encoded).hexdigest() != expected_sha256:
            raise ValueError('compiled wheel no longer matches its qualified digest')
        with ZipFile(io.BytesIO(encoded)) as wheel:
            members = wheel.infolist()
            names = {info.filename for info in members}
            if (len(members) > 4096 or len(names) != len(members)
                    or sum(info.file_size for info in members) > 128 * 1024 * 1024
                    or any(name.startswith('/') or '\\' in name or '..' in PurePosixPath(name).parts
                           or name.endswith(('/RECORD.jws', '/RECORD.p7s')) for name in names)
                    or any(stat.S_ISLNK(info.external_attr >> 16) for info in members)):
                raise ValueError('unsupported cached core wheel layout')
            metadata = [name for name in names if name.endswith('.dist-info/METADATA')]
            if len(metadata) != 1:
                raise ValueError('ambiguous core metadata')
            metadata = metadata[0]
            record = metadata.rsplit('/', 1)[0] + '/RECORD'
            rows = list(csv.reader(io.StringIO(wheel.read(record).decode('utf-8'))))
            if (any(len(row) != 3 for row in rows) or len(rows) != len(names)
                    or {row[0] for row in rows} != names):
                raise ValueError('incomplete wheel RECORD')
            for name, digest, size in rows:
                if name == record:
                    if digest or size:
                        raise ValueError('invalid RECORD self-entry')
                    continue
                data = wheel.read(name)
                if _digest(data) != digest or str(len(data)) != size:
                    raise ValueError('cached wheel member differs from RECORD')
            header, separator, _ = wheel.read(metadata).partition(b'\n\n')
            if (not separator or b'\nDescription-Content-Type: text/markdown' not in header
                    or b'Name: daecore-core' not in header.splitlines()):
                raise ValueError('unsupported README metadata')
            updated = header + separator + readme.encode('utf-8') + b'\n'
            new_rows = [(name, _digest(updated), str(len(updated))) if name == metadata else (name, digest, size)
                        for name, digest, size in rows]
            record_text = io.StringIO(newline='')
            csv.writer(record_text, lineterminator='\n').writerows(new_rows)
            with ZipFile(destination, 'x') as output:
                created = True
                for info in members:
                    data = (updated if info.filename == metadata else record_text.getvalue().encode('utf-8')
                            if info.filename == record else wheel.read(info.filename))
                    output.writestr(info, data)
    except BaseException as exc:
        # A failed rewrite cannot be mistaken for a source build's output.
        if created:
            destination.unlink(missing_ok=True)
        if isinstance(exc, BadZipFile | KeyError | UnicodeError | csv.Error):
            raise ValueError('invalid cached core wheel') from exc
        raise
