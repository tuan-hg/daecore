from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from daecore import package_build
from daecore.file_hash import sha256_file


def _wheel(path):
    files = {
        'daecore_core/_native.pyd': b'qualified binary',
        'daecore_core-0.2.0.dist-info/METADATA': (
            b'Metadata-Version: 2.4\nName: daecore-core\nVersion: 0.2.0\n'
            b'Description-Content-Type: text/markdown; charset=UTF-8\n\nOld README\n\n'),
        'daecore_core-0.2.0.dist-info/WHEEL': b'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-win_amd64\n',
    }
    record = 'daecore_core-0.2.0.dist-info/RECORD'
    rows = [(name, 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode(), len(data))
            for name, data in files.items()]
    output = io.StringIO(newline='')
    csv.writer(output, lineterminator='\n').writerows([*rows, (record, '', '')])
    files[record] = output.getvalue().encode()
    with ZipFile(path, 'x') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return files


@pytest.fixture
def published(tmp_path):
    native = tmp_path / 'core'
    native.mkdir()
    (native / 'pyproject.toml').write_text(
        '[project]\nreadme = "README.md"\n'
        '[tool.daecore-core]\nbuild-inputs = ["pyproject.toml", "README.md", "lib.rs"]\n', encoding='utf-8')
    (native / 'README.md').write_text('Old README\n', encoding='utf-8')
    (native / 'lib.rs').write_text('fn source() {}', encoding='utf-8')
    wheel = tmp_path / 'daecore_core-0.2.0-cp312-cp312-win_amd64.whl'
    files = _wheel(wheel)
    identity = package_build.native_core_identity(native)
    binary = package_build.native_binary_identity(native)
    assert package_build.store_core_wheel(identity, wheel, binary_identity=binary) is None
    output = tmp_path / 'result'
    output.mkdir()
    return native, identity, output, files


def test_readme_change_preserves_compiled_members_and_updates_record(published):
    native, identity, output, before = published
    binary = package_build.native_binary_identity(native)
    (native / 'README.md').write_text('New description.\n', encoding='utf-8')
    assert package_build.native_core_identity(native) != identity
    assert package_build.native_binary_identity(native) == binary
    result = package_build.refresh_core_readme(native, binary, output)
    assert result is not None
    with ZipFile(result) as wheel:
        for name, original in before.items():
            data = wheel.read(name)
            if name.endswith('/METADATA'):
                assert data.endswith(b'\n\nNew description.\n\n')
                assert data.split(b'\n\n', 1)[0] == original.split(b'\n\n', 1)[0]
            elif not name.endswith('/RECORD'):
                assert data == original
        record = next(name for name in wheel.namelist() if name.endswith('/RECORD'))
        for name, digest, size in csv.reader(io.StringIO(wheel.read(record).decode())):
            if name != record:
                data = wheel.read(name)
                assert len(data) == int(size)
                assert digest == 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()


def test_readme_refresh_ignores_files_outside_the_build(published):
    """The README, a release note and a release check changed together: nothing needs compiling."""
    native, _identity, output, _ = published
    (native / 'README.md').write_text('New description.\n', encoding='utf-8')
    (native / 'CHANGELOG.md').write_text('## 0.2.1\n', encoding='utf-8')
    (native / 'check_release.py').write_text('"""Release check."""\n', encoding='utf-8')
    assert package_build.refresh_core_readme(native, package_build.native_binary_identity(native), output) is not None


def test_refresh_inside_an_exception_handler_keeps_its_wheel(published):
    native, _identity, output, _ = published
    binary = package_build.native_binary_identity(native)
    (native / 'README.md').write_text('New description.\n', encoding='utf-8')
    try:
        raise RuntimeError('an unrelated failure the caller is handling')
    except RuntimeError:
        result = package_build.refresh_core_readme(native, binary, output)
    assert result is not None and result.is_file()


@pytest.mark.parametrize('change', ['code', 'manifest', 'wheel', 'missing_proof'])
def test_changed_or_unverifiable_core_rebuilds_instead(published, change):
    native, identity, output, _ = published
    cached = package_build.cached_core_wheel(identity)
    if change == 'code':
        (native / 'lib.rs').write_text('fn changed() {}', encoding='utf-8')
    elif change == 'wheel':
        cached.write_bytes(b'corrupt')
    elif change == 'missing_proof':
        (cached.parent / 'build-inputs.json').unlink()
    else:
        (cached.parent / 'build-inputs.json').write_text(json.dumps({
            'schema': 99, 'binary_identity': package_build.native_binary_identity(native),
            'wheel_sha256': sha256_file(cached),
        }), encoding='utf-8')
    assert package_build.refresh_core_readme(native, package_build.native_binary_identity(native), output) is None
    assert list(output.iterdir()) == []
