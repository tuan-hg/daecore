"""The app copy that stands in for a release while its Core is unpublished."""
from __future__ import annotations

import base64
import csv
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests._helpers.wheels import minimal_wheel
from tests.relay.contract._wheel import CORE_LOCK, released_app


@dataclass(frozen=True)
class App:
    path: Path
    sha256: str
    members: dict[str, str]


def _app(folder, lock):
    path = minimal_wheel(folder, 'daecore', '1.2.3', files={CORE_LOCK: lock})
    with zipfile.ZipFile(path) as archive:
        members = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    return App(path, hashlib.sha256(path.read_bytes()).hexdigest(), members)


@pytest.fixture
def core(tmp_path):
    folder = tmp_path / 'tools'
    folder.mkdir()
    path = folder / 'daecore_core-0.9.0-cp314-cp314-win_amd64.whl'
    path.write_bytes(b'the Core under test')
    return path


def test_an_unpublished_core_gets_its_hash_in_a_consistent_copy(core, tmp_path):
    app = _app(tmp_path / 'built', 'daecore-core==0.9.0\n')
    original = app.path.read_bytes()
    released = released_app(app, core.parent, tmp_path / 'released')

    assert released.path != app.path and released.path.name == app.path.name
    assert app.path.read_bytes() == original
    assert hashlib.sha256(released.path.read_bytes()).hexdigest() == released.sha256
    with zipfile.ZipFile(released.path) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    assert contents[CORE_LOCK].decode().split() == [
        'daecore-core==0.9.0', '\\', '--hash=sha256:' + hashlib.sha256(core.read_bytes()).hexdigest()]
    # Installers read RECORD, so every row must describe the copy.
    record = 'daecore-1.2.3.dist-info/RECORD'
    rows = {name: rest for name, *rest in csv.reader(contents.pop(record).decode().splitlines())}
    assert rows.pop(record) == ['', '']
    assert rows == {name: ['sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode(),
                           str(len(data))] for name, data in contents.items()}
    changed = {name for name, digest in released.members.items() if digest != app.members[name]}
    assert changed == {CORE_LOCK}
    assert released.members[CORE_LOCK] == hashlib.sha256(contents[CORE_LOCK]).hexdigest()


def test_a_published_core_is_installed_from_the_untouched_app(core, tmp_path):
    app = _app(tmp_path / 'built', 'daecore-core==0.9.0 \\\n    --hash=sha256:' + '0' * 64 + '\n')
    assert released_app(app, core.parent, tmp_path / 'released') is app
    assert not (tmp_path / 'released').exists()


def test_a_core_of_another_version_is_refused(core, tmp_path):
    app = _app(tmp_path / 'built', 'daecore-core==0.9.1\n')
    with pytest.raises(Exception, match='is not the daecore-core==0.9.1 wheel'):
        released_app(app, core.parent, tmp_path / 'released')
