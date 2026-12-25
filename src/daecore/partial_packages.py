"""Install only the files this release uses from large packages, read from inside each package on its index.

A package is a ZIP archive that holds RECORD, a list of its files with their digests. The release pins the digest of that
list, so every byte is checked although the package as a whole is never downloaded.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import shutil
import sys
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from http.client import HTTPException
from pathlib import Path

from daecore import file_probe
from daecore.file_replace import LONG_WAIT_S, while_busy

# What one request brings at most. Large enough that a new connection for each costs little.
_WINDOW = 8 << 20
_ATTEMPTS = 3
_ANSWER_SECONDS = 30
_PLATFORM_TAGS = {'win32': 'win_amd64', 'linux': 'x86_64'}


@dataclass(frozen=True)
class Package:
    """A locked package of which this release uses some files."""

    wheel: str
    record: str
    left_out: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.wheel.split('-')[0].replace('_', '-')

    @property
    def info(self) -> str:
        """The folder its install record lands in."""
        return '-'.join(self.wheel.split('-')[:2]) + '.dist-info'

    @property
    def listing(self) -> str:
        return f'{self.info}/RECORD'

    def folder(self, store: Path) -> Path:
        return store / self.wheel.removesuffix('.whl')

    def files(self, store: Path) -> dict[str, str]:
        """The files to install with their digests, from the package's own list in ``store``."""
        listing = self.folder(store) / self.listing
        if not _is(listing, self.record):
            raise ValueError(f'the list of files in {self.wheel} is not the one this release pins')
        with listing.open(encoding='utf-8', newline='') as rows:
            return {name: _hexadecimal(digest) for name, digest, _size in csv.reader(rows)
                    if digest and not self.leaves_out(name)}

    def leaves_out(self, name: str) -> bool:
        return any(name.startswith(path) if path.endswith('/') else name == path for path in self.left_out)

    def is_in(self, store: Path) -> bool:
        """Whether ``store`` has every file to install, unchanged."""
        try:
            return all(_is(self.folder(store) / name, digest) for name, digest in self.files(store).items())
        except ValueError:
            return False


def pinned(pins: Path, unused: dict[str, tuple[str, ...]]) -> list[Package]:
    """The packages ``pins`` lists for this platform. Each line has the digest of RECORD and the package's file name."""
    tag = _PLATFORM_TAGS.get(sys.platform)
    rows = [line.split() for line in pins.read_text(encoding='utf-8').splitlines()]
    listed = [Package(wheel, record, ()) for record, wheel in rows if tag and wheel.endswith(f'{tag}.whl')]
    return [Package(package.wheel, package.record, unused[package.name]) for package in listed if package.name in unused]


def _hexadecimal(digest: str) -> str:
    algorithm, _, value = digest.partition('=')
    if algorithm != 'sha256':
        raise ValueError(f'unsupported digest: {digest}')
    return base64.urlsafe_b64decode(value + '=' * (-len(value) % 4)).hex()


def _is(path: Path, digest: str) -> bool:
    if not file_probe.path_is_file(path):
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == digest


class _RemoteFile(io.RawIOBase):
    """A file on a web server, read in parts."""

    def __init__(self, url: str, *, deadline: float = float('inf')):
        if not url.startswith(('https://', 'http://')):
            raise ValueError(f'not a web address: {url}')
        self._url, self._deadline, self._at = url, deadline, 0
        #: Reading ahead ends here, so that it brings nothing of the file that follows in an archive.
        self.stop = 0
        _data, self._size = self._part(1)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._at

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        self._at = {os.SEEK_SET: 0, os.SEEK_CUR: self._at, os.SEEK_END: self._size}[whence] + offset
        return self._at

    def readinto(self, buffer) -> int:
        end = min(self.stop, self._size) if self._at < self.stop else self._size
        count = min(len(buffer), end - self._at)
        if count <= 0:
            return 0
        data, _size = self._part(count)
        buffer[:len(data)] = data
        self._at += len(data)
        return len(data)

    def _part(self, count: int) -> tuple[bytes, int]:
        """``count`` bytes from here and the size of the whole file. A broken connection is tried again."""
        for attempt in range(1, _ATTEMPTS + 1):
            if time.monotonic() > self._deadline:
                raise TimeoutError('the files of a package took too long to download')
            try:
                return self._answer(count)
            except (OSError, HTTPException):
                if attempt == _ATTEMPTS:
                    raise
                time.sleep(attempt)
        raise AssertionError('unreachable')

    def _answer(self, count: int) -> tuple[bytes, int]:
        from urllib.request import Request, urlopen

        request = Request(self._url, headers={  # noqa: S310 - __init__ refuses all but web addresses
            'Range': f'bytes={self._at}-{self._at + count - 1}', 'User-Agent': 'daecore-install/1'})
        with urlopen(request, timeout=_ANSWER_SECONDS) as response:  # noqa: S310
            if response.status != 206:
                raise ValueError('the package index does not send parts of a file')
            return response.read(), int(response.headers['Content-Range'].rpartition('/')[2])


def open_archive(url: str, *, deadline: float = float('inf')) -> tuple[_RemoteFile, zipfile.ZipFile]:
    """The package at ``url`` as an archive that downloads only what is read, and the file behind it."""
    remote = _RemoteFile(url, deadline=deadline)
    return remote, zipfile.ZipFile(io.BufferedReader(remote, _WINDOW))


def install(packages: list[Package], store: Path, site: Path, *, from_cache: Callable[[], bool],
            addresses: Callable[[], dict[str, str]], seconds: float) -> None:
    """Install the packages from ``store``. For missing files try uv's cache, then the index.

    ``from_cache`` has uv install all of them without the network, when it can. ``addresses`` says where the index has
    each package.
    """
    if missing := [package for package in packages if not package.is_in(store)]:
        if from_cache():
            return
        _fetch_all(missing, store, addresses(), seconds)
    for package in packages:
        _place(package, store, site)


def _fetch_all(packages: list[Package], store: Path, addresses: dict[str, str], seconds: float) -> None:
    deadline = time.monotonic() + seconds
    with ThreadPoolExecutor(len(packages)) as pool:
        list(pool.map(lambda package: _fetch(package, store, addresses[package.wheel], deadline), packages))


def _fetch(package: Package, store: Path, url: str, deadline: float) -> None:
    folder = package.folder(store)
    remote, archive = open_archive(url, deadline=deadline)
    with archive:
        _bring(remote, archive, package.listing, folder, package.record)
        for name, digest in package.files(store).items():
            _bring(remote, archive, name, folder, digest)


def _bring(remote: _RemoteFile, archive: zipfile.ZipFile, name: str, folder: Path, digest: str) -> None:
    target = folder / name
    if _is(target, digest):
        return
    member = archive.getinfo(name)
    # The file's own header comes first. It is short, and what is read beyond the file is not used.
    remote.stop = member.header_offset + member.compress_size + 1024
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f'{target.name}.part')
    with archive.open(member) as source, part.open('wb') as output:
        shutil.copyfileobj(source, output, 1 << 20)
    if not _is(part, digest):
        part.unlink()
        raise ValueError(f'{name} does not match its digest')
    while_busy(partial(part.replace, target), seconds=LONG_WAIT_S)


def _place(package: Package, store: Path, site: Path) -> None:
    """Link the files into ``site``. The install record goes last, because with it the package counts as installed."""
    folder = package.folder(store)
    for name in package.files(store):
        if not name.startswith(f'{package.info}/'):
            _link(folder / name, site / name)
    record = site / f'{package.info}.part'
    shutil.rmtree(record, ignore_errors=True)
    shutil.copytree(folder / package.info, record)
    (record / 'INSTALLER').write_text('daecore\n', encoding='utf-8')
    # Without this record the whole package is downloaded, so a program that reads the new files gets time to finish.
    while_busy(partial(record.rename, site / package.info), seconds=LONG_WAIT_S)


def _link(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


__all__ = ['Package', 'install', 'open_archive', 'pinned']
