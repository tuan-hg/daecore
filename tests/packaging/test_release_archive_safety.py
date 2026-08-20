"""Archive-member safety for release inputs.

Every distribution member passes one shared path validator before it is
classified or turned into a dictionary key. A release archive that carries an
ambiguous path, a duplicate entry, or anything other than a regular file is
refused outright rather than interpreted.
"""
from __future__ import annotations

import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SDIST_ROOT = 'daecore-9.9.9'

# Unix mode bits marking a ZIP entry as a symbolic link (S_IFLNK | 0o777).
ZIP_SYMLINK_ATTR = 0o120777 << 16


@pytest.fixture
def residue():
    spec = importlib.util.spec_from_file_location(
        'daecore_archive_safety',
        ROOT / 'scripts' / 'check_artifact_residue.py',
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build_release():
    spec = importlib.util.spec_from_file_location(
        'daecore_archive_safety_builder',
        ROOT / 'scripts' / 'build_release.py',
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_zip(path: Path, entries) -> Path:
    """Write a ZIP from (name-or-ZipInfo, data) pairs, duplicates included."""
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in entries:
            zf.writestr(name, data)
    return path


def tar_entry(name: str, data: bytes = b'x', *, kind: bytes | None = None, link: str = ''):
    info = tarfile.TarInfo(name)
    if kind is None:
        info.size = len(data)
        return info, data
    info.type = kind
    info.linkname = link
    info.size = 0
    return info, None


def write_tar(path: Path, entries) -> Path:
    with tarfile.open(path, 'w:gz') as tf:
        for info, data in entries:
            if data is None:
                tf.addfile(info)
            else:
                tf.addfile(info, io.BytesIO(data))
    return path


def sound_tar_entries() -> list:
    return [
        tar_entry(f'{SDIST_ROOT}/src/daecore/__init__.py'),
        tar_entry(f'{SDIST_ROOT}/PKG-INFO'),
    ]


# ---------------------------------------------------------------------------
# The shared path validator
# ---------------------------------------------------------------------------

UNSAFE_PATHS = [
    ('../escape.py', 'empty or relative component'),
    ('daecore/../../escape.py', 'empty or relative component'),
    ('./daecore/x.py', 'empty or relative component'),
    ('daecore//x.py', 'empty or relative component'),
    ('daecore/', 'empty or relative component'),
    ('/etc/passwd', 'absolute'),
    ('C:/Windows/system32/x.dll', 'drive letter'),
    ('daecore\\x.py', 'backslash'),
    ('\\\\server\\share\\x.py', 'backslash'),
    ('daecore/x\x00.py', 'NUL'),
    ('', 'no usable path'),
]


@pytest.mark.parametrize('name,expected', UNSAFE_PATHS, ids=[repr(n) for n, _ in UNSAFE_PATHS])
def test_validator_rejects_unsafe_member_paths(residue, name: str, expected: str) -> None:
    with pytest.raises(residue.ArchiveError, match=expected):
        residue.validate_member_name(name)


def test_validator_accepts_ordinary_member_paths(residue) -> None:
    for name in ('daecore/__init__.py', '_daecore_entry.py', 'src/daecore/setup/templates/x.tmpl'):
        assert residue.validate_member_name(name) is None


# ---------------------------------------------------------------------------
# Wheels
# ---------------------------------------------------------------------------

def test_duplicate_wheel_members_are_rejected(residue, tmp_path: Path) -> None:
    wheel = write_zip(tmp_path / 'w.whl', [
        ('daecore/__init__.py', b'first'),
        ('daecore/__init__.py', b'second'),
    ])

    with pytest.raises(residue.ArchiveError, match='duplicate wheel member'):
        list(residue.wheel_members(wheel))


@pytest.mark.parametrize('name', ['../escape.py', '/etc/passwd', 'C:/evil.py', 'daecore//x.py'])
def test_unsafe_wheel_member_paths_are_rejected(residue, tmp_path: Path, name: str) -> None:
    wheel = write_zip(tmp_path / 'w.whl', [(name, b'x')])

    with pytest.raises(residue.ArchiveError):
        list(residue.wheel_members(wheel))


def test_backslash_member_paths_cannot_survive_a_wheel_round_trip(tmp_path: Path) -> None:
    """`ZipInfo` rewrites ``os.sep`` on both write and read.

    On Windows a backslash member therefore cannot be reconstructed through
    ``zipfile`` at all; the rule is proven against the shared validator and, at
    archive level, against the source archive, whose format preserves the byte.
    """
    wheel = tmp_path / 'w.whl'
    entry = zipfile.ZipInfo('placeholder')
    entry.filename = 'daecore\\x.py'
    with zipfile.ZipFile(wheel, 'w') as zf:
        zf.writestr(entry, b'x')

    with zipfile.ZipFile(wheel) as zf:
        assert [info.filename for info in zf.infolist()] == ['daecore/x.py']


def test_wheel_symlink_entries_are_rejected(residue, tmp_path: Path) -> None:
    wheel = tmp_path / 'w.whl'
    with zipfile.ZipFile(wheel, 'w') as zf:
        zf.writestr('daecore/__init__.py', b'real')
        link = zipfile.ZipInfo('daecore/shadow.py')
        link.external_attr = ZIP_SYMLINK_ATTR
        zf.writestr(link, '../../../etc/passwd')

    with pytest.raises(residue.ArchiveError, match='symlink'):
        list(residue.wheel_members(wheel))


def test_sound_wheel_members_are_yielded(residue, tmp_path: Path) -> None:
    wheel = write_zip(tmp_path / 'w.whl', [
        ('daecore/__init__.py', b'a'),
        ('_daecore_entry.py', b'b'),
    ])

    assert [name for name, _ in residue.wheel_members(wheel)] == [
        'daecore/__init__.py', '_daecore_entry.py',
    ]


# ---------------------------------------------------------------------------
# Source archives
# ---------------------------------------------------------------------------

def test_duplicate_source_archive_members_are_rejected(residue, tmp_path: Path) -> None:
    sdist = write_tar(tmp_path / 's.tar.gz', [
        tar_entry(f'{SDIST_ROOT}/src/daecore/__init__.py', b'first'),
        tar_entry(f'{SDIST_ROOT}/src/daecore/__init__.py', b'second'),
    ])

    with pytest.raises(residue.ArchiveError, match='duplicate source archive member'):
        list(residue.sdist_members(sdist))


def test_source_archive_traversal_is_rejected(residue, tmp_path: Path) -> None:
    sdist = write_tar(tmp_path / 's.tar.gz', [
        *sound_tar_entries(),
        tar_entry(f'{SDIST_ROOT}/../escape.py'),
    ])

    with pytest.raises(residue.ArchiveError, match='empty or relative component'):
        list(residue.sdist_members(sdist))


@pytest.mark.parametrize('name', ['/etc/passwd', 'C:/evil.py', 'daecore-9.9.9\\x.py'])
def test_unsafe_source_archive_paths_are_rejected(residue, tmp_path: Path, name: str) -> None:
    sdist = write_tar(tmp_path / 's.tar.gz', [*sound_tar_entries(), tar_entry(name)])

    with pytest.raises(residue.ArchiveError):
        list(residue.sdist_members(sdist))


TAR_SPECIAL_KINDS = [
    (tarfile.SYMTYPE, 'symlink'),
    (tarfile.LNKTYPE, 'hard link'),
    (tarfile.FIFOTYPE, 'FIFO'),
    (tarfile.CHRTYPE, 'character device'),
    (tarfile.BLKTYPE, 'block device'),
]


@pytest.mark.parametrize('kind,expected', TAR_SPECIAL_KINDS, ids=[e for _, e in TAR_SPECIAL_KINDS])
def test_source_archive_special_entries_are_rejected(
    residue, tmp_path: Path, kind: bytes, expected: str,
) -> None:
    sdist = write_tar(tmp_path / 's.tar.gz', [
        *sound_tar_entries(),
        tar_entry(
            f'{SDIST_ROOT}/src/daecore/shadow.py',
            kind=kind,
            link=f'{SDIST_ROOT}/src/daecore/__init__.py',
        ),
    ])

    with pytest.raises(residue.ArchiveError, match=expected):
        list(residue.sdist_members(sdist))


def test_source_archive_directory_outside_the_root_is_rejected(residue, tmp_path: Path) -> None:
    outside = tarfile.TarInfo('elsewhere')
    outside.type = tarfile.DIRTYPE
    sdist = write_tar(tmp_path / 's.tar.gz', [*sound_tar_entries(), (outside, None)])

    with pytest.raises(residue.ArchiveError, match='exactly one root directory'):
        list(residue.sdist_members(sdist))


def test_source_archive_root_directory_entry_is_accepted(residue, tmp_path: Path) -> None:
    """The generated root is itself a directory member and must not read as stray."""
    root = tarfile.TarInfo(SDIST_ROOT)
    root.type = tarfile.DIRTYPE
    sdist = write_tar(tmp_path / 's.tar.gz', [(root, None), *sound_tar_entries()])

    assert [name for name, _ in residue.sdist_members(sdist)] == [
        'src/daecore/__init__.py', 'PKG-INFO',
    ]


# ---------------------------------------------------------------------------
# Corrupt archives fail as custody errors, not as tracebacks
# ---------------------------------------------------------------------------

def test_corrupt_wheel_reads_as_a_custody_error(build_release, tmp_path: Path) -> None:
    wheel = tmp_path / 'daecore-9.9.9-py3-none-any.whl'
    wheel.write_bytes(b'PK\x03\x04 truncated and then garbage')

    with pytest.raises(build_release.ReleaseError, match='not a readable wheel'):
        build_release.read_wheel(wheel, '9.9.9')


def test_corrupt_source_archive_reads_as_a_custody_error(build_release, tmp_path: Path) -> None:
    sdist = tmp_path / 'daecore-9.9.9.tar.gz'
    sdist.write_bytes(b'\x1f\x8b truncated gzip stream')

    with pytest.raises(build_release.ReleaseError, match='not a readable source archive'):
        build_release.read_sdist(sdist, '9.9.9')


def test_unsafe_archive_members_surface_as_release_errors(build_release, tmp_path: Path) -> None:
    """The reader's refusal must reach the release boundary as one error class."""
    wheel = write_zip(tmp_path / 'daecore-9.9.9-py3-none-any.whl', [('../escape.py', b'x')])

    with pytest.raises((build_release.ReleaseError, build_release.residue.ArchiveError)):
        build_release.read_wheel(wheel, '9.9.9')
