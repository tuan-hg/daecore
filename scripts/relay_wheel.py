"""Build one local platform wheel from the app's sealed Python source and an authenticated Relay build."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import stat
import sys
from email.parser import BytesParser
from pathlib import Path

import check_artifact_residue as residue
import relay_artifact
import relay_source
from archive_safety import MAX_MEMBER_BYTES, MAX_METADATA_BYTES

PLATFORMS = {
    'win32': 'win_amd64',
    'linux': 'manylinux_2_28_x86_64',
    'darwin': 'macosx_11_0_arm64',
}
DIRECTORY = 'daecore/_relay'
NOTICES = 'THIRD-PARTY.txt'


def program_name(platform=sys.platform) -> str:
    return 'daecore-relay.exe' if platform == 'win32' else 'daecore-relay'


def wheel_tag(platform=sys.platform) -> str:
    if platform not in PLATFORMS:
        raise ValueError('unsupported Relay platform')
    return f'py3-none-{PLATFORMS[platform]}'


def new_output(root: Path, destination: Path) -> Path:
    """Never clean, reuse or write to the ordinary release directory for a rehearsal."""
    path = destination.resolve()
    if path.is_relative_to(root.resolve()) or destination.exists() or destination.is_symlink():
        raise ValueError('choose a fresh directory outside the checkout for the Relay rehearsal')
    path.mkdir(mode=0o700, exist_ok=False)
    return path


def require_build(root: Path, files: dict[str, bytes], expected: str, *, platform=sys.platform) -> None:
    """Recheck the source when handing off the final wheel, including launcher changes."""
    require_program(relay_source.source_files(root), files, expected, platform)


def require_program(crate: dict[str, bytes], files: dict[str, bytes], expected: str, platform: str) -> None:
    """Bind the program and notices to the exact exported crate and platform."""
    program = f'{DIRECTORY}/{program_name(platform)}'
    if set(files) != {program, f'{DIRECTORY}/{NOTICES}'}:
        raise ValueError('expected only the Relay program and its notices')
    digest = relay_artifact.build_identity(
        crate, files[program], files[f'{DIRECTORY}/{NOTICES}'], platform=platform,
    )
    if digest != expected:
        raise ValueError('Relay build digest differs from this platform, source, executable or notices')


def verified_files(root: Path, native: Path, expected: str) -> dict[str, bytes]:
    """Verify against the build job's independent digest before inspecting native code."""
    from packaging.tags import sys_tags

    if wheel_tag() not in {str(tag) for tag in sys_tags()}:
        raise ValueError('this machine cannot install the Relay wheel')
    program = native / program_name()
    files = {}
    for path in (program, native / NOTICES):
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_reparse_tag', 0) or info.st_nlink != 1
                or not 0 < info.st_size <= MAX_MEMBER_BYTES):
            raise ValueError(f'invalid Relay build output: {path.name}')
        with path.open('rb') as stream:
            files[f'{DIRECTORY}/{path.name}'] = residue.read_member(stream, info.st_size)
    require_build(root, files, expected)
    relay_artifact.inspect_binary(program, files[f'{DIRECTORY}/{program.name}'])
    relay_source.compare(root, native)
    return files


def build(source: Path, files: dict[str, bytes], output: Path) -> Path:
    """Pass build data directly to Hatchling. No ambient switch can enable this in a release."""
    import relay_build_hook

    return relay_build_hook.platform_wheel(source, files, output, tag=wheel_tag(), program=program_name())


def verify_metadata(path: Path, version: str, *, platform=sys.platform) -> None:
    """Check the tags, installed executable permissions and every RECORD row."""
    tag = wheel_tag(platform)
    if path.name != f'daecore-{version}-{tag}.whl':
        raise ValueError('unexpected Relay wheel filename')
    info = f'daecore-{version}.dist-info'
    record = f'{info}/RECORD'
    program = f'{DIRECTORY}/{program_name(platform)}'
    expected = {}
    rows = ()
    with residue.bounded_zip(path) as archive:
        for item in archive.infolist():
            name = item.filename
            if name in expected or item.is_dir():
                raise ValueError('unexpected Relay wheel entry')
            if name == program and platform != 'win32' and not (item.external_attr >> 16 & stat.S_IXUSR):
                raise ValueError('missing Relay executable permission in wheel')
            if name in (record, f'{info}/WHEEL') and item.file_size > MAX_METADATA_BYTES:
                raise ValueError('oversized Relay wheel metadata')
            with archive.open(item) as stream:
                data = residue.read_member(stream, item.file_size)
            if name == f'{info}/WHEEL':
                metadata = BytesParser().parsebytes(data)
                if (metadata.get_all('Tag') != [tag] or metadata.get_all('Root-Is-Purelib') != ['false']
                        or metadata.get_all('Wheel-Version') != ['1.0'] or metadata.defects):
                    raise ValueError('invalid platform WHEEL metadata')
            if name == record:
                rows = csv.reader(io.StringIO(data.decode('utf-8')), strict=True)
                expected[name] = ['', '']
            else:
                digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')
                expected[name] = [f'sha256={digest}', str(len(data))]
    if not {program, f'{info}/WHEEL', record} <= expected.keys():
        raise ValueError('missing Relay program, WHEEL or RECORD')
    try:
        if any(not row or expected.pop(row[0], None) != row[1:] for row in rows) or expected:
            raise ValueError('wheel RECORD differs from the archived files')
    except csv.Error as exc:
        raise ValueError('invalid wheel RECORD') from exc


def platform_payload(source: dict[str, str], platform: str = sys.platform) -> dict[str, str]:
    """Project only the expected side. Never discard unexpected files from an actual wheel."""
    # Verify independently of the builder and without build dependencies.
    expected = source.copy()
    for name, supported in [('scorer.dll', ('win32',)), ('scorer.so', ('linux',)),
                            ('ettin.onnx', ('win32', 'linux')), ('ettin-vulkan.onnx', ('win32', 'linux'))]:
        if platform not in supported:
            expected.pop(f'daecore/inference/_scoring/{name}', None)
    return expected


def compare_members(original: dict[str, str], candidate: dict[str, str], version: str, files: dict[str, bytes],
                    *, platform: str = sys.platform) -> None:
    """Only two metadata files change. The Python package, licenses and entry points stay identical."""
    if any(name.casefold() == DIRECTORY or name.casefold().startswith(f'{DIRECTORY}/') for name in original):
        raise ValueError('Relay wheel would overwrite an existing package member')
    expected = platform_payload(original, platform)
    expected.update({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    changes = {name for name in expected.keys() | candidate.keys() if expected.get(name) != candidate.get(name)}
    permitted = {f'daecore-{version}.dist-info/{file}' for file in ('WHEEL', 'RECORD')}
    if changes != permitted:
        raise ValueError(f'unexpected Relay wheel differences: {sorted(changes ^ permitted)[:10]}')
