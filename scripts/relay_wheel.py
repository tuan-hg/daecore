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


def native_files(platform=sys.platform):
    return program_name(platform), relay_artifact.checker_name(platform), NOTICES


def bundled_files(members):
    """Older platform wheels have only a relay and notices."""
    checker = f'{DIRECTORY}/{relay_artifact.checker_name()}'
    if checker in members or 'daecore/workspace/_checker.py' in members:
        return native_files()
    return program_name(), NOTICES


def wheel_tag(platform=sys.platform) -> str:
    if platform not in PLATFORMS:
        raise ValueError('unsupported Relay platform')
    return f'py3-none-{PLATFORMS[platform]}'


def new_output(root: Path, destination: Path) -> Path:
    """Never clean, reuse or write to the ordinary release directory for a rehearsal."""
    path = destination.resolve()
    if path.is_relative_to(root.resolve()):
        raise ValueError('choose a fresh directory outside the checkout for the Relay rehearsal')
    if destination.exists() or destination.is_symlink():
        raise ValueError('choose a fresh directory outside the checkout for the Relay rehearsal')
    path.mkdir(mode=0o700, exist_ok=False)
    return path


def require_build(root: Path, files: dict[str, bytes], expected: str, *, platform=sys.platform) -> None:
    """Recheck the source when handing off the final wheel, including launcher changes."""
    require_program(relay_source.source_files(root), files, expected, platform)


def require_program(crate: dict[str, bytes], files: dict[str, bytes], expected: str, platform: str) -> None:
    """Bind the program and notices to the exact exported crate and platform."""
    program = f'{DIRECTORY}/{program_name(platform)}'
    checker = f'{DIRECTORY}/{relay_artifact.checker_name(platform)}'
    expected_files = {program, f'{DIRECTORY}/{NOTICES}'}
    # The baseline release may predate the checker.
    if 'filesystem/Cargo.toml' in crate:
        expected_files.add(checker)
    if set(files) != expected_files:
        raise ValueError('expected only the Relay program, file checker and notices')
    digest = relay_artifact.build_identity(
        crate, files[program], files[f'{DIRECTORY}/{NOTICES}'], checker=files.get(checker), platform=platform,
    )
    if digest != expected:
        raise ValueError('Relay build digest differs from this platform, source, executable or notices')
    if checker in files:
        relay_artifact.check_target(files[checker], platform)


def _native_file(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_reparse_tag', 0):
        raise ValueError(f'invalid Relay build output: {path.name}')
    if info.st_nlink != 1 or not 0 < info.st_size <= MAX_MEMBER_BYTES:
        raise ValueError(f'invalid Relay build output: {path.name}')
    with path.open('rb') as stream:
        return residue.read_member(stream, info.st_size)


def verified_files(root: Path, native: Path, expected: str) -> dict[str, bytes]:
    """Verify against the build job's independent digest before inspecting native code."""
    from packaging.tags import sys_tags

    if wheel_tag() not in {str(tag) for tag in sys_tags()}:
        raise ValueError('this machine cannot install the Relay wheel')
    files = {f'{DIRECTORY}/{name}': _native_file(native / name) for name in native_files()}
    require_build(root, files, expected)
    for name in (program_name(), relay_artifact.checker_name()):
        relay_artifact.inspect_binary(native / name, files[f'{DIRECTORY}/{name}'])
    relay_source.compare(root, native)
    return files


def build(source: Path, files: dict[str, bytes], output: Path) -> Path:
    """Pass build data directly to Hatchling. No ambient switch can enable this in a release."""
    import relay_build_hook

    return relay_build_hook.platform_wheel(source, files, output, tag=wheel_tag(), program=program_name())


def _require_permission(item, platform):
    if platform != 'win32' and not (item.external_attr >> 16 & stat.S_IXUSR):
        raise ValueError('missing Relay executable permission in wheel')


def _wheel_bytes(archive, item, info):
    if item.filename in (f'{info}/RECORD', f'{info}/WHEEL') and item.file_size > MAX_METADATA_BYTES:
        raise ValueError('oversized Relay wheel metadata')
    with archive.open(item) as stream:
        return residue.read_member(stream, item.file_size)


def _check_tag(data, tag):
    metadata = BytesParser().parsebytes(data)
    fields = {'Tag': tag, 'Root-Is-Purelib': 'false', 'Wheel-Version': '1.0'}
    if metadata.defects or any(metadata.get_all(key) != [value] for key, value in fields.items()):
        raise ValueError('invalid platform WHEEL metadata')


def _file_record(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')
    return [f'sha256={digest}', str(len(data))]


def verify_metadata(path: Path, version: str, *, platform=sys.platform) -> None:
    """Check the tags, installed executable permissions and every RECORD row."""
    tag = wheel_tag(platform)
    if path.name != f'daecore-{version}-{tag}.whl':
        raise ValueError('unexpected Relay wheel filename')
    info = f'daecore-{version}.dist-info'
    record = f'{info}/RECORD'
    program = f'{DIRECTORY}/{program_name(platform)}'
    expected, rows = _inventory(path, info, program, platform)
    if not {program, f'{info}/WHEEL', record} <= expected.keys():
        raise ValueError('missing Relay program, WHEEL or RECORD')
    if 'daecore/workspace/_checker.py' in expected:
        if f'{DIRECTORY}/{relay_artifact.checker_name(platform)}' not in expected:
            raise ValueError('missing file checker in wheel')
    _verify_record(rows, expected)


def _inventory(path, info, program, platform):
    expected = {}
    record = f'{info}/RECORD'
    rows = ()
    with residue.bounded_zip(path) as archive:
        for item in archive.infolist():
            name = item.filename
            if name in expected or item.is_dir():
                raise ValueError('unexpected Relay wheel entry')
            if name in {program, f'{DIRECTORY}/{relay_artifact.checker_name(platform)}'}:
                _require_permission(item, platform)
            data = _wheel_bytes(archive, item, info)
            if name == f'{info}/WHEEL':
                _check_tag(data, wheel_tag(platform))
            if name == record:
                rows = csv.reader(io.StringIO(data.decode('utf-8')), strict=True)
                expected[name] = ['', '']
            else:
                expected[name] = _file_record(data)
    return expected, rows


def _check_row(row, expected):
    if not row or expected.pop(row[0], None) != row[1:]:
        raise ValueError('wheel RECORD differs from the archived files')


def _verify_record(rows, expected):
    try:
        for row in rows:
            _check_row(row, expected)
        if expected:
            raise ValueError('wheel RECORD differs from the archived files')
    except csv.Error as exc:
        raise ValueError('invalid wheel RECORD') from exc


def platform_payload(source: dict[str, str], platform: str = sys.platform) -> dict[str, str]:
    """Project only the expected side. Never discard unexpected files from an actual wheel."""
    # Verify independently of the builder and without build dependencies.
    expected = source.copy()
    for name, supported in [('_scoring/scorer.dll', ('win32',)), ('_scoring/scorer.so', ('linux',)),
                            ('_scoring/ettin.onnx', ('win32', 'linux')), ('_scoring/ettin-vulkan.onnx', ('win32', 'linux')),
                            ('_cuda/search.onnx', ('win32', 'linux')),
                            ('_cuda/cufft64_11.dll', ('win32',)), ('_cuda/libcufft.so', ('linux',)),
                            ('_cuda/libcurand.so', ('linux',))]:
        if platform not in supported:
            expected.pop(f'daecore/inference/{name}', None)
    return expected


def _reserved(name):
    folded = name.casefold()
    return folded == DIRECTORY or folded.startswith(f'{DIRECTORY}/')


def compare_members(original: dict[str, str], candidate: dict[str, str], version: str, files: dict[str, bytes],
                    *, platform: str = sys.platform) -> None:
    """Only two metadata files change. The Python package, licenses and entry points stay identical."""
    if any(_reserved(name) for name in original):
        raise ValueError('Relay wheel would overwrite an existing package member')
    expected = platform_payload(original, platform)
    expected.update({name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    _check_differences(expected, candidate, version)


def _check_differences(expected, candidate, version):
    changes = {name for name in expected.keys() | candidate.keys() if expected.get(name) != candidate.get(name)}
    permitted = {f'daecore-{version}.dist-info/{file}' for file in ('WHEEL', 'RECORD')}
    if changes != permitted:
        raise ValueError(f'unexpected Relay wheel differences: {sorted(changes ^ permitted)[:10]}')
