"""Release custody contract for the canonical builder.

Every check that gates publication is exercised through its failure, not only
its success: a custody instrument that can only be observed passing proves
nothing about what it would catch. Synthetic wheels and source archives keep
these tests independent of a real build.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLISH_WORKFLOW = ROOT / '.github' / 'workflows' / 'publish.yml'
VERSION = '9.9.9'

# The stale brand token is assembled rather than written so this file does not
# itself trip the residue scanner it exercises.
OLD_BRAND = 'me' + 'mex'

RUNTIME_PAYLOAD: dict[str, bytes] = {
    '_daecore_entry.py': b'def main():\n    return 0\n',
    'daecore/__init__.py': b'__version__ = "9.9.9"\n',
    'daecore/relay.py': b'def main():\n    return 0\n',
    'daecore/relay_support/__init__.py': b'"""Relay sources."""\n',
    'daecore/relay_support/diagnostics.py': b'def stderr_note(message):\n    return None\n',
    'daecore/relay_support/protocol.py': b'RELAY_PROTOCOL_VERSION = 1\n',
    'daecore/relay_support/uninstall_record.py': b'def read_uninstall():\n    return None\n',
    'daecore/relay_support/refusals.py': b'def explain_refusal():\n    return None\n',
    'daecore/relay_support/pinned_http.py': b'class HttpAttempt: pass\n',
    'daecore/relay_support/identity.py': b'def tcp_alive():\n    return False\n',
    'daecore/relay_support/startup_files.py': b'def boot_log_path(home):\n    return None\n',
    'daecore/relay_support/spawn_process.py': b'def process_status():\n    return None\n',
    'daecore/relay_support/spawn_records.py': b'SPAWN_OUTCOME_SCHEMA_VERSION = 1\n',
    'daecore/relay_support/spawn_tracking.py': b'def pending_spawn_active(home):\n    return False\n',
    'daecore/relay_support/spawn_broker.py': b'def relay_artifact_path():\n    return None\n',
    'daecore/relay_support/start_barriers.py': b'def native_lifecycle_state():\n    return None\n',
    'daecore/relay_support/spawn_launch.py': b'def service_command(cmd, env):\n    return cmd\n',
    'daecore/relay_support/startup.py': b'def maybe_spawn_daemon():\n    return False\n',
    'daecore/relay_support/broker_entry.py': b'def main():\n    return 0\n',
    'daecore/setup/templates/constitution-section.md.tmpl': b'# template\n',
    'daecore/scripts/mcp_launcher.py': b'def main():\n    return 0\n',
    'daecore/data/rerank_calibration.json': b'{"calibrations": []}\n',
    'daecore/templates/global-config.toml': b'[global]\n',
    'daecore/_release/python-version': b'3.14.8\n',
    'daecore/_release/runtime.lock': b'rich==1\n',
    'daecore/_release/tools.lock': b'uv==1\n',
    'daecore/_release/handover.lock': b'psutil==1\n',
    'daecore/_release/core.lock': b'daecore-core==1\n',
    'daecore/_release/overlay-cuda.lock': b'onnxruntime-gpu==1\n',
    'daecore/_release/overlay-cuda.records': b'0  nvidia-1-py3-none-any.whl\n',
    'daecore/_release/overlay-cuda.sizes': b'1  win32\n',
    'daecore/_release/overlay-vulkan.lock': b'onnxruntime-ep-webgpu==1\n',
    'daecore/_release/overlay-vulkan.sizes': b'1  win32\n',
    'daecore/_release/overlay-metal.lock': b'onnxruntime-ep-webgpu==1\n',
    'daecore/_release/overlay-metal.sizes': b'1  darwin\n',
}

SDIST_METADATA: dict[str, bytes] = {
    'pyproject.toml': b'[project]\nname = "daecore"\n',
    'README.md': b'# daecore\n',
    'LICENSE': b'Apache-2.0\n',
    'CHANGELOG.md': b'# changelog\n',
    'docs/limitations.md': b'# limitations\n',
    '.gitignore': b'dist/\n',
    'docs/quickstart.md': b'# quickstart\n',
    'scripts/relay_build_hook.py': b'class RelayFreshness:\n    pass\n',
    'scripts/relay_bundle.py': b'def require_fresh(root):\n    return None\n',
}




def _core_metadata(version: str, name: str = 'daecore') -> bytes:
    return (
        f'Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n\nA body line.\n'
    ).encode()


def _write_frozen_zip_member(
    archive: zipfile.ZipFile, name: str, data: bytes,
) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def write_wheel(
    path: Path,
    *,
    version: str = VERSION,
    payload: dict[str, bytes] | None = None,
    metadata_version: str | None = None,
    metadata_name: str = 'daecore',
    extra_metadata: dict[str, bytes] | None = None,
) -> Path:
    payload = RUNTIME_PAYLOAD if payload is None else payload
    dist_info = f'daecore-{version}.dist-info'
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in sorted(payload.items()):
            _write_frozen_zip_member(zf, name, data)
        _write_frozen_zip_member(
            zf,
            f'{dist_info}/METADATA',
            _core_metadata(metadata_version or version, metadata_name),
        )
        _write_frozen_zip_member(zf, f'{dist_info}/WHEEL', b'Wheel-Version: 1.0\n')
        _write_frozen_zip_member(
            zf, f'{dist_info}/RECORD', b'daecore/__init__.py,,\n',
        )
        for name, data in sorted((extra_metadata or {}).items()):
            _write_frozen_zip_member(zf, f'{dist_info}/{name}', data)
    return path


def write_sdist(
    path: Path,
    *,
    version: str = VERSION,
    payload: dict[str, bytes] | None = None,
    root: str | None = None,
    pkg_info_version: str | None = None,
    extra: dict[str, bytes] | None = None,
) -> Path:
    payload = RUNTIME_PAYLOAD if payload is None else payload
    root = root or f'daecore-{version}'
    members: dict[str, bytes] = {f'src/{name}': data for name, data in payload.items()}
    members['PKG-INFO'] = _core_metadata(pkg_info_version or version)
    members.update(SDIST_METADATA)
    members.update(extra or {})
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode='w') as tf:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(f'{root}/{name}')
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    path.write_bytes(gzip.compress(tar_bytes.getvalue(), mtime=0))
    return path


def make_packages(tmp_path: Path, **kwargs) -> Path:
    """Write a well-formed package directory holding one wheel and one sdist."""
    packages = tmp_path / 'packages'
    packages.mkdir(parents=True, exist_ok=True)
    write_wheel(packages / f'daecore-{VERSION}-py3-none-any.whl', **kwargs)
    write_sdist(packages / f'daecore-{VERSION}.tar.gz', **kwargs)
    return packages


def make_bundle(build_release, tmp_path: Path, **kwargs) -> tuple[Path, dict]:
    packages = make_packages(tmp_path, **kwargs)
    wheel_path, sdist_path = build_release.select_artifacts(packages)
    manifest = build_release.build_manifest(
        version=VERSION,
        revision='0123456789abcdef0123456789abcdef01234567',
        dirty=False,
        release_tag=f'v{VERSION}',
        wheel=build_release.read_wheel(wheel_path, VERSION),
        sdist=build_release.read_sdist(sdist_path, VERSION),
    )
    return packages, manifest


def reseal(build_release, manifest: dict, kind: str, packages: Path) -> None:
    """Forge the outer artifact digest so member checks are tested on their own."""
    entry = manifest['artifacts'][kind]
    size, sha256 = build_release._artifact_identity(packages / entry['filename'])
    entry['size'] = size
    entry['sha256'] = sha256


# ---------------------------------------------------------------------------
# Exactly one wheel and one source archive
# ---------------------------------------------------------------------------

def test_zero_wheels_fails(build_release, tmp_path: Path) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    write_sdist(packages / f'daecore-{VERSION}.tar.gz')

    with pytest.raises(build_release.ReleaseError, match='exactly one wheel, found 0'):
        build_release.select_artifacts(packages)


def test_multiple_wheels_fails(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    write_wheel(packages / 'daecore-9.9.9-py3-none-win_amd64.whl')

    with pytest.raises(build_release.ReleaseError, match='exactly one wheel, found 2'):
        build_release.select_artifacts(packages)


def test_zero_source_archives_fails(build_release, tmp_path: Path) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    write_wheel(packages / f'daecore-{VERSION}-py3-none-any.whl')

    with pytest.raises(build_release.ReleaseError, match='exactly one source archive, found 0'):
        build_release.select_artifacts(packages)


def test_multiple_source_archives_fails(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    write_sdist(packages / 'daecore-9.9.9.post1.tar.gz')

    with pytest.raises(build_release.ReleaseError, match='exactly one source archive, found 2'):
        build_release.select_artifacts(packages)


def test_unexpected_distribution_entry_fails(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    (packages / 'daecore-9.9.9.zip').write_bytes(b'not a distribution')

    with pytest.raises(build_release.ReleaseError, match='unexpected entries'):
        build_release.select_artifacts(packages)


# ---------------------------------------------------------------------------
# Version, tag, and candidate-tree identity
# ---------------------------------------------------------------------------

def test_version_identity_holds_for_a_consistent_pair(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    wheel_path, sdist_path = build_release.select_artifacts(packages)

    assert build_release.require_version_identity(
        version=VERSION,
        wheel=build_release.read_wheel(wheel_path, VERSION),
        sdist=build_release.read_sdist(sdist_path, VERSION),
    ) is None


def test_wheel_filename_version_mismatch_fails(build_release, tmp_path: Path) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    wheel_path = write_wheel(packages / 'daecore-1.2.3-py3-none-any.whl')
    sdist_path = write_sdist(packages / f'daecore-{VERSION}.tar.gz')

    with pytest.raises(build_release.ReleaseError, match='wheel filename'):
        build_release.require_version_identity(
            version=VERSION,
            wheel=build_release.read_wheel(wheel_path, VERSION),
            sdist=build_release.read_sdist(sdist_path, VERSION),
        )


def test_wheel_metadata_version_mismatch_fails(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    wheel_path = write_wheel(
        packages / f'daecore-{VERSION}-py3-none-any.whl',
        metadata_version='1.2.3',
    )
    sdist_path = packages / f'daecore-{VERSION}.tar.gz'

    with pytest.raises(build_release.ReleaseError, match="wheel METADATA declares version '1.2.3'"):
        build_release.require_version_identity(
            version=VERSION,
            wheel=build_release.read_wheel(wheel_path, VERSION),
            sdist=build_release.read_sdist(sdist_path, VERSION),
        )


def test_source_archive_pkg_info_version_mismatch_fails(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    wheel_path = packages / f'daecore-{VERSION}-py3-none-any.whl'
    sdist_path = write_sdist(packages / f'daecore-{VERSION}.tar.gz', pkg_info_version='1.2.3')

    with pytest.raises(build_release.ReleaseError, match='PKG-INFO declares version'):
        build_release.require_version_identity(
            version=VERSION,
            wheel=build_release.read_wheel(wheel_path, VERSION),
            sdist=build_release.read_sdist(sdist_path, VERSION),
        )


def test_source_archive_root_version_mismatch_fails(build_release, tmp_path: Path) -> None:
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', root='daecore-1.2.3')

    with pytest.raises(build_release.ReleaseError, match='source archive root'):
        build_release.read_sdist(sdist_path, VERSION)


def test_wheel_carrying_foreign_distribution_metadata_fails(build_release, tmp_path: Path) -> None:
    wheel_path = tmp_path / f'daecore-{VERSION}-py3-none-any.whl'
    write_wheel(wheel_path)
    with zipfile.ZipFile(wheel_path, 'a') as zf:
        zf.writestr('daecore-1.2.3.dist-info/METADATA', _core_metadata('1.2.3'))

    with pytest.raises(build_release.ReleaseError, match='metadata for another version'):
        build_release.read_wheel(wheel_path, VERSION)


def test_release_tag_mismatch_fails(build_release) -> None:
    with pytest.raises(build_release.ReleaseError, match='does not match the package version'):
        build_release.require_production_candidate(
            version=VERSION, release_tag='v1.2.3', dirty=False,
        )


def test_dirty_production_candidate_fails(build_release) -> None:
    with pytest.raises(build_release.ReleaseError, match='clean tree'):
        build_release.require_production_candidate(
            version=VERSION, release_tag=f'v{VERSION}', dirty=True,
        )


def test_production_candidate_needs_a_complete_core_lock(build_release, tmp_path: Path, monkeypatch) -> None:
    lock_runtime = build_release.lock_runtime
    core_lock = tmp_path / 'core.lock'
    core_lock.write_text(f'{lock_runtime.core_requirement()}\n', encoding='utf-8')
    monkeypatch.setattr(lock_runtime, 'CORE_LOCK', core_lock)

    with pytest.raises(build_release.ReleaseError, match=r'core\.lock names 0 wheels'):
        build_release.require_production_candidate(
            version=VERSION, release_tag=f'v{VERSION}', dirty=False,
        )


def test_production_candidate_accepts_a_complete_core_lock(build_release, tmp_path: Path, monkeypatch) -> None:
    lock_runtime = build_release.lock_runtime
    core_lock = tmp_path / 'core.lock'
    core_lock.write_text(
        f'{lock_runtime.core_requirement()} \\\n'
        f'    --hash=sha256:{"a" * 64} \\\n'
        f'    --hash=sha256:{"b" * 64} \\\n'
        f'    --hash=sha256:{"c" * 64}\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(lock_runtime, 'CORE_LOCK', core_lock)
    monkeypatch.setattr(lock_runtime, 'require_core_tag', lambda: 'core-v1.2.3')

    assert build_release.require_production_candidate(
        version=VERSION, release_tag=f'v{VERSION}', dirty=False,
    ) is None


def test_production_candidate_allows_independent_core_development(
    build_release, tmp_path: Path, monkeypatch,
) -> None:
    """The app tested and ships the pinned Core even when the checkout builds a newer one."""
    lock_runtime = build_release.lock_runtime
    core_lock = tmp_path / 'core.lock'
    core_lock.write_text(
        f'{lock_runtime.core_requirement()} \\\n' + ' \\\n'.join(
            f'    --hash=sha256:{letter * 64}' for letter in 'abc') + '\n', encoding='utf-8')
    monkeypatch.setattr(lock_runtime, 'CORE_LOCK', core_lock)
    monkeypatch.setattr(lock_runtime, 'require_core_tag', lambda: 'core-v1.2.3')
    monkeypatch.setattr(lock_runtime, 'core_state', lambda: ('changed', ['core/Cargo.lock', 'core/src/index.rs']))

    build_release.require_production_candidate(version=VERSION, release_tag=f'v{VERSION}', dirty=False)

    def untagged():
        raise lock_runtime.LockError('core.lock has hashes, but the tag core-v1.2.3 is not in this clone')

    monkeypatch.setattr(lock_runtime, 'require_core_tag', untagged)
    with pytest.raises(build_release.ReleaseError, match='is not in this clone'):
        build_release.require_production_candidate(version=VERSION, release_tag=f'v{VERSION}', dirty=False)


def test_rehearsal_may_build_from_a_dirty_tree(build_release) -> None:
    assert build_release.require_production_candidate(
        version=VERSION, release_tag=None, dirty=True,
    ) is None


# ---------------------------------------------------------------------------
# Required contents
# ---------------------------------------------------------------------------

def test_wheel_missing_a_required_member_fails(build_release, tmp_path: Path) -> None:
    payload = {k: v for k, v in RUNTIME_PAYLOAD.items() if k != 'daecore/scripts/mcp_launcher.py'}
    wheel_path = write_wheel(tmp_path / f'daecore-{VERSION}-py3-none-any.whl', payload=payload)
    contents = build_release.read_wheel(wheel_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='mcp_launcher.py'):
        build_release.require_runtime_payload('wheel', contents.runtime)


def test_source_archive_missing_a_required_member_fails(build_release, tmp_path: Path) -> None:
    payload = {
        k: v for k, v in RUNTIME_PAYLOAD.items()
        if k != 'daecore/data/rerank_calibration.json'
    }
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', payload=payload)
    contents = build_release.read_sdist(sdist_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='rerank_calibration.json'):
        build_release.require_runtime_payload('source archive', contents.runtime)


@pytest.mark.parametrize('omitted', ['scripts/relay_build_hook.py', 'scripts/relay_bundle.py'])
def test_source_archive_missing_a_wheel_build_input_fails(build_release, tmp_path: Path, monkeypatch, omitted) -> None:
    # The manifest records the incomplete archive itself, so only the build-input check can object.
    monkeypatch.delitem(SDIST_METADATA, omitted)
    packages, manifest = make_bundle(build_release, tmp_path)
    refusal = f'source archive is missing its wheel build inputs: {omitted}'

    with pytest.raises(build_release.ReleaseError, match=refusal):
        build_release.require_sdist_build_inputs(
            build_release.read_sdist(packages / f'daecore-{VERSION}.tar.gz', VERSION),
        )
    assert [problem for problem in build_release.verify_bundle(manifest, packages)
            if problem.startswith(refusal)] != []
    # A baseline built before this input was required is still bound by its own custody.
    assert build_release.verify_bundle(manifest, packages, require_contents=False) == []


def test_a_baseline_is_held_to_the_same_path_rules(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(
        build_release, tmp_path, payload={**RUNTIME_PAYLOAD, 'daecore/eval/__init__.py': b'EVAL = 1\n'},
    )
    for require_contents in (True, False):
        assert any(
            'evaluation package' in problem
            for problem in build_release.verify_bundle(manifest, packages, require_contents=require_contents)
        )
    packages, manifest = make_bundle(
        build_release, tmp_path / 'cached',
        payload={**RUNTIME_PAYLOAD, 'daecore/__pycache__/stale.cpython-312.pyc': b'\x00'},
    )
    assert any(
        'bytecode' in problem
        for problem in build_release.verify_bundle(manifest, packages, require_contents=False)
    )


def test_missing_template_directory_fails(build_release, tmp_path: Path) -> None:
    payload = {
        k: v for k, v in RUNTIME_PAYLOAD.items()
        if not k.startswith('daecore/setup/templates/')
    }
    wheel_path = write_wheel(tmp_path / f'daecore-{VERSION}-py3-none-any.whl', payload=payload)
    contents = build_release.read_wheel(wheel_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='daecore/setup/templates/'):
        build_release.require_runtime_payload('wheel', contents.runtime)


def test_removing_a_package_data_declaration_fails_the_build(build_release) -> None:
    pyproject = {
        'tool': {'hatch': {'build': {'targets': {'wheel': {
            'packages': ['src/daecore'],
            'artifacts': [
                'src/daecore/setup/templates/**',
                'src/daecore/scripts/**',
                # rerank_calibration.json deliberately dropped
                'src/daecore/templates/global-config.toml',
                'src/daecore/_release/**',
            ],
            'force-include': {'src/_daecore_entry.py': '_daecore_entry.py'},
        }}}}},
    }

    with pytest.raises(build_release.ReleaseError, match='rerank_calibration.json'):
        build_release.require_declarations_cover_required_payload(pyproject)


def test_package_declaration_alone_does_not_cover_data_assets(build_release) -> None:
    """`packages` ships modules; a data asset needs its own declaration."""
    pyproject = {
        'tool': {'hatch': {'build': {'targets': {'wheel': {
            'packages': ['src/daecore'],
            'force-include': {'src/_daecore_entry.py': '_daecore_entry.py'},
        }}}}},
    }

    with pytest.raises(build_release.ReleaseError, match='rerank_calibration.json'):
        build_release.require_declarations_cover_required_payload(pyproject)


# ---------------------------------------------------------------------------
# Forbidden residue
# ---------------------------------------------------------------------------

def test_wheel_bytecode_cache_residue_fails(build_release, tmp_path: Path) -> None:
    payload = {**RUNTIME_PAYLOAD, 'daecore/__pycache__/setup.cpython-312.pyc': b'\x00\x01'}
    wheel_path = write_wheel(tmp_path / f'daecore-{VERSION}-py3-none-any.whl', payload=payload)
    contents = build_release.read_wheel(wheel_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='__pycache__'):
        build_release.require_clean_residue(contents.residue)


def test_source_archive_private_canon_leak_fails(build_release, tmp_path: Path) -> None:
    extra = {'docs/master-design/design-canon.md': b'# private canon\n'}
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', extra=extra)
    contents = build_release.read_sdist(sdist_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='private design canon'):
        build_release.require_clean_residue(contents.residue)


def test_source_archive_development_surface_leak_fails(build_release, tmp_path: Path) -> None:
    sdist_path = write_sdist(
        tmp_path / f'daecore-{VERSION}.tar.gz',
        extra={'eval/golden_set.jsonl': b'{"query": "x"}\n'},
    )

    with pytest.raises(build_release.ReleaseError, match='unexpected source-archive member'):
        build_release.read_sdist(sdist_path, VERSION)


@pytest.mark.parametrize('name', ['docs/development/tests.md', 'docs/development/nested/rules.md'])
def test_development_documentation_leak_fails_for_either_archive(build_release, tmp_path, name):
    wheel = write_wheel(tmp_path / f'daecore-{VERSION}-py3-none-any.whl',
                        payload={**RUNTIME_PAYLOAD, name: b'# development\n'})
    sdist = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', extra={name: b'# development\n'})
    with pytest.raises(build_release.ReleaseError, match='unexpected wheel member'):
        build_release.read_wheel(wheel, VERSION)
    for residue in (build_release.residue.scan_wheel(wheel), build_release.read_sdist(sdist, VERSION).residue):
        with pytest.raises(build_release.ReleaseError, match='development documentation'):
            build_release.require_clean_residue(residue)


def test_source_archive_refuses_the_removed_root_limitations_page(build_release, tmp_path):
    sdist = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', extra={'LIMITATIONS.md': b'old path'})
    with pytest.raises(build_release.ReleaseError, match='unexpected source-archive member'):
        build_release.read_sdist(sdist, VERSION)


def test_stale_brand_string_residue_fails(build_release, tmp_path: Path) -> None:
    payload = {**RUNTIME_PAYLOAD, 'daecore/legacy.py': f'CLIENT = "{OLD_BRAND}"\n'.encode()}
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', payload=payload)
    contents = build_release.read_sdist(sdist_path, VERSION)

    with pytest.raises(build_release.ReleaseError, match='old brand identifier'):
        build_release.require_clean_residue(contents.residue)


def test_residue_verdict_requires_readable_text(build_release) -> None:
    """A scan that decoded nothing is not evidence of a clean artifact."""
    unread = build_release.residue.ScanResult('daecore.whl', (), 12, 0)

    with pytest.raises(build_release.ReleaseError, match='no readable text'):
        build_release.require_clean_residue(unread)


def test_source_tree_scan_does_not_apply_distribution_path_rules(
    build_release, tmp_path: Path,
) -> None:
    """Path rules ask what belongs in a distribution; a working tree is exempt."""
    package = tmp_path / 'src' / 'daecore'
    (package / '__pycache__').mkdir(parents=True)
    (package / '__pycache__' / 'paths.cpython-312.pyc').write_bytes(b'\x00\x01')
    (package / 'paths.py').write_text('VALUE = 1\n', encoding='utf-8')

    result = build_release.residue.scan_source_tree(tmp_path)

    assert result.hits == ()
    assert result.text_members == 1


def test_residue_verdict_requires_members(build_release) -> None:
    with pytest.raises(build_release.ReleaseError, match='no members to scan'):
        build_release.require_clean_residue(build_release.residue.ScanResult('x.whl', (), 0, 0))


# ---------------------------------------------------------------------------
# Wheel / source runtime equivalence
# ---------------------------------------------------------------------------

def test_normalized_runtime_payloads_are_compared_and_match(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    wheel_path, sdist_path = build_release.select_artifacts(packages)
    wheel = build_release.read_wheel(wheel_path, VERSION)
    sdist = build_release.read_sdist(sdist_path, VERSION)

    assert build_release.compare_runtime_payloads(wheel, sdist) is None
    assert len(wheel.runtime) == len(RUNTIME_PAYLOAD)


def test_runtime_content_drift_between_formats_fails(build_release, tmp_path: Path) -> None:
    wheel_path = write_wheel(tmp_path / f'daecore-{VERSION}-py3-none-any.whl')
    drifted = {**RUNTIME_PAYLOAD, 'daecore/__init__.py': b'__version__ = "other"\n'}
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz', payload=drifted)

    with pytest.raises(build_release.ReleaseError, match='content drift'):
        build_release.compare_runtime_payloads(
            build_release.read_wheel(wheel_path, VERSION),
            build_release.read_sdist(sdist_path, VERSION),
        )


def test_runtime_member_present_in_only_one_format_fails(build_release, tmp_path: Path) -> None:
    wheel_path = write_wheel(
        tmp_path / f'daecore-{VERSION}-py3-none-any.whl',
        payload={**RUNTIME_PAYLOAD, 'daecore/extra.py': b'extra\n'},
    )
    sdist_path = write_sdist(tmp_path / f'daecore-{VERSION}.tar.gz')

    with pytest.raises(build_release.ReleaseError, match='wheel-only'):
        build_release.compare_runtime_payloads(
            build_release.read_wheel(wheel_path, VERSION),
            build_release.read_sdist(sdist_path, VERSION),
        )


def test_empty_runtime_payloads_are_not_a_passing_comparison(build_release) -> None:
    empty = build_release.ArchiveContents(
        path=Path('x'), filename='x', size=0, sha256='', members=(), runtime=(),
        metadata_members=(), core_metadata=None,
        residue=build_release.residue.ScanResult('x', (), 0, 0),
    )

    with pytest.raises(build_release.ReleaseError, match='proves nothing'):
        build_release.compare_runtime_payloads(empty, empty)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_manifest_serialization_is_deterministic(build_release, tmp_path: Path) -> None:
    _, first = make_bundle(build_release, tmp_path / 'a')
    _, second = make_bundle(build_release, tmp_path / 'b')

    assert build_release.serialize_manifest(first) == build_release.serialize_manifest(second)


def test_manifest_carries_no_timestamp_or_machine_path(build_release, tmp_path: Path) -> None:
    _, manifest = make_bundle(build_release, tmp_path)
    text = build_release.serialize_manifest(manifest)

    assert not re.search(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}', text)
    assert not re.search(r'[A-Za-z]:\\\\', text)
    assert str(tmp_path) not in text
    assert json.loads(text) == manifest


def test_manifest_binds_the_full_custody_contract(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    wheel = manifest['artifacts']['wheel']

    assert manifest['builder_contract'] == build_release.BUILDER_CONTRACT
    assert manifest['package'] == {'name': 'daecore', 'version': VERSION}
    assert manifest['source']['dirty'] is False
    assert manifest['release']['production_eligible'] is True
    assert wheel['size'] == (packages / wheel['filename']).stat().st_size
    assert manifest['runtime_payload']['member_count'] == len(RUNTIME_PAYLOAD)
    assert [entry['path'] for entry in wheel['members']] == sorted(
        entry['path'] for entry in wheel['members']
    )


def test_untagged_build_is_marked_not_production_eligible(build_release, tmp_path: Path) -> None:
    packages = make_packages(tmp_path)
    wheel_path, sdist_path = build_release.select_artifacts(packages)
    manifest = build_release.build_manifest(
        version=VERSION, revision='abc', dirty=True, release_tag=None,
        wheel=build_release.read_wheel(wheel_path, VERSION),
        sdist=build_release.read_sdist(sdist_path, VERSION),
    )

    assert manifest['release']['production_eligible'] is False
    assert 'rehearsal' in manifest['release']['ineligible_reason']
    assert 'dirty' in manifest['release']['ineligible_reason']


# ---------------------------------------------------------------------------
# Reusable bundle verification
# ---------------------------------------------------------------------------

def test_verify_accepts_an_untouched_bundle(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)

    assert build_release.verify_bundle(manifest, packages) == []


@pytest.mark.parametrize('require_contents', [True, False])
def test_verify_detects_artifact_byte_tampering(build_release, tmp_path: Path, require_contents) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    wheel_path = packages / manifest['artifacts']['wheel']['filename']
    with wheel_path.open('ab') as handle:
        handle.write(b'tamper')

    problems = build_release.verify_bundle(manifest, packages, require_contents=require_contents)

    assert any('SHA-256' in problem for problem in problems)
    assert any('bytes, manifest records' in problem for problem in problems)


def test_verify_detects_a_member_added_under_a_forged_digest(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    write_wheel(
        packages / manifest['artifacts']['wheel']['filename'],
        payload={**RUNTIME_PAYLOAD, 'daecore/smuggled.py': b'payload\n'},
    )
    reseal(build_release, manifest, 'wheel', packages)

    problems = build_release.verify_bundle(manifest, packages)

    assert any('member added: daecore/smuggled.py' in problem for problem in problems)
    assert any('runtime payload identity' in problem for problem in problems)


def test_verify_detects_a_removed_member(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    payload = {k: v for k, v in RUNTIME_PAYLOAD.items() if k != 'daecore/__init__.py'}
    write_sdist(packages / manifest['artifacts']['sdist']['filename'], payload=payload)
    reseal(build_release, manifest, 'sdist', packages)

    problems = build_release.verify_bundle(manifest, packages)

    assert any('member removed: src/daecore/__init__.py' in problem for problem in problems)


def test_verify_detects_member_content_drift(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    write_wheel(
        packages / manifest['artifacts']['wheel']['filename'],
        payload={**RUNTIME_PAYLOAD, 'daecore/__init__.py': b'__version__ = "tampered"\n'},
    )
    reseal(build_release, manifest, 'wheel', packages)

    problems = build_release.verify_bundle(manifest, packages)

    assert any('member content changed: daecore/__init__.py' in problem for problem in problems)


def test_verify_detects_a_missing_artifact(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    (packages / manifest['artifacts']['sdist']['filename']).unlink()

    problems = build_release.verify_bundle(manifest, packages)

    assert any('sdist named by the manifest is missing' in problem for problem in problems)


def test_verify_detects_a_renamed_artifact(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    wheel_path = packages / manifest['artifacts']['wheel']['filename']
    wheel_path.rename(packages / 'daecore-9.9.9-py3-none-win_amd64.whl')

    problems = build_release.verify_bundle(manifest, packages)

    assert any('wheel named by the manifest is missing' in problem for problem in problems)
    assert any('unexpected file' in problem for problem in problems)


def test_verify_detects_an_added_file(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    (packages / 'daecore-9.9.9-py3-none-any.whl.asc').write_bytes(b'signature')

    problems = build_release.verify_bundle(manifest, packages)

    assert any('unexpected file' in problem for problem in problems)


def test_verify_rejects_a_foreign_builder_contract(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    manifest['builder_contract'] = 'someone-elses-builder/1'

    problems = build_release.verify_bundle(manifest, packages)

    assert problems == [
        "manifest builder contract 'someone-elses-builder/1' "
        f"is not {build_release.BUILDER_CONTRACT!r}"
    ]


def test_verify_rejects_a_manifest_missing_custody_fields(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    del manifest['runtime_payload']['identity']

    problems = build_release.verify_bundle(manifest, packages)

    assert problems == ['manifest runtime payload identity None is not a SHA-256 digest']


def test_verify_rejects_a_bundle_whose_formats_diverged(build_release, tmp_path: Path) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    write_sdist(
        packages / manifest['artifacts']['sdist']['filename'],
        payload={**RUNTIME_PAYLOAD, 'daecore/__init__.py': b'__version__ = "divergent"\n'},
    )
    reseal(build_release, manifest, 'sdist', packages)

    problems = build_release.verify_bundle(manifest, packages)

    assert any('same runtime payload' in problem for problem in problems)


# ---------------------------------------------------------------------------
# Metadata validation tooling
# ---------------------------------------------------------------------------

def _fake_run(results: list[subprocess.CompletedProcess]):
    calls: list[list[str]] = []

    def runner(cmd, **kwargs):
        calls.append(list(cmd))
        return results[len(calls) - 1]

    return runner, calls


def test_missing_twine_is_a_loud_failure(build_release, monkeypatch: pytest.MonkeyPatch) -> None:
    runner, calls = _fake_run([
        subprocess.CompletedProcess([], 1, '', 'No module named twine'),
    ])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    with pytest.raises(build_release.ReleaseError, match='Twine is not available'):
        build_release.run_twine_check([Path('daecore.whl')])

    assert calls == [[build_release.sys.executable, '-m', 'twine', '--version']]


def test_twine_metadata_rejection_is_reported_as_such(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, calls = _fake_run([
        subprocess.CompletedProcess([], 0, 'twine version 5.0.0\n', ''),
        subprocess.CompletedProcess([], 1, 'Checking daecore.whl: FAILED\n', ''),
    ])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    with pytest.raises(build_release.ReleaseError, match='twine check rejected'):
        build_release.run_twine_check([Path('daecore.whl')])

    assert calls[1][:4] == [build_release.sys.executable, '-m', 'twine', 'check']


def test_twine_check_passes_both_artifacts(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, calls = _fake_run([
        subprocess.CompletedProcess([], 0, 'twine version 5.0.0\n', ''),
        subprocess.CompletedProcess([], 0, 'Checking: PASSED\n', ''),
    ])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    assert build_release.run_twine_check([Path('a.whl'), Path('a.tar.gz')]) is None
    assert calls[1][-2:] == ['a.whl', 'a.tar.gz']


# ---------------------------------------------------------------------------
# Output location
# ---------------------------------------------------------------------------

def test_build_mode_has_no_output_directory_option(build_release) -> None:
    """A caller-selected build directory would be a recursive-delete surface."""
    with pytest.raises(SystemExit):
        build_release.parse_args(['--output-dir', str(Path.home())])


def test_verification_keeps_a_read_only_packages_directory_option(build_release) -> None:
    args = build_release.parse_args(['--verify-manifest', 'm.json', '--packages-dir', 'bundle'])

    assert args.verify_manifest == Path('m.json')
    assert args.packages_dir == Path('bundle')


def test_output_root_refuses_any_directory_but_the_repository_one(
    build_release, tmp_path: Path,
) -> None:
    stray = tmp_path / 'dist'
    stray.mkdir()
    (stray / 'notes.txt').write_text('not a release artifact', encoding='utf-8')

    with pytest.raises(build_release.ReleaseError, match='release output directory must be'):
        build_release.reset_output_root(stray)

    assert (stray / 'notes.txt').exists()


def test_output_root_refuses_a_reparse_indirection(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symlinked or junctioned dist/ must not be cleared recursively."""
    monkeypatch.setattr(build_release, '_is_path_indirection', lambda path: True)

    with pytest.raises(build_release.ReleaseError, match='symlink or reparse point'):
        build_release.reset_output_root(build_release.DEFAULT_OUTPUT_ROOT)


def test_ordinary_directories_are_not_reported_as_indirections(
    build_release, tmp_path: Path,
) -> None:
    assert build_release._is_path_indirection(tmp_path) is False
    assert build_release._is_path_indirection(tmp_path / 'absent') is False


# ---------------------------------------------------------------------------
# The release workflow must not bypass the builder
# ---------------------------------------------------------------------------

def _publish_steps() -> list[dict]:
    workflow = yaml.safe_load(PUBLISH_WORKFLOW.read_text(encoding='utf-8'))
    return [
        step for job in ('package', 'publish')
        for step in workflow['jobs'][job]['steps']
    ]


def test_publish_workflow_builds_through_the_canonical_builder() -> None:
    scripts = ' '.join(step.get('run', '') for step in _publish_steps())

    assert 'scripts/build_release.py' in scripts


def test_publish_workflow_never_runs_a_plain_build() -> None:
    scripts = ' '.join(step.get('run', '') for step in _publish_steps())

    assert not re.search(r'python\s+-m\s+build\b', scripts)


def test_publish_workflow_supplies_the_release_tag() -> None:
    steps = _publish_steps()
    tagged = [
        step for step in steps
        if '--release-tag' in step.get('run', '')
        and 'release.tag_name' in json.dumps(step.get('env', {}))
    ]

    assert tagged, 'no step passes the GitHub release tag to the builder'


def test_publish_workflow_refuses_a_release_event_without_a_tag() -> None:
    """A tagless release must fail, not fall through to a publishable rehearsal."""
    builder = next(step for step in _publish_steps() if '--release-tag' in step.get('run', ''))

    assert 'github.event_name' in json.dumps(builder.get('env', {}))
    assert re.search(r'-z\s+"\$RELEASE_TAG"', builder['run'])
    assert 'exit 1' in builder['run']


def test_publish_workflow_installs_twine() -> None:
    """Twine checks the metadata the builder writes, and comes by hash like the rest of the build tools."""
    scripts = ' '.join(step.get('run', '') for step in _publish_steps())
    lock = (ROOT / '.github' / 'release-tools.lock').read_text(encoding='utf-8')

    assert 'pip install --require-hashes -r .github/release-tools.lock' in scripts
    assert re.search(r'^twine==\S+ \\$', lock, re.MULTILINE)


def test_publish_workflow_uploads_the_custody_bundle() -> None:
    uploads = [
        step for step in _publish_steps()
        if str(step.get('uses', '')).startswith('actions/upload-artifact')
    ]

    assert len(uploads) == 1
    paths = uploads[0]['with']['path']
    assert 'dist/packages/' in paths
    assert 'dist/release-custody.json' in paths


def test_publish_workflow_gives_the_publisher_only_the_package_directory() -> None:
    publishers = [
        step for step in _publish_steps()
        if str(step.get('uses', '')).startswith('pypa/gh-action-pypi-publish')
    ]

    assert len(publishers) == 1
    assert publishers[0]['with']['packages-dir'] == 'dist/packages'
    assert publishers[0]['if'] == "github.event_name == 'release'"


def test_publish_workflow_checks_out_tags_for_the_source_binding() -> None:
    """The tag-to-HEAD proof needs the tag object, not just its commit."""
    checkout = next(
        step for step in _publish_steps()
        if str(step.get('uses', '')).startswith('actions/checkout')
    )

    assert checkout['with']['fetch-depth'] == 0


# ---------------------------------------------------------------------------
# The typed manifest contract
# ---------------------------------------------------------------------------

def _set(manifest: dict, dotted: str, value) -> dict:
    node = manifest
    keys = dotted.split('.')
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    return manifest


def manifest_for(build_release, packages: Path) -> dict:
    """Build a self-consistent manifest over whatever those archives contain."""
    wheel_path, sdist_path = build_release.select_artifacts(packages)
    return build_release.build_manifest(
        version=VERSION,
        revision='0123456789abcdef0123456789abcdef01234567',
        dirty=False,
        release_tag=f'v{VERSION}',
        wheel=build_release.read_wheel(wheel_path, VERSION),
        sdist=build_release.read_sdist(sdist_path, VERSION),
    )


MANIFEST_DEFECTS = [
    ('builder_contract', 'someone-elses-builder/1', 'builder contract'),
    ('manifest_version', 99, 'manifest version'),
    ('package.name', 'notdaecore', 'package name'),
    ('package.version', '', 'package version'),
    ('package.version', 'nightly', 'package version'),
    ('package.version', 5, 'package version'),
    ('source.revision', 'HEAD', 'Git commit id'),
    ('source.revision', 'zzzz', 'Git commit id'),
    ('source.dirty', 'false', 'is not a boolean'),
    ('source.dirty', True, 'dirty candidate tree'),
    ('release.production_eligible', 'yes', 'is not a boolean'),
    ('release.production_eligible', 1, 'is not a boolean'),
    ('release.release_tag', 'v1.2.3', 'does not match version'),
    ('release.release_tag', None, 'does not match version'),
    ('release.ineligible_reason', 'stale note', 'with an ineligible reason'),
    ('artifacts.wheel.filename', '/tmp/daecore-9.9.9-py3-none-any.whl', 'plain basename'),
    ('artifacts.wheel.filename', '../daecore-9.9.9-py3-none-any.whl', 'plain basename'),
    ('artifacts.wheel.filename', 'sub/daecore-9.9.9-py3-none-any.whl', 'plain basename'),
    ('artifacts.wheel.filename', 'daecore-9.9.9.zip', 'does not end in'),
    ('artifacts.sdist.filename', 'daecore-9.9.9-py3-none-any.whl', 'does not end in'),
    ('artifacts.wheel.size', '2102281', 'not a byte count'),
    ('artifacts.wheel.size', True, 'not a byte count'),
    ('artifacts.sdist.size', -1, 'not a byte count'),
    ('artifacts.wheel.sha256', 'deadbeef', 'not a SHA-256 digest'),
    ('artifacts.wheel.sha256', None, 'not a SHA-256 digest'),
    ('artifacts.sdist.members', [], 'inventory is empty'),
    ('artifacts.sdist.members', 'many', 'inventory is not a list'),
    ('runtime_payload.member_count', 0, 'positive count'),
    ('runtime_payload.member_count', '8', 'positive count'),
    ('runtime_payload.identity', 'nope', 'not a SHA-256 digest'),
]


@pytest.mark.parametrize(
    'field,value,expected',
    MANIFEST_DEFECTS,
    ids=[f'{field}={value!r}' for field, value, _ in MANIFEST_DEFECTS],
)
def test_manifest_validation_rejects_a_defective_contract(
    build_release, tmp_path: Path, field: str, value, expected: str,
) -> None:
    _, manifest = make_bundle(build_release, tmp_path)

    problems = build_release.validate_manifest(_set(manifest, field, value))

    assert any(expected in problem for problem in problems), problems


def test_manifest_validation_accepts_the_emitted_contract(build_release, tmp_path: Path) -> None:
    _, manifest = make_bundle(build_release, tmp_path)

    assert build_release.validate_manifest(manifest) == []


def test_manifest_validation_rejects_a_non_object(build_release) -> None:
    assert build_release.validate_manifest(['not', 'an', 'object']) == [
        'manifest is not a JSON object'
    ]


def test_rehearsal_manifest_must_not_carry_a_release_tag(build_release, tmp_path: Path) -> None:
    _, manifest = make_bundle(build_release, tmp_path)
    manifest['release'] = {
        'production_eligible': False,
        'release_tag': f'v{VERSION}',
        'ineligible_reason': 'rehearsal',
    }

    problems = build_release.validate_manifest(manifest)

    assert any('carries a release tag' in problem for problem in problems)


def test_rehearsal_manifest_must_state_a_reason(build_release, tmp_path: Path) -> None:
    _, manifest = make_bundle(build_release, tmp_path)
    manifest['release'] = {
        'production_eligible': False,
        'release_tag': None,
        'ineligible_reason': '   ',
    }

    problems = build_release.validate_manifest(manifest)

    assert any('no ineligible reason' in problem for problem in problems)


def test_manifest_member_inventory_rejects_duplicate_and_unsafe_entries(
    build_release, tmp_path: Path,
) -> None:
    _, manifest = make_bundle(build_release, tmp_path)
    members = manifest['artifacts']['wheel']['members']
    members.append(dict(members[0]))
    members.append({'path': '../escape.py', 'sha256': members[0]['sha256']})
    members.append({'path': 'daecore/late.py', 'sha256': 'short'})

    problems = build_release.validate_manifest(manifest)

    assert any('duplicate member path' in problem for problem in problems)
    assert any('is unsafe' in problem for problem in problems)
    assert any("'daecore/late.py' SHA-256" in problem for problem in problems)


def test_manifest_naming_one_file_as_both_artifacts_is_rejected(
    build_release, tmp_path: Path,
) -> None:
    _, manifest = make_bundle(build_release, tmp_path)
    manifest['artifacts']['sdist']['filename'] = manifest['artifacts']['wheel']['filename']

    problems = build_release.validate_manifest(manifest)

    assert any('same file as both' in problem for problem in problems)


def test_verification_validates_the_manifest_before_touching_paths(
    build_release, tmp_path: Path,
) -> None:
    """A non-string filename must never reach path construction."""
    packages, manifest = make_bundle(build_release, tmp_path)
    manifest['artifacts']['wheel']['filename'] = 12345

    problems = build_release.verify_bundle(manifest, packages)

    assert any('plain basename' in problem for problem in problems)
    assert not any('unexpected file' in problem for problem in problems)


# ---------------------------------------------------------------------------
# Verification reruns the custody checks, it does not trust the manifest
# ---------------------------------------------------------------------------

def test_verification_reruns_version_identity(build_release, tmp_path: Path) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    write_wheel(packages / f'daecore-{VERSION}-py3-none-any.whl', metadata_version='1.2.3')
    write_sdist(packages / f'daecore-{VERSION}.tar.gz')

    problems = build_release.verify_bundle(manifest_for(build_release, packages), packages)

    assert any('METADATA declares version' in problem for problem in problems)


def test_verification_checks_core_metadata_name(build_release, tmp_path: Path) -> None:
    packages = tmp_path / 'packages'
    packages.mkdir()
    write_wheel(packages / f'daecore-{VERSION}-py3-none-any.whl', metadata_name='daecore-fork')
    write_sdist(packages / f'daecore-{VERSION}.tar.gz')

    problems = build_release.verify_bundle(manifest_for(build_release, packages), packages)

    assert any('declares name' in problem for problem in problems)


@pytest.mark.parametrize('omitted', [
    'daecore/scripts/mcp_launcher.py',
    'daecore/relay_support/startup_files.py',
    'daecore/relay_support/spawn_process.py',
    'daecore/relay_support/spawn_records.py',
    'daecore/relay_support/spawn_tracking.py',
    'daecore/relay_support/spawn_broker.py',
])
def test_verification_reruns_the_required_payload_check(build_release, tmp_path: Path, omitted) -> None:
    payload = {k: v for k, v in RUNTIME_PAYLOAD.items() if k != omitted}
    packages = make_packages(tmp_path, payload=payload)

    problems = build_release.verify_bundle(manifest_for(build_release, packages), packages)

    assert any(omitted in problem for problem in problems)


def test_verification_reruns_the_residue_scan(build_release, tmp_path: Path) -> None:
    payload = {**RUNTIME_PAYLOAD, 'daecore/__pycache__/paths.cpython-312.pyc': b'\x00\x01'}
    packages = make_packages(tmp_path, payload=payload)

    problems = build_release.verify_bundle(manifest_for(build_release, packages), packages)

    assert any('__pycache__' in problem for problem in problems)


# ---------------------------------------------------------------------------
# A production tag must be bound to the candidate source
# ---------------------------------------------------------------------------

def test_missing_release_tag_fails_the_production_build(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, calls = _fake_run([subprocess.CompletedProcess([], 1, '', '')])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    with pytest.raises(build_release.ReleaseError, match='does not exist'):
        build_release.require_tag_matches_head(release_tag='v9.9.9', revision='a' * 40)

    assert calls[0][:3] == ['git', 'rev-parse', '--verify']
    assert 'refs/tags/v9.9.9^{commit}' in calls[0]


def test_release_tag_pointing_elsewhere_fails(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _ = _fake_run([subprocess.CompletedProcess([], 0, 'b' * 40 + '\n', '')])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    with pytest.raises(build_release.ReleaseError, match='resolves to'):
        build_release.require_tag_matches_head(release_tag='v9.9.9', revision='a' * 40)


def test_release_tag_matching_head_is_accepted(
    build_release, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, _ = _fake_run([subprocess.CompletedProcess([], 0, 'a' * 40 + '\n', '')])
    monkeypatch.setattr(build_release, 'subprocess', SimpleNamespace(run=runner))

    assert build_release.require_tag_matches_head(
        release_tag='v9.9.9', revision='a' * 40,
    ) is None


# ---------------------------------------------------------------------------
# Controlled failure at the release boundary
# ---------------------------------------------------------------------------

def test_corrupt_artifact_fails_without_a_traceback(
    build_release, tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    packages, manifest = make_bundle(build_release, tmp_path)
    (packages / manifest['artifacts']['wheel']['filename']).write_bytes(b'not a zip at all')
    manifest_path = tmp_path / build_release.MANIFEST_FILENAME
    manifest_path.write_text(build_release.serialize_manifest(manifest), encoding='utf-8')

    exit_code = build_release.main([
        '--verify-manifest', str(manifest_path), '--packages-dir', str(packages),
    ])

    assert exit_code == 1
    assert 'Traceback' not in capsys.readouterr().err


def test_malformed_manifest_json_fails_without_a_traceback(
    build_release, tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    manifest_path = tmp_path / build_release.MANIFEST_FILENAME
    manifest_path.write_text('["not", "an", "object"]', encoding='utf-8')

    exit_code = build_release.main([
        '--verify-manifest', str(manifest_path), '--packages-dir', str(tmp_path),
    ])

    assert exit_code == 1
    assert 'Traceback' not in capsys.readouterr().err


@pytest.mark.parametrize('surface', ['api', 'cli'])
def test_archive_size_refusal_is_reported_without_a_traceback(build_release, tmp_path, monkeypatch, capsys, surface):
    import archive_safety

    packages, manifest = make_bundle(build_release, tmp_path)
    for name in ('MAX_EXPANDED_BYTES', 'MAX_ARCHIVE_ENTRIES', 'MAX_METADATA_BYTES'):
        monkeypatch.setattr(archive_safety, name, 0)
    if surface == 'api':
        problems = build_release.verify_bundle(manifest, packages)
        assert any('byte budget' in problem for problem in problems)
    else:
        manifest_path = tmp_path / build_release.MANIFEST_FILENAME
        manifest_path.write_text(build_release.serialize_manifest(manifest), encoding='utf-8')
        assert build_release.main(['--verify-manifest', str(manifest_path), '--packages-dir', str(packages)]) == 1
        captured = capsys.readouterr()
        assert 'byte budget' in captured.out + captured.err
        assert 'Traceback' not in captured.err
