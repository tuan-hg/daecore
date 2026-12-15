"""One source input for all platform wheels, separate from the current publisher."""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import pytest
import relay_artifact
import relay_distribution
import relay_source

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def source(tmp_path_factory, build_release):
    folder = tmp_path_factory.mktemp('shared')
    inputs = relay_distribution.inputs(ROOT)
    relay_distribution.build(ROOT, folder, inputs)
    wheel, archive = build_release.select_artifacts(folder)
    version = build_release.package_version()
    original = build_release.read_wheel(wheel, version)
    shared = build_release.read_sdist(archive, version, relay_inputs=inputs)
    build_release.compare_runtime_payloads(original, shared)
    manifest = build_release.build_manifest(version=version, revision='a' * 40, dirty=False, release_tag=None,
                                            wheel=original, sdist=shared)
    return folder, archive, manifest


def test_shared_source_has_a_complete_locked_crate_and_never_builds_a_plain_wheel(source, tmp_path, build_release):
    folder, archive, manifest = source
    assert build_release.verify_bundle(manifest, folder, relay=True) == []
    assert build_release.verify_bundle(manifest, folder), 'a rehearsal archive cannot pass ordinary release checks'
    with tarfile.open(archive, 'r:gz') as stream:
        stream.extractall(tmp_path, filter='data')
    project, = tmp_path.iterdir()
    assert relay_artifact.crate_files(project / 'relay') == relay_source.source_files(ROOT)
    config = tomllib.loads((project / 'pyproject.toml').read_text(encoding='utf-8'))
    assert config['tool']['hatch']['build']['hooks']['custom']['platform-relay'] is True
    assert config['build-system']['build-backend'] == 'relay_build_hook'
    assert config['build-system']['backend-path'] == ['scripts']
    run = subprocess.run([sys.executable, '-I', '-m', 'hatchling', 'build', '-t', 'wheel'], cwd=project,
                         capture_output=True, timeout=90)
    assert run.returncode and b'requires the verified Relay' in run.stderr
    assert not list(project.rglob('*.whl'))


def test_checkout_and_release_export_the_same_native_project(source, tmp_path):
    import relay_build_hook

    from daecore import package_build

    assert package_build.native_relay_identity(ROOT)
    output = tmp_path / 'developer'
    output.mkdir()
    archive = output / relay_build_hook.build_sdist(str(output))
    assert archive.read_bytes() == source[1].read_bytes()
    with tarfile.open(archive, 'r:gz') as stream:
        stream.extractall(tmp_path / 'archive', filter='data')
    staged, = (tmp_path / 'archive').iterdir()
    assert package_build.native_relay_identity(staged)
    assert (staged / 'pyproject.toml').read_bytes() == (ROOT / 'pyproject.toml').read_bytes()
    assert relay_artifact.crate_files(staged / 'relay') == relay_source.source_files(ROOT)


def test_wrong_manifest_and_stale_build_inputs_are_rejected(source, build_release, tmp_path):
    folder, archive, manifest = source
    version = manifest['package']['version']
    inputs = relay_distribution.inputs(ROOT)
    name = 'relay/Cargo.lock'
    for invalid in ({**inputs, name: b'changed'}, {**inputs, 'relay/missing.rs': b''},
                    {key: value for key, value in inputs.items() if key != name}):
        with pytest.raises(build_release.ReleaseError, match='(source|input)'):
            build_release.read_sdist(archive, version, relay_inputs=invalid)
    path = tmp_path / 'manifest.json'
    path.write_text(build_release.serialize_manifest(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='digest'):
        relay_distribution.read_manifest(path, '0' * 64, 'a' * 40)


def test_shared_control_requires_the_exact_clean_commit_and_member_bytes(source, build_release, tmp_path):
    folder, archive, manifest = source
    packages = tmp_path / 'packages'
    shutil.copytree(folder, packages)
    path = tmp_path / build_release.MANIFEST_FILENAME

    def write(value):
        data = build_release.serialize_manifest(value).encode()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    revision = 'a' * 40
    digest = write(manifest)
    assert build_release.verified_relay_source(tmp_path, digest, revision) == manifest
    extracted = relay_distribution.extract(ROOT, packages, manifest, tmp_path / 'snapshot')
    assert relay_artifact.crate_files(extracted / 'relay') == relay_source.source_files(ROOT)
    with pytest.raises(ValueError, match='commit'):
        build_release.verified_relay_source(tmp_path, digest, 'b' * 40)
    dirty = write({**manifest, 'source': {'revision': revision, 'dirty': True}})
    with pytest.raises(ValueError, match='commit'):
        build_release.verified_relay_source(tmp_path, dirty, revision)
    write(manifest)
    (packages / archive.name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        relay_distribution.extract(ROOT, packages, manifest, tmp_path / 'changed')
    assert not (tmp_path / 'changed').exists()


def test_platform_build_cannot_mix_publication_and_shared_inputs(tmp_path, build_release):
    source = ['--relay-source', str(tmp_path)]
    handoff = ['--relay-from', str(tmp_path), '--relay-manifest-sha256', '1' * 64]
    unpack = ['--unpack-relay', str(tmp_path / 'out')]
    assert build_release.parse_args(source).relay_source == tmp_path
    assert build_release.parse_args(handoff + unpack).relay_from == tmp_path
    for args in (handoff, unpack, source + handoff + unpack, handoff[:2] + unpack,
                 source + ['--release-tag', 'v1.0.0'], handoff + unpack + ['--verify-manifest', 'm.json']):
        with pytest.raises(SystemExit):
            build_release.parse_args(args)
    assert not list(tmp_path.iterdir())
