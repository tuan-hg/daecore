"""Shared managed-artifact layer: identity, verification, staging, locking.

`hf_hub_download` is monkeypatched to write fixture bytes into the engine's
`local_dir` staging directory, so no real network or model load happens; the
fixtures' digests are computed at construction so the registered identities
match by construction (or deliberately do not, for the refusal tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from daecore.inference.model.assets import (
    BUNDLE_SENTINEL,
    ArtifactFile,
    ManagedBundle,
    ModelStageBusy,
    artifact_manifest_identity,
    bundle_ready,
    bundle_staging_dir,
    expected_download_bytes,
    expected_installed_bytes,
    managed_bundle_status,
    model_stage_lock,
    stage_managed_bundle,
    verify_artifacts,
)

_REV = 'a' * 40
_REV_B = 'b' * 40


def _artifact(
    source: str,
    content: bytes,
    *,
    local: str | None = None,
    installed: bytes | None = None,
) -> ArtifactFile:
    kwargs = {}
    if installed is not None:
        kwargs = {
            'installed_sha256': hashlib.sha256(installed).hexdigest(),
            'installed_bytes': len(installed),
        }
    return ArtifactFile(
        source_path=source,
        local_path=local or source,
        source_sha256=hashlib.sha256(content).hexdigest(),
        download_bytes=len(content),
        **kwargs,
    )


def _bundle(name: str, contents: dict[str, bytes], *, revision: str = _REV) -> ManagedBundle:
    return ManagedBundle(
        bundle=name,
        hf_repo='example/repo',
        revision=revision,
        artifacts=tuple(_artifact(source, data) for source, data in contents.items()),
    )


def _fake_download(contents: dict[str, bytes], *, calls: list[str] | None = None):
    def download(repo_id, filename, *, revision=None, local_dir=None, **_kw):
        if calls is not None:
            calls.append(filename)
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[filename])
        return str(target)

    return download


# --- ArtifactFile identity -------------------------------------------------

@pytest.mark.parametrize(
    ('source', 'local'),
    [
        ('../model.onnx', 'model.onnx'),
        ('model.onnx', '../model.onnx'),
        ('/model.onnx', 'model.onnx'),
        ('model.onnx', 'C:/model.onnx'),
        ('model\\evil.onnx', 'model.onnx'),
    ],
)
def test_artifact_file_rejects_paths_outside_the_bundle(source, local) -> None:
    with pytest.raises(ValueError, match='relative model artifact path'):
        ArtifactFile(
            source_path=source,
            local_path=local,
            source_sha256='a' * 64,
            download_bytes=1,
        )


def test_artifact_file_rejects_invalid_digest_or_size() -> None:
    with pytest.raises(ValueError, match='sha256'):
        ArtifactFile('model.onnx', 'model.onnx', 'not-a-digest', 1)
    with pytest.raises(ValueError, match='download_bytes'):
        ArtifactFile('model.onnx', 'model.onnx', 'a' * 64, 0)


def test_transformed_artifact_records_both_identities_together() -> None:
    with pytest.raises(ValueError, match='together'):
        ArtifactFile('a.json', 'a.json', 'a' * 64, 10, installed_bytes=5)
    item = ArtifactFile(
        'a.json', 'a.json', 'a' * 64, 10,
        installed_sha256='b' * 64, installed_bytes=5,
    )
    assert item.local_sha256 == 'b' * 64 and item.local_bytes == 5
    plain = ArtifactFile('b.json', 'b.json', 'c' * 64, 7)
    assert plain.installed_sha256 is None
    assert plain.local_sha256 == 'c' * 64 and plain.local_bytes == 7


def test_manifest_identity_is_order_independent_and_separates_byte_kinds() -> None:
    first = _artifact('a', b'aaaa' * 5)
    second = _artifact('remote/b', b'raw-remote-bytes', local='b', installed=b'short')
    assert artifact_manifest_identity((first, second)) == (
        artifact_manifest_identity((second, first))
    )
    assert expected_download_bytes((first, second)) == 20 + 16
    assert expected_installed_bytes((first, second)) == 20 + 5


# --- Verification ----------------------------------------------------------

def test_verify_rejects_same_sized_corruption(tmp_path) -> None:
    files = (_artifact('model.onnx', b'model'), _artifact('tok.json', b'tokenizer'))
    for item, content in zip(files, (b'model', b'tokenizer'), strict=True):
        (tmp_path / item.local_path).write_bytes(content)
    assert verify_artifacts(tmp_path, files)
    # Same byte count, different content: only the digest can catch this.
    (tmp_path / 'model.onnx').write_bytes(b'modeX')
    assert not verify_artifacts(tmp_path, files)


# --- Bundle addressing -----------------------------------------------------

def test_bundle_dir_carries_revision_and_manifest_identity(model_home) -> None:
    base = _bundle('demo', {'model.onnx': b'graph', 'tok.json': b'tok'})
    other_revision = _bundle(
        'demo', {'model.onnx': b'graph', 'tok.json': b'tok'}, revision=_REV_B,
    )
    other_manifest = _bundle('demo', {'model.onnx': b'other-graph', 'tok.json': b'tok'})
    dirs = {base.dir(), other_revision.dir(), other_manifest.dir()}
    assert len(dirs) == 3, 'revision and manifest changes must address new directories'
    assert all(d.parent == base.dir().parent for d in dirs)
    assert base.dir().name.startswith(_REV[:12] + '-')
    assert base.dir().name.endswith('-private')
    assert str(base.dir()).startswith(str(model_home / 'models' / 'managed'))


def test_bundle_dir_follows_the_models_home_override(model_home, monkeypatch, tmp_path) -> None:
    bundle = _bundle('demo', {'model.onnx': b'graph'})
    default_dir = bundle.dir()
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'elsewhere'))
    assert bundle.dir() != default_dir
    assert str(bundle.dir()).startswith(str((tmp_path / 'elsewhere').resolve()))


# --- Staging engine --------------------------------------------------------

def test_stage_verifies_publishes_and_cleans_staging(model_home, monkeypatch) -> None:
    contents = {'onnx/model.onnx': b'graph-bytes', 'tokenizer.json': b'tok-bytes'}
    bundle = ManagedBundle(
        bundle='demo', hf_repo='example/repo', revision=_REV,
        artifacts=(
            _artifact('onnx/model.onnx', b'graph-bytes', local='model.onnx'),
            _artifact('tokenizer.json', b'tok-bytes'),
        ),
    )
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    dest = stage_managed_bundle(bundle, quiet=True)
    assert dest == bundle.dir()
    assert (dest / 'model.onnx').read_bytes() == b'graph-bytes'
    assert (dest / 'tokenizer.json').read_bytes() == b'tok-bytes'
    sentinel = json.loads((dest / BUNDLE_SENTINEL).read_text(encoding='utf-8'))
    assert sentinel['revision'] == _REV
    assert sentinel['manifest_sha256'] == bundle.manifest_sha256
    assert not bundle_staging_dir(dest).exists()
    assert bundle_ready(bundle)


def test_stage_is_idempotent_and_never_refetches_verified_artifacts(
    model_home, monkeypatch,
) -> None:
    contents = {'model.onnx': b'graph', 'tok.json': b'tok'}
    bundle = _bundle('demo', contents)
    calls: list[str] = []
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download', _fake_download(contents, calls=calls),
    )
    stage_managed_bundle(bundle, quiet=True)
    assert sorted(calls) == ['model.onnx', 'tok.json']
    stage_managed_bundle(bundle, quiet=True)
    assert len(calls) == 2, 'a verified bundle must not re-download anything'


@pytest.mark.skipif(os.name != 'nt', reason='Windows download path boundary')
def test_stage_accepts_long_hub_temporary_filenames(model_home, monkeypatch) -> None:
    body = b'graph-bytes'
    bundle = _bundle('demo', {'model.onnx': body})

    def download(_repo, filename, *, local_dir, **_kw):
        staging = Path(local_dir)
        temporary = staging / ('x' * 180 + '.incomplete')
        assert len(str(temporary)) > 260
        temporary.write_bytes(body)
        fetched = staging / filename
        temporary.replace(fetched)
        return str(fetched)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)

    dest = stage_managed_bundle(bundle, quiet=True)

    assert (dest / 'model.onnx').read_bytes() == body
    assert bundle_ready(bundle)
    assert not bundle_staging_dir(dest).exists()


@pytest.mark.skipif(os.name != 'nt', reason='Windows staging scratch path boundary')
def test_stage_counts_and_cleans_long_temporary_files(model_home) -> None:
    from daecore.filesystem_walk import physical_path
    from daecore.inference.model.assets import bundle_staging_bytes, cleanup_bundle_staging

    dest = _bundle('demo', {'model.onnx': b'graph'}).dir()
    staging = physical_path(bundle_staging_dir(dest))
    staging.mkdir(parents=True)
    temporary = staging / ('x' * 180 + '.incomplete')
    temporary.write_bytes(b'partial-download')

    assert bundle_staging_bytes(dest) == len(b'partial-download')
    cleanup_bundle_staging(dest)
    assert not staging.exists()


def test_interrupted_stage_resumes_without_refetching_finished_artifacts(
    model_home, monkeypatch,
) -> None:
    contents = {'model.onnx': b'graph', 'tok.json': b'tok'}
    bundle = _bundle('demo', contents)
    calls: list[str] = []
    inner = _fake_download(contents, calls=calls)

    def interrupted(repo_id, filename, **kw):
        path = inner(repo_id, filename, **kw)
        if filename == 'tok.json':
            raise ConnectionError('transfer interrupted')
        return path

    monkeypatch.setattr('huggingface_hub.hf_hub_download', interrupted)
    with pytest.raises(ConnectionError):
        stage_managed_bundle(bundle, quiet=True)
    # No sentinel, not ready, but the first artifact and the staging dir
    # survive for the retry — from ANY process, the directory name is stable.
    assert not bundle_ready(bundle)
    assert (bundle.dir() / 'model.onnx').is_file()
    assert bundle_staging_dir(bundle.dir()).exists()
    calls.clear()
    monkeypatch.setattr('huggingface_hub.hf_hub_download', inner)
    stage_managed_bundle(bundle, quiet=True)
    assert calls == ['tok.json'], 'the retry must fetch only the missing artifact'
    assert bundle_ready(bundle)


def test_stage_refuses_wrong_source_bytes_and_stays_retryable(
    model_home, monkeypatch,
) -> None:
    bundle = _bundle('demo', {'model.onnx': b'expected-bytes'})
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        _fake_download({'model.onnx': b'tampered-bytes'}),
    )
    with pytest.raises(RuntimeError, match='registered installed identity'):
        stage_managed_bundle(bundle, quiet=True)
    assert not bundle_ready(bundle)
    assert not (bundle.dir() / BUNDLE_SENTINEL).exists()
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        _fake_download({'model.onnx': b'expected-bytes'}),
    )
    stage_managed_bundle(bundle, quiet=True)
    assert bundle_ready(bundle)


def test_stage_transform_produces_the_registered_installed_identity(
    model_home, monkeypatch,
) -> None:
    raw = b'{"model_max_length": 100000000}'
    clamped = b'{"model_max_length": 512}'
    bundle = ManagedBundle(
        bundle='demo', hf_repo='example/repo', revision=_REV,
        artifacts=(_artifact('tc.json', raw, installed=clamped),),
    )
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download({'tc.json': raw}))

    def clamp(item, path):
        path.write_bytes(clamped)

    dest = stage_managed_bundle(bundle, transform=clamp, quiet=True)
    assert (dest / 'tc.json').read_bytes() == clamped
    assert bundle_ready(bundle)

    # A transform whose output does not match the registered installed
    # identity must refuse before publication.
    other_expected = b'{"model_max_length": 256}'
    wrong = ManagedBundle(
        bundle='demo2', hf_repo='example/repo', revision=_REV,
        artifacts=(_artifact('tc.json', raw, installed=other_expected),),
    )
    with pytest.raises(RuntimeError, match='registered installed identity'):
        stage_managed_bundle(
            wrong,
            transform=lambda item, path: path.write_bytes(b'{"other": 1}'),
            quiet=True,
        )


def test_verify_extra_failure_blocks_the_sentinel(model_home, monkeypatch) -> None:
    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    downloads: list[str] = []

    def counting(repo, filename, *, local_dir=None, **kw):
        downloads.append(filename)
        return _fake_download(contents)(repo, filename, local_dir=local_dir, **kw)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', counting)

    def refuse(dest):
        raise RuntimeError('extra identity mismatch')

    with pytest.raises(RuntimeError, match='registration inconsistency'):
        stage_managed_bundle(bundle, verify_extra=refuse, quiet=True)
    assert not (bundle.dir() / BUNDLE_SENTINEL).exists()
    assert not bundle_ready(bundle)
    # Every registered byte verified — what failed is the SPEC's own
    # consistency, which re-downloading identical bytes can never fix. The
    # published files stay for diagnosis; the retry fails fast on the same
    # honest message without wasting a transfer, and readiness stays False
    # because the sentinel was never written.
    assert (bundle.dir() / 'model.onnx').exists()
    first = len(downloads)
    with pytest.raises(RuntimeError, match='registration inconsistency'):
        stage_managed_bundle(bundle, verify_extra=refuse, quiet=True)
    assert len(downloads) == first, 'verified bytes must not be re-fetched'


def test_interrupted_transform_never_corrupts_the_resume_source(
    model_home, monkeypatch,
) -> None:
    # The hub's local-dir metadata hands an already-downloaded file back
    # without re-hashing it, so the transform must never mutate that file in
    # place: a run killed between the transform and publication would
    # otherwise resurface the mutated copy as a false integrity failure.
    import daecore.inference.model.assets as ma

    raw = b'{"model_max_length": 100000000}'
    clamped = b'{"model_max_length": 512}'
    bundle = ManagedBundle(
        bundle='demo', hf_repo='example/repo', revision=_REV,
        artifacts=(_artifact('tc.json', raw, installed=clamped),),
    )

    def resume_download(repo, filename, *, local_dir=None, **_kw):
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(raw)
        return str(target)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', resume_download)

    def clamp(item, path):
        path.write_bytes(clamped)

    real_replace = ma.replace_file
    monkeypatch.setattr(
        ma, 'replace_file',
        lambda src, dst: (_ for _ in ()).throw(
            ConnectionError('killed between transform and publication')
        ),
    )
    with pytest.raises(ConnectionError):
        stage_managed_bundle(bundle, transform=clamp, quiet=True)
    monkeypatch.setattr(ma, 'replace_file', real_replace)
    dest = stage_managed_bundle(bundle, transform=clamp, quiet=True)
    assert (dest / 'tc.json').read_bytes() == clamped
    assert bundle_ready(bundle)


def test_stage_hashes_each_artifact_only_as_the_evidence_requires(
    model_home, monkeypatch,
) -> None:
    # A fresh untransformed artifact is streamed once for source identity;
    # atomic publication carries that proof through a stat recheck instead of
    # hashing the same 600 MB graph again. A transformed artifact pays one
    # additional stream for its installed identity. The
    # transform runs ONLY for artifacts registering an installed identity:
    # were it invoked on model.onnx too, the clamp below would corrupt it
    # and the manifest gate would refuse the stage.
    import daecore.inference.model.assets as ma

    raw = b'{"model_max_length": 100000000}'
    clamped = b'{"model_max_length": 512}'
    bundle = ManagedBundle(
        bundle='demo', hf_repo='example/repo', revision=_REV,
        artifacts=(
            _artifact('model.onnx', b'graph-bytes'),
            _artifact('tc.json', raw, installed=clamped),
        ),
    )
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        _fake_download({'model.onnx': b'graph-bytes', 'tc.json': raw}),
    )
    real = ma.sha256_file
    counted: list[Path] = []
    monkeypatch.setattr(
        ma, 'sha256_file', lambda p: counted.append(Path(p)) or real(p),
    )

    dest = stage_managed_bundle(
        bundle,
        transform=lambda item, path: path.write_bytes(clamped),
        quiet=True,
    )
    assert (dest / 'model.onnx').read_bytes() == b'graph-bytes'
    assert (dest / 'tc.json').read_bytes() == clamped
    assert len(counted) == 3, 'one source hash per artifact plus one transform hash'


def test_status_memoizes_hashing_behind_the_file_identity_stamp(
    model_home, monkeypatch,
) -> None:
    import daecore.inference.model.assets as ma

    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(bundle, quiet=True)
    # Publication carries its exact byte proofs through the sentinel write and
    # records the coherent final stamp, so the first status probe is already
    # free of payload I/O.
    assert managed_bundle_status(bundle).state == 'verified'
    hashed: list[Path] = []
    real = ma.sha256_file
    monkeypatch.setattr(ma, 'sha256_file', lambda p: hashed.append(p) or real(p))
    assert managed_bundle_status(bundle).state == 'verified'
    assert hashed == [], 'a bundle verified this process must not re-stream digests'
    # Any file change invalidates the identity stamp and forces the digest.
    (bundle.dir() / 'model.onnx').write_bytes(b'grapX')
    assert managed_bundle_status(bundle).state == 'corrupt'
    assert hashed, 'a changed stamp must force a full re-hash'


def test_a_fresh_process_reuses_the_persisted_stamp_without_rehashing(
    model_home, monkeypatch,
) -> None:
    # Short-lived CLI processes resolve models on every invocation; without
    # the persisted stamp each one would re-stream the full bundle digest
    # before doing any work.
    import daecore.inference.model.assets as ma

    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(bundle, quiet=True)
    assert bundle_ready(bundle)  # publication already persisted the stamp
    assert (bundle.dir() / ma._VERIFIED_STAMP).is_file()
    ma._VERIFIED_MEMO.clear()  # simulate a fresh process
    hashed: list[Path] = []
    real = ma.sha256_file
    monkeypatch.setattr(ma, 'sha256_file', lambda p: hashed.append(p) or real(p))
    assert bundle_ready(bundle)
    assert hashed == [], 'an unchanged bundle must answer from the stamp'
    # Any metadata drift — here a same-sized rewrite bumping mtime — forces
    # the full re-hash, which catches the corruption.
    (bundle.dir() / 'model.onnx').write_bytes(b'grapX')
    ma._VERIFIED_MEMO.clear()
    assert not bundle_ready(bundle)
    assert hashed, 'a drifted stamp must force the digest'


def test_the_engine_serves_from_the_stamp_but_repairs_on_drift(
    model_home, monkeypatch,
) -> None:
    # Model construction runs through the engine on every process (there is
    # no separate serving path), so a valid stamp must spare the per-process
    # re-hash; any drift falls into the locked path, whose double-check
    # re-proves the bytes and repairs.
    import daecore.inference.model.assets as ma

    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    calls: list[str] = []
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download', _fake_download(contents, calls=calls),
    )
    stage_managed_bundle(bundle, quiet=True)
    assert bundle_ready(bundle)  # hashes once, persists the stamp
    ma._VERIFIED_MEMO.clear()  # simulate a fresh process
    hashed: list[Path] = []
    real = ma.sha256_file
    monkeypatch.setattr(ma, 'sha256_file', lambda p: hashed.append(p) or real(p))
    assert stage_managed_bundle(bundle, quiet=True) == bundle.dir()
    assert hashed == [], 'a stamped unchanged bundle must not re-hash'
    monkeypatch.setattr(ma, 'sha256_file', real)
    # Same-size corruption bumps the stamp: the engine re-hashes and repairs.
    (bundle.dir() / 'model.onnx').write_bytes(b'grapX')
    ma._VERIFIED_MEMO.clear()
    calls.clear()
    stage_managed_bundle(bundle, quiet=True)
    assert calls == [], 'the independently verified pool copy repairs serving-file drift without network'
    assert (bundle.dir() / 'model.onnx').read_bytes() == b'graph'


@pytest.mark.parametrize('policy', ['home', 'serving'])
def test_read_only_model_opens_never_write_the_stamp(model_home, monkeypatch, policy) -> None:
    import daecore.inference.model.assets as ma

    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(bundle, quiet=True)
    (bundle.dir() / ma._VERIFIED_STAMP).unlink()
    ma._VERIFIED_MEMO.clear()
    if policy == 'home':
        monkeypatch.setenv('DAECORE_MODELS_READ_ONLY', '1')
    else:
        ma.enforce_read_only_model_opens()
    assert bundle_ready(bundle), 'verification itself must still pass'
    assert not (bundle.dir() / ma._VERIFIED_STAMP).exists()


def test_corruption_after_readiness_is_detected_exactly(model_home, monkeypatch) -> None:
    contents = {'model.onnx': b'graph', 'tok.json': b'tok'}
    bundle = _bundle('demo', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(bundle, quiet=True)
    assert managed_bundle_status(bundle).state == 'verified'
    # Same-sized rewrite after readiness: status hashes, so it cannot pass.
    (bundle.dir() / 'model.onnx').write_bytes(b'grapX')
    status = managed_bundle_status(bundle)
    assert status.state == 'corrupt'
    assert status.corrupt == ('model.onnx',)
    (bundle.dir() / 'tok.json').unlink()
    status = managed_bundle_status(bundle)
    assert status.missing == ('tok.json',)


def test_status_reports_missing_incomplete_and_staging(model_home) -> None:
    bundle = _bundle('demo', {'model.onnx': b'graph', 'tok.json': b'tok'})
    assert managed_bundle_status(bundle).state == 'missing'
    bundle.dir().mkdir(parents=True)
    (bundle.dir() / 'model.onnx').write_bytes(b'graph')
    assert managed_bundle_status(bundle).state == 'incomplete'
    holder = threading.Event()
    release = threading.Event()

    def hold():
        # A real stager creates the staging sibling right after taking the
        # lock; the probe answers "not staging" without it (see the probe's
        # steady-state short-circuit).
        with model_stage_lock(bundle.dir()):
            bundle_staging_dir(bundle.dir()).mkdir(parents=True, exist_ok=True)
            holder.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(10)
    try:
        assert managed_bundle_status(bundle).state == 'staging'
    finally:
        release.set()
        thread.join(timeout=10)


def test_files_without_a_sentinel_are_never_ready(model_home) -> None:
    bundle = _bundle('demo', {'model.onnx': b'graph'})
    bundle.dir().mkdir(parents=True)
    (bundle.dir() / 'model.onnx').write_bytes(b'graph')
    assert not bundle_ready(bundle)
    assert managed_bundle_status(bundle).state == 'incomplete'


# --- Read-only model home --------------------------------------------------

def test_read_only_home_serves_verified_bundles_and_refuses_staging(
    model_home, monkeypatch,
) -> None:
    contents = {'model.onnx': b'graph'}
    ready = _bundle('ready', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(ready, quiet=True)
    monkeypatch.setenv('DAECORE_MODELS_READ_ONLY', '1')
    assert stage_managed_bundle(ready, quiet=True) == ready.dir()
    missing = _bundle('missing', {'model.onnx': b'graph'})
    with pytest.raises(RuntimeError, match='read-only model home'):
        stage_managed_bundle(missing, quiet=True)
    assert not missing.dir().exists()
    assert not bundle_staging_dir(missing.dir()).exists()


def test_verified_fast_path_never_deletes_the_shared_staging_sibling(
    model_home, monkeypatch,
) -> None:
    # A verified stamp can coexist briefly with a repair stage or a complete
    # graph downloaded just before a crash. Serving has no ownership proof
    # for the shared sibling, so cleanup belongs only to a successful stage.
    contents = {'model.onnx': b'graph'}
    bundle = _bundle('demo', contents)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(contents))
    stage_managed_bundle(bundle, quiet=True)
    staging = bundle_staging_dir(bundle.dir())
    staging.mkdir()
    (staging / 'partial').write_bytes(b'resumable')
    assert stage_managed_bundle(bundle, quiet=True) == bundle.dir()
    assert staging.exists(), 'serving must not discard another stage\'s resume state'


# --- Coexistence -----------------------------------------------------------

def test_revision_replacement_stages_beside_the_previous_bundle(
    model_home, monkeypatch,
) -> None:
    old_contents = {'model.onnx': b'old-graph'}
    new_contents = {'model.onnx': b'new-graph'}
    old = _bundle('demo', old_contents, revision=_REV)
    new = _bundle('demo', new_contents, revision=_REV_B)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(old_contents))
    stage_managed_bundle(old, quiet=True)
    monkeypatch.setattr('huggingface_hub.hf_hub_download', _fake_download(new_contents))
    stage_managed_bundle(new, quiet=True)
    # Rollback availability: the older pinned bundle still verifies offline.
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('offline')),
    )
    assert bundle_ready(old)
    assert bundle_ready(new)
    assert old.dir() != new.dir()


def test_different_graph_manifests_never_share_a_directory(
    model_home, monkeypatch,
) -> None:
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    primary = RERANK_BUNDLE_SPECS['daecore/ettin-150m-memory-reranker-ft-v1']
    # Staging one realization leaves the other's verified bundle untouched.
    cuda = ManagedBundle(
        bundle='test-reranker', hf_repo=primary.hf_repo,
        revision=primary.revision,
        artifacts=tuple(
            _artifact(item.source_path, b'x' * 8, local=item.local_path)
            for item in primary.artifacts
        ),
    )
    vulkan = ManagedBundle(
        bundle='test-reranker', hf_repo=primary.hf_repo,
        revision=primary.revision,
        artifacts=tuple(
            _artifact(item.source_path, b'y' * 8, local=item.local_path)
            for item in primary.artifacts
        ),
    )
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        _fake_download({item.source_path: b'x' * 8 for item in cuda.artifacts}),
    )
    stage_managed_bundle(cuda, quiet=True)
    monkeypatch.setattr(
        'huggingface_hub.hf_hub_download',
        _fake_download({item.source_path: b'y' * 8 for item in vulkan.artifacts}),
    )
    stage_managed_bundle(vulkan, quiet=True)
    assert bundle_ready(cuda) and bundle_ready(vulkan)


# --- Locking ---------------------------------------------------------------

def test_model_stage_lock_refuses_a_second_process_without_waiting(
    model_home, tmp_path,
) -> None:
    dest = tmp_path / 'bundle'
    source_root = Path(__file__).resolve().parents[2] / 'src'
    child = (
        'from pathlib import Path\n'
        'from daecore.inference.model.assets import model_stage_lock, ModelStageBusy\n'
        f'dest = Path({str(dest)!r})\n'
        'try:\n'
        '    with model_stage_lock(dest, wait=False):\n'
        '        raise SystemExit(7)\n'
        'except ModelStageBusy:\n'
        "    print('BUSY')\n"
    )
    env = os.environ.copy()
    env['PYTHONPATH'] = str(source_root)
    with model_stage_lock(dest, wait=False):
        result = subprocess.run(
            [sys.executable, '-c', child],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'BUSY'


def test_model_stage_lock_releases_after_failure(tmp_path) -> None:
    dest = tmp_path / 'bundle'
    with pytest.raises(RuntimeError, match='stage failed'):
        with model_stage_lock(dest):
            raise RuntimeError('stage failed')
    with model_stage_lock(dest, wait=False):
        pass


def test_waiting_for_a_stuck_lock_diagnoses_instead_of_hanging(
    tmp_path, monkeypatch,
) -> None:
    # A holder that never releases (a stalled stager, or a filesystem that
    # refuses byte-range locks) must surface as a diagnostic, not an
    # unbounded silent 10 Hz spin.
    import daecore.inference.model.assets as ma

    monkeypatch.setattr(ma, '_STAGE_WAIT_TIMEOUT', 0.3)
    dest = tmp_path / 'bundle'
    holder = threading.Event()
    release = threading.Event()

    def hold():
        with model_stage_lock(dest):
            holder.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(10)
    try:
        with pytest.raises(ModelStageBusy, match='not released within'):
            with model_stage_lock(dest, wait=True):
                pass
    finally:
        release.set()
        thread.join(timeout=10)


def test_status_probe_leaves_the_lock_acquirable(tmp_path) -> None:
    from daecore.inference.model.assets import model_stage_in_progress

    dest = tmp_path / 'bundle'
    with model_stage_lock(dest, wait=False):
        pass
    assert model_stage_in_progress(dest) is False
    with model_stage_lock(dest, wait=False):
        pass


def test_stage_probe_skips_the_os_lock_without_staging_residue(tmp_path, monkeypatch) -> None:
    # The probe momentarily HOLDS the real lock, and polled surfaces (the MCP
    # staging report) call it repeatedly — each hold is a blip a non-waiting
    # stager must retry past. With no staging sibling on disk nothing can be
    # mid-stage, so the probe must answer without touching the lock at all.
    import daecore.inference.model.assets as ma
    from daecore.inference.model.assets import model_stage_in_progress

    dest = tmp_path / 'bundle'
    with model_stage_lock(dest, wait=False):
        pass  # the lock file now exists
    monkeypatch.setattr(
        ma, 'exclusive_lock_held',
        lambda _path: (_ for _ in ()).throw(AssertionError('lock touched')),
    )
    assert model_stage_in_progress(dest) is False
    monkeypatch.undo()
    bundle_staging_dir(dest).mkdir(parents=True)
    holder = threading.Event()
    release = threading.Event()

    def hold():
        with model_stage_lock(dest):
            holder.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(10)
    try:
        assert model_stage_in_progress(dest) is True
    finally:
        release.set()
        thread.join(timeout=10)


def test_lock_probe_fails_closed_on_non_contention_syscall_failures(
    tmp_path, monkeypatch,
) -> None:
    # A filesystem without byte-range locks cannot prove a stage is idle.
    # Status must not raise, but cleanup decisions must receive "held".
    import errno

    from daecore._exclusive_lock import exclusive_lock_held

    lock_path = tmp_path / 'probe.lock'
    lock_path.write_bytes(b'')
    target = 'msvcrt.locking' if sys.platform == 'win32' else 'fcntl.flock'

    def refuse(*_a, **_k):
        raise OSError(errno.ENOLCK, 'no locks available')

    def contended(*_a, **_k):
        raise PermissionError(errno.EACCES, 'locked by another process')

    monkeypatch.setattr(target, refuse)
    assert exclusive_lock_held(lock_path) is True
    # Contention reported as EACCES (PermissionError, not BlockingIOError)
    # still reads as held.
    monkeypatch.setattr(target, contended)
    assert exclusive_lock_held(lock_path) is True


def test_stage_refuses_to_queue_behind_a_running_stage(model_home) -> None:
    bundle = _bundle('demo', {'model.onnx': b'graph'})
    holder = threading.Event()
    release = threading.Event()

    def hold():
        with model_stage_lock(bundle.dir()):
            holder.set()
            release.wait(10)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert holder.wait(10)
    try:
        with pytest.raises(ModelStageBusy):
            stage_managed_bundle(bundle, wait=False, quiet=True)
    finally:
        release.set()
        thread.join(timeout=10)


# --- Production registrations ----------------------------------------------

def test_production_specs_carry_complete_public_artifact_manifests() -> None:
    from daecore.config import (
        DEFAULT_EMBED_MODEL,
        DEFAULT_RERANKER_MODEL,
    )
    from daecore.inference.model.registry import EMBED_MODEL_SPECS
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS

    reranker = RERANK_BUNDLE_SPECS[DEFAULT_RERANKER_MODEL]
    specs = (
        EMBED_MODEL_SPECS[DEFAULT_EMBED_MODEL],
        reranker,
    )
    for spec in specs:
        assert len(spec.revision) == 40
        assert spec.hf_repo
        assert spec.artifacts
        assert expected_download_bytes(spec.artifacts) > 0
        assert any(item.local_path.endswith('.onnx') for item in spec.artifacts)
    # The graph each spec names via its onnx-file field must be a registered
    # artifact — identity reporting and staging both key on that exact name.
    embed = EMBED_MODEL_SPECS[DEFAULT_EMBED_MODEL]
    assert any(i.local_path == embed.onnx_file for i in embed.artifacts)
    assert all(
        any(i.local_path == realization.local_onnx_file for i in reranker.artifacts)
        for realization in reranker.realizations
    )


def test_production_embedder_stages_the_published_bytes_unchanged() -> None:
    from daecore.config import DEFAULT_EMBED_MODEL
    from daecore.inference.model.registry import EMBED_MODEL_SPECS

    for item in EMBED_MODEL_SPECS[DEFAULT_EMBED_MODEL].artifacts:
        assert item.installed_sha256 is None and item.installed_bytes is None
        assert item.source_path == item.local_path


# --- Network faults ----------------------------------------------------------

def test_a_connection_that_drops_for_a_moment_is_tried_again(model_home, monkeypatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    from daecore.inference.model import assets

    monkeypatch.setattr(assets, '_FETCH_RETRY_SECONDS', 0.0)
    contents = {'model.onnx': b'graph-bytes'}
    bundle = _bundle('dropped', contents)
    faults = iter([LocalEntryNotFoundError('no connection')])
    deliver = _fake_download(contents)

    def drops_once(*args, **kwargs):
        fault = next(faults, None)
        if fault is not None:
            raise fault
        return deliver(*args, **kwargs)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', drops_once)
    stage_managed_bundle(bundle, quiet=True)
    assert bundle_ready(bundle)


def test_a_network_that_stays_down_fails_after_three_tries(model_home, monkeypatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    from daecore.inference.model import assets

    monkeypatch.setattr(assets, '_FETCH_RETRY_SECONDS', 0.0)
    bundle = _bundle('offline', {'model.onnx': b'graph-bytes'})
    tries = []

    def down(_repo, filename, **_kwargs):
        tries.append(filename)
        raise LocalEntryNotFoundError('no connection')

    monkeypatch.setattr('huggingface_hub.hf_hub_download', down)
    with pytest.raises(LocalEntryNotFoundError):
        stage_managed_bundle(bundle, quiet=True)
    assert len(tries) == 3
    assert not bundle_ready(bundle)


def test_a_bundle_needs_a_fixed_revision_and_registered_files() -> None:
    with pytest.raises(ValueError):
        _bundle('moving', {'model.onnx': b'graph-bytes'}, revision='main')
    with pytest.raises(ValueError):
        _bundle('empty', {})
