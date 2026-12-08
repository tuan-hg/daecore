"""Classifier bundle delivery through the shared managed-artifact layer.

``hf_hub_download`` is MONKEYPATCHED to drop fixture files with known sha256
into the engine's staging directory, so no real network or model load
happens. Engine-generic behaviors (resume, locking, scratch hygiene,
progress scope) are pinned once in ``test_model_assets.py`` /
``test_rerank_staging.py``; this file pins the classifier-specific wiring.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest import mock

import pytest

from daecore.inference.model import assets as ma
from daecore.inference.roles import classifier_artifacts

_REV = "d" * 40


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_CONTENTS = {
    'model.onnx': b'onnx-engine-bytes',
    'tokenizer.json': b'{"tokenizer": true}',
    'config.json': b'{"config": true}',
    'tokenizer_config.json': b'{"tok_config": true}',
}


def _fixture_spec() -> classifier_artifacts.ClassifierBundleSpec:
    return classifier_artifacts.ClassifierBundleSpec(
        bundle_id='daecore/test-clf',
        hf_repo='org/test-clf',
        revision=_REV,
        onnx_file='model.onnx',
        realizations=(classifier_artifacts.ClassifierRealization('CPUExecutionProvider', 'test-cpu'),),
        artifacts=tuple(
            ma.ArtifactFile(name, name, _sha256_bytes(data), len(data))
            for name, data in _CONTENTS.items()
        ),
        classifier_version='test_v1',
    )


class ClassifierStagingTests:
    @pytest.fixture(autouse=True)
    def _staging_home(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        for name in ('DAECORE_MODELS_HOME', 'DAECORE_MODELS_READ_ONLY', 'DAECORE_CLASSIFIER_DIR'):
            monkeypatch.delenv(name, raising=False)
        self.spec = _fixture_spec()
        monkeypatch.setattr(classifier_artifacts, 'CLASSIFIER_BUNDLE', self.spec)
        self.dest = self.spec.managed_bundle().dir()
        self.calls: list[str] = []

    def _ok_dl(self, repo, filename, *, local_dir=None, **kw):
        self.calls.append(filename)
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_CONTENTS[Path(filename).name])
        return str(target)

    # --- readiness -------------------------------------------------------

    def test_ready_requires_sentinel_and_exact_bytes(self):
        # Lay down all files but NO sentinel -> not staged.
        self.dest.mkdir(parents=True)
        for name, data in _CONTENTS.items():
            (self.dest / name).write_bytes(data)
        assert classifier_artifacts.resolve_model_dir() is None
        # Stage properly -> ready.
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            classifier_artifacts.stage_classifier_bundle()
        assert classifier_artifacts.resolve_model_dir() == self.dest
        # A same-length rewrite is caught by exact verification.
        (self.dest / 'config.json').write_bytes(b'{"config": trie}')
        ma._VERIFIED_MEMO.clear()
        assert not classifier_artifacts.classifier_bundle_ready()

    def test_a_different_registered_revision_is_a_different_bundle(self):
        # The retired flat layout re-used one directory across revisions and
        # trusted a bare revision-string sentinel. Revision-addressed bundles
        # make a spec change target a NEW directory, retaining the old one.
        import dataclasses

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            classifier_artifacts.stage_classifier_bundle()
        assert classifier_artifacts.classifier_bundle_ready()
        successor = dataclasses.replace(self.spec, revision='e' * 40)
        assert successor.managed_bundle().dir() != self.spec.managed_bundle().dir()
        with mock.patch.object(classifier_artifacts, 'CLASSIFIER_BUNDLE', successor):
            assert not classifier_artifacts.classifier_bundle_ready()
        assert classifier_artifacts.classifier_bundle_ready()

    # --- staging ---------------------------------------------------------

    def test_stages_flat_layout_with_sentinel_last(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            resolved = classifier_artifacts.stage_classifier_bundle()
        assert resolved == self.dest
        for name in _CONTENTS:
            assert (self.dest / name).is_file(), name
        assert (self.dest / ma.BUNDLE_SENTINEL).is_file()
        assert classifier_artifacts.classifier_bundle_ready()

    def test_idempotent_no_redownload(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            classifier_artifacts.stage_classifier_bundle()
            first = len(self.calls)
            classifier_artifacts.stage_classifier_bundle()  # already staged
        assert len(self.calls) == first  # no new downloads

    def test_checksum_mismatch_leaves_no_sentinel_and_raises(self):
        def corrupt_config(repo, filename, *, local_dir=None, **kw):
            target = Path(local_dir) / Path(filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            name = Path(filename).name
            target.write_bytes(
                b'tampered-does-not-match-sha' if name == 'config.json'
                else _CONTENTS[name]
            )
            return str(target)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=corrupt_config):
            with pytest.raises(RuntimeError, match='registered installed identity'):
                classifier_artifacts.stage_classifier_bundle()
        # A mismatched file must not cache: no sentinel, not staged, and the
        # corrupt copy is dropped so a retry re-downloads cleanly.
        assert not (self.dest / ma.BUNDLE_SENTINEL).is_file()
        assert not classifier_artifacts.classifier_bundle_ready()
        assert not (self.dest / 'config.json').is_file()

    def test_download_failure_leaves_no_sentinel(self):
        def partial(repo, filename, **kw):
            if Path(filename).name == 'config.json':
                raise RuntimeError('simulated mid-download failure')
            return self._ok_dl(repo, filename, **kw)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=partial):
            with pytest.raises(RuntimeError):
                classifier_artifacts.stage_classifier_bundle()
        assert not (self.dest / ma.BUNDLE_SENTINEL).is_file()
        assert not classifier_artifacts.classifier_bundle_ready()

    def test_a_connection_that_drops_for_a_moment_is_tried_again(self, monkeypatch):
        from huggingface_hub.errors import LocalEntryNotFoundError

        monkeypatch.setattr(ma, '_FETCH_RETRY_SECONDS', 0.0)
        faults = iter([LocalEntryNotFoundError('no connection'), None])

        def drops_once(repo, filename, **kw):
            fault = next(faults, None)
            if fault is not None:
                raise fault
            return self._ok_dl(repo, filename, **kw)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=drops_once):
            classifier_artifacts.stage_classifier_bundle()
        assert classifier_artifacts.classifier_bundle_ready()

    def test_a_network_that_stays_down_fails_after_three_tries(self, monkeypatch):
        from huggingface_hub.errors import LocalEntryNotFoundError

        monkeypatch.setattr(ma, '_FETCH_RETRY_SECONDS', 0.0)
        tries = []

        def down(repo, filename, **kw):
            tries.append(filename)
            raise LocalEntryNotFoundError('no connection')

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=down):
            with pytest.raises(LocalEntryNotFoundError):
                classifier_artifacts.stage_classifier_bundle()
        assert len(tries) == 3
        assert not classifier_artifacts.classifier_bundle_ready()

    def test_read_only_model_home_refuses_before_any_network(self):
        # The retired classifier path had NO read-only guard: it attempted
        # the mkdir + download and degraded silently. The shared layer
        # refuses loudly, before the lock and before the network.
        with mock.patch.dict(
            'os.environ', {'DAECORE_MODELS_READ_ONLY': '1'}, clear=False,
        ), mock.patch('huggingface_hub.hf_hub_download') as download:
            with pytest.raises(RuntimeError, match='read-only model home'):
                classifier_artifacts.stage_classifier_bundle()
        download.assert_not_called()

    def test_spec_without_registered_artifacts_refuses_to_stage(self):
        bad = classifier_artifacts.ClassifierBundleSpec(
            bundle_id='daecore/test-clf', hf_repo='org/test-clf',
            revision=_REV, onnx_file='model.onnx',
            realizations=self.spec.realizations,
        )
        with pytest.raises(ValueError):
            bad.managed_bundle()

    def test_mutable_revision_refuses_to_stage(self):
        with pytest.raises(ValueError):
            classifier_artifacts.ClassifierBundleSpec(
                bundle_id='daecore/test-clf', hf_repo='org/test-clf',
                revision='main', onnx_file='model.onnx',
                realizations=self.spec.realizations,
                artifacts=self.spec.artifacts,
            ).managed_bundle()
