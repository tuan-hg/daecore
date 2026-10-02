"""Classifier bundle delivery through the shared managed-artifact layer.

``hf_hub_download`` is MONKEYPATCHED to drop fixture files with known sha256
into the engine's staging directory, so no real network or model load
happens. Engine-generic behaviors (resume, locking, scratch hygiene,
progress scope) are pinned once in ``test_model_assets.py`` /
``test_rerank_staging.py``; this file pins the classifier-specific wiring.
"""
from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference.model import assets as ma
from daecore.inference.roles import classifier as C

_REV = "d" * 40


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_CONTENTS = {
    'model.onnx': b'onnx-engine-bytes',
    'tokenizer.json': b'{"tokenizer": true}',
    'config.json': b'{"config": true}',
    'tokenizer_config.json': b'{"tok_config": true}',
}


def _fixture_spec() -> C.ClassifierBundleSpec:
    return C.ClassifierBundleSpec(
        bundle_id='daecore/test-clf',
        hf_repo='org/test-clf',
        revision=_REV,
        onnx_file='model.onnx',
        realizations=(C.ClassifierRealization('CPUExecutionProvider', 'test-cpu'),),
        artifacts=tuple(
            ma.ArtifactFile(name, name, _sha256_bytes(data), len(data))
            for name, data in _CONTENTS.items()
        ),
        classifier_version='test_v1',
    )


class ClassifierStagingTests(unittest.TestCase):
    def setUp(self):
        import tempfile

        self._home = tempfile.TemporaryDirectory(
            prefix='clf-home-', ignore_cleanup_errors=True,
        )
        self.addCleanup(self._home.cleanup)
        env = mock.patch.dict(
            'os.environ', {'DAECORE_HOME': self._home.name}, clear=False,
        )
        env.start()
        self.addCleanup(env.stop)
        import os

        os.environ.pop('DAECORE_MODELS_HOME', None)
        os.environ.pop('DAECORE_MODELS_READ_ONLY', None)
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        self.spec = _fixture_spec()
        self.bundle_patch = mock.patch.object(C, 'CLASSIFIER_BUNDLE', self.spec)
        self.bundle_patch.start()
        self.addCleanup(self.bundle_patch.stop)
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
        self.assertFalse(C.classifier_bundle_ready())
        # Stage properly -> ready.
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._ensure_classifier_staged()
        self.assertTrue(C.classifier_bundle_ready())
        # A same-length rewrite is caught by exact verification.
        (self.dest / 'config.json').write_bytes(b'{"config": trie}')
        ma._VERIFIED_MEMO.clear()
        self.assertFalse(C.classifier_bundle_ready())

    def test_a_different_registered_revision_is_a_different_bundle(self):
        # The retired flat layout re-used one directory across revisions and
        # trusted a bare revision-string sentinel. Revision-addressed bundles
        # make a spec change target a NEW directory, retaining the old one.
        import dataclasses

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._ensure_classifier_staged()
        self.assertTrue(C.classifier_bundle_ready())
        successor = dataclasses.replace(self.spec, revision='e' * 40)
        self.assertNotEqual(
            successor.managed_bundle().dir(), self.spec.managed_bundle().dir(),
        )
        with mock.patch.object(C, 'CLASSIFIER_BUNDLE', successor):
            self.assertFalse(C.classifier_bundle_ready())
        self.assertTrue(C.classifier_bundle_ready())

    # --- staging ---------------------------------------------------------

    def test_stages_flat_layout_with_sentinel_last(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            resolved = C._ensure_classifier_staged()
        self.assertEqual(resolved, self.dest)
        for name in _CONTENTS:
            self.assertTrue((self.dest / name).is_file(), name)
        self.assertTrue((self.dest / ma.BUNDLE_SENTINEL).is_file())
        self.assertTrue(C.classifier_bundle_ready())

    def test_idempotent_no_redownload(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._ensure_classifier_staged()
            first = len(self.calls)
            C._ensure_classifier_staged()  # already staged
        self.assertEqual(len(self.calls), first)  # no new downloads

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
            with self.assertRaisesRegex(RuntimeError, 'registered installed identity'):
                C._ensure_classifier_staged()
        # A mismatched file must not cache: no sentinel, not staged, and the
        # corrupt copy is dropped so a retry re-downloads cleanly.
        self.assertFalse((self.dest / ma.BUNDLE_SENTINEL).is_file())
        self.assertFalse(C.classifier_bundle_ready())
        self.assertFalse((self.dest / 'config.json').is_file())

    def test_download_failure_leaves_no_sentinel(self):
        def partial(repo, filename, **kw):
            if Path(filename).name == 'config.json':
                raise RuntimeError('simulated mid-download failure')
            return self._ok_dl(repo, filename, **kw)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=partial):
            with self.assertRaises(RuntimeError):
                C._ensure_classifier_staged()
        self.assertFalse((self.dest / ma.BUNDLE_SENTINEL).is_file())
        self.assertFalse(C.classifier_bundle_ready())

    def test_read_only_model_home_refuses_before_any_network(self):
        # The retired classifier path had NO read-only guard: it attempted
        # the mkdir + download and degraded silently. The shared layer
        # refuses loudly, before the lock and before the network.
        with mock.patch.dict(
            'os.environ', {'DAECORE_MODELS_READ_ONLY': '1'}, clear=False,
        ), mock.patch('huggingface_hub.hf_hub_download') as download:
            with self.assertRaisesRegex(RuntimeError, 'read-only model home'):
                C._ensure_classifier_staged()
        download.assert_not_called()

    def test_spec_without_registered_artifacts_refuses_to_stage(self):
        bad = C.ClassifierBundleSpec(
            bundle_id='daecore/test-clf', hf_repo='org/test-clf',
            revision=_REV, onnx_file='model.onnx',
            realizations=self.spec.realizations,
        )
        with self.assertRaises(ValueError):
            bad.managed_bundle()

    def test_mutable_revision_refuses_to_stage(self):
        with self.assertRaises(ValueError):
            C.ClassifierBundleSpec(
                bundle_id='daecore/test-clf', hf_repo='org/test-clf',
                revision='main', onnx_file='model.onnx',
                realizations=self.spec.realizations,
                artifacts=self.spec.artifacts,
            ).managed_bundle()


if __name__ == '__main__':
    unittest.main()
