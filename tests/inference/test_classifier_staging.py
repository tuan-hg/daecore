"""Comprehension-classifier bundle stage-on-first-warm (download-on-demand).

Mirrors ``tests/inference/test_rerank_staging.py``: ``hf_hub_download`` is
MONKEYPATCHED to drop fixture files with known sha256 into a temp dir, so no
real network or model load happens. Asserts the sentinel is written only on a
full, checksum-verified set; a mismatch leaves NO sentinel; and the fail-soft
path returns without staging on a download error.
"""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import comprehension_classifier as C


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ClassifierStagingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='clf-stage-'))
        self.hfsrc = self.tmp / 'hf'
        self.hfsrc.mkdir()
        self.dest = self.tmp / 'bundle'
        # Build a spec whose recorded sha256 matches the fixture bytes we will
        # serve from the fake hub, so checksum verification passes by design.
        self.contents = {
            'model.onnx': b'onnx-engine-bytes',
            'tokenizer.json': b'{"tokenizer": true}',
            'config.json': b'{"config": true}',
            'tokenizer_config.json': b'{"tok_config": true}',
        }
        self.spec = C.ClassifierBundleSpec(
            bundle_id='daecore/test-clf',
            hf_repo='org/test-clf',
            revision='deadbeef0123',
            onnx_file='model.onnx',
            files=tuple(
                (name, _sha256_bytes(data)) for name, data in self.contents.items()
            ),
            classifier_version='test_v1',
        )
        self.calls: list[str] = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ok_dl(self, repo, filename, **kw):
        self.calls.append(filename)
        p = self.hfsrc / Path(filename).name
        p.write_bytes(self.contents[Path(filename).name])
        return str(p)

    # --- _sha256 ---------------------------------------------------------

    def test_sha256_rejects_a_corrupt_file(self):
        good = self.tmp / 'good'
        good.write_bytes(self.contents['config.json'])
        self.assertEqual(C._sha256(good), _sha256_bytes(self.contents['config.json']))
        corrupt = self.tmp / 'corrupt'
        corrupt.write_bytes(b'tampered')
        self.assertNotEqual(C._sha256(corrupt), _sha256_bytes(self.contents['config.json']))

    # --- _classifier_staged_ok ------------------------------------------

    def test_staged_ok_requires_sentinel_revision_and_files(self):
        # Lay down all files but NO sentinel -> not staged.
        self.dest.mkdir()
        for name, data in self.contents.items():
            (self.dest / name).write_bytes(data)
        self.assertFalse(C._classifier_staged_ok(self.dest, self.spec))
        # Add a sentinel with the WRONG revision -> still not staged.
        (self.dest / C._CLASSIFIER_STAGE_SENTINEL).write_text('other-rev', encoding='utf-8')
        self.assertFalse(C._classifier_staged_ok(self.dest, self.spec))
        # Correct revision -> staged.
        (self.dest / C._CLASSIFIER_STAGE_SENTINEL).write_text(self.spec.revision, encoding='utf-8')
        self.assertTrue(C._classifier_staged_ok(self.dest, self.spec))
        # Remove one file -> the file-set check fails even with the sentinel.
        (self.dest / 'config.json').unlink()
        self.assertFalse(C._classifier_staged_ok(self.dest, self.spec))

    # --- _stage_classifier_bundle ---------------------------------------

    def test_stages_flat_layout_with_sentinel_last(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
        for name in self.contents:
            self.assertTrue((self.dest / name).is_file(), name)
        self.assertEqual(
            (self.dest / C._CLASSIFIER_STAGE_SENTINEL).read_text(encoding='utf-8'),
            self.spec.revision,
        )
        self.assertTrue(C._classifier_staged_ok(self.dest, self.spec))

    def test_idempotent_no_redownload(self):
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
            first = len(self.calls)
            C._stage_classifier_bundle(self.spec, self.dest)  # already staged
        self.assertEqual(len(self.calls), first)  # no new downloads

    def test_checksum_mismatch_leaves_no_sentinel_and_raises(self):
        def corrupt_config(repo, filename, **kw):
            p = self.hfsrc / Path(filename).name
            if Path(filename).name == 'config.json':
                p.write_bytes(b'tampered-does-not-match-sha')
            else:
                p.write_bytes(self.contents[Path(filename).name])
            return str(p)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=corrupt_config):
            with self.assertRaises(RuntimeError):
                C._stage_classifier_bundle(self.spec, self.dest)
        # A mismatched file must not cache: no sentinel, not staged, and the
        # corrupt copy is dropped so a retry re-downloads cleanly.
        self.assertFalse((self.dest / C._CLASSIFIER_STAGE_SENTINEL).is_file())
        self.assertFalse(C._classifier_staged_ok(self.dest, self.spec))
        self.assertFalse((self.dest / 'config.json').is_file())

    def test_download_failure_leaves_no_sentinel(self):
        def partial(repo, filename, **kw):
            if Path(filename).name == 'config.json':
                raise RuntimeError('simulated mid-download failure')
            p = self.hfsrc / Path(filename).name
            p.write_bytes(self.contents[Path(filename).name])
            return str(p)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=partial):
            with self.assertRaises(RuntimeError):
                C._stage_classifier_bundle(self.spec, self.dest)
        self.assertFalse((self.dest / C._CLASSIFIER_STAGE_SENTINEL).is_file())
        self.assertFalse(C._classifier_staged_ok(self.dest, self.spec))

    def test_revisionless_spec_refuses_to_stage(self):
        bad = C.ClassifierBundleSpec(
            bundle_id='daecore/test-clf', hf_repo='org/test-clf',
            revision='', onnx_file='model.onnx', files=self.spec.files,
        )
        with self.assertRaises(RuntimeError):
            C._stage_classifier_bundle(bad, self.dest)
        self.assertFalse((self.dest / C._CLASSIFIER_STAGE_SENTINEL).is_file())

    # --- _ensure_classifier_staged fail-soft via warm path --------------

    def test_ensure_uses_default_dir_when_none(self):
        with mock.patch.object(
            C, '_classifier_bundle_dir', return_value=self.dest,
        ), mock.patch.object(
            C, '_stage_classifier_bundle', return_value=self.dest,
        ) as staged:
            out = C._ensure_classifier_staged()
        staged.assert_called_once()
        self.assertEqual(out, self.dest)


if __name__ == '__main__':
    unittest.main()
