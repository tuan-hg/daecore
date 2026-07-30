"""Comprehension-classifier bundle stage-on-first-warm (download-on-demand).

Mirrors ``tests/inference/test_rerank_staging.py``: ``hf_hub_download`` is
MONKEYPATCHED to drop fixture files with known sha256 into a temp dir, so no
real network or model load happens. Asserts the sentinel is written only on a
full, checksum-verified set; a mismatch leaves NO sentinel; and the fail-soft
path returns without staging on a download error.
"""
from __future__ import annotations

import hashlib
import os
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
        self.cache_dirs: list[Path] = []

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

    # --- one persistent copy --------------------------------------------

    def _cache_dl(self, repo, filename, **kw):
        """Materialize the blob inside the cache_dir the caller supplied.

        A real `hf_hub_download` writes into its cache and returns that path,
        so the stub must too — otherwise the test cannot observe where the
        download landed, which is the property under test.
        """
        cache_dir = Path(kw['cache_dir'])
        self.cache_dirs.append(cache_dir)
        blob = cache_dir / 'blobs' / Path(filename).name
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(self.contents[Path(filename).name])
        return str(blob)

    def test_download_never_touches_the_global_hub_cache(self):
        self.cache_dirs = []
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._cache_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
        self.assertTrue(self.cache_dirs, 'every download must be given a cache_dir')
        for cache_dir in self.cache_dirs:
            self.assertEqual(cache_dir, C._stage_scratch_cache(self.dest))

    def test_exactly_one_persistent_copy_survives(self):
        self.cache_dirs = []
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._cache_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
        self.assertTrue(C._classifier_staged_ok(self.dest, self.spec))
        self.assertFalse(
            C._stage_scratch_cache(self.dest).exists(),
            'the staging cache is duplication once the bundle is verified',
        )
        self.assertEqual(
            sorted(p.name for p in self.dest.iterdir()),
            sorted([C._CLASSIFIER_STAGE_SENTINEL, *self.contents]),
        )

    def test_checksum_verification_still_runs_against_the_scratch_download(self):
        self.cache_dirs = []

        def corrupt(repo, filename, **kw):
            cache_dir = Path(kw['cache_dir'])
            blob = cache_dir / 'blobs' / Path(filename).name
            blob.parent.mkdir(parents=True, exist_ok=True)
            name = Path(filename).name
            blob.write_bytes(
                b'tampered' if name == 'config.json' else self.contents[name]
            )
            return str(blob)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=corrupt):
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                C._stage_classifier_bundle(self.spec, self.dest)
        self.assertFalse((self.dest / C._CLASSIFIER_STAGE_SENTINEL).is_file())
        self.assertFalse((self.dest / 'config.json').is_file())

    def test_failed_stage_keeps_the_cache_for_resume(self):
        self.cache_dirs = []

        def partial(repo, filename, **kw):
            if Path(filename).name == 'config.json':
                raise RuntimeError('simulated mid-download failure')
            return self._cache_dl(repo, filename, **kw)

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=partial):
            with self.assertRaises(RuntimeError):
                C._stage_classifier_bundle(self.spec, self.dest)
        # No sentinel, so the cache stays: the next attempt resumes from what
        # already landed instead of restarting the whole transfer.
        self.assertTrue(C._stage_scratch_cache(self.dest).exists())

    def test_stranded_cache_is_swept_on_the_staged_fast_path(self):
        self.cache_dirs = []
        with mock.patch('huggingface_hub.hf_hub_download', side_effect=self._cache_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
        scratch = C._stage_scratch_cache(self.dest)
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / 'leftover').write_text('x', encoding='utf-8')
        C._stage_classifier_bundle(self.spec, self.dest)
        self.assertFalse(scratch.exists())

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

    # --- progress suppression stays inside the download ------------------

    def test_staging_leaves_no_process_wide_progress_opt_out(self):
        # HF_HUB_DISABLE_PROGRESS_BARS is read as operator intent by the
        # embedder's staging policy, so a classifier stage that plants it
        # silences a later embedder download on an operator's terminal.
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith('HF_HUB_DISABLE_')
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch('huggingface_hub.hf_hub_download', side_effect=self._ok_dl):
            C._stage_classifier_bundle(self.spec, self.dest)
            self.assertNotIn('HF_HUB_DISABLE_PROGRESS_BARS', os.environ)

    def test_staging_quiets_its_own_download(self):
        # Kills a "fix" that drops the suppression instead of scoping it.
        from huggingface_hub.utils import (
            are_progress_bars_disabled,
            enable_progress_bars,
        )
        enable_progress_bars()
        self.addCleanup(enable_progress_bars)
        if are_progress_bars_disabled():
            # An ambient opt-out is bound into the hub at import; the scope
            # cannot (and must not) change it, so nothing is left to prove.
            self.skipTest('progress bars disabled by the ambient environment')
        during: list[bool] = []

        def dl(repo, filename, **kw):
            during.append(are_progress_bars_disabled())
            return self._ok_dl(repo, filename, **kw)

        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith('HF_HUB_DISABLE_')
        }
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch('huggingface_hub.hf_hub_download', side_effect=dl):
            C._stage_classifier_bundle(self.spec, self.dest)
        self.assertTrue(during and all(during))
        self.assertFalse(are_progress_bars_disabled())


if __name__ == '__main__':
    unittest.main()
