"""Reranker bundle stage-on-first-use (download-on-demand) orchestration."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import lora_reranker as L


class RerankStagingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rr-stage-"))
        self.hfsrc = self.tmp / "hf"
        self.hfsrc.mkdir()
        self.dest = self.tmp / "bundle"
        self.spec = L.RerankBundleSpec(
            bundle_id="daecore/test-rr", hf_repo="org/test-rr",
            onnx_file="onnx/model_int8.onnx", revision="0123abcd",
        )
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _ok_dl(self, repo, filename, **kw):
        self.calls.append(filename)
        p = self.hfsrc / Path(filename).name  # HF returns onnx/x.onnx; basename it
        p.write_text(f"content-of-{filename}", encoding="utf-8")
        return str(p)

    def test_stages_flat_layout_with_sentinel(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
        # ONNX flattened from the repo's onnx/ subdir to the bundle root.
        self.assertTrue((self.dest / "model_int8.onnx").is_file())
        for f in self.spec.files:
            self.assertTrue((self.dest / f).is_file(), f)
        self.assertEqual((self.dest / ".staged-ok").read_text(encoding="utf-8"), "512\n0123abcd")
        self.assertTrue(L._bundle_staged_ok(self.dest, self.spec))

    def test_idempotent_no_redownload(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
            first = len(self.calls)
            L._stage_rerank_bundle(self.spec, self.dest)  # second call, already staged
        self.assertEqual(len(self.calls), first)  # no new downloads

    def test_download_failure_leaves_no_sentinel(self):
        def partial(repo, filename, **kw):
            if filename == "config.json":
                raise RuntimeError("simulated mid-download failure")
            p = self.hfsrc / Path(filename).name
            p.write_text("x", encoding="utf-8")
            return str(p)
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=partial):
            with self.assertRaises(RuntimeError):
                L._stage_rerank_bundle(self.spec, self.dest)
        # A partial bundle must NOT be trusted: no sentinel -> not staged_ok.
        self.assertFalse((self.dest / ".staged-ok").is_file())
        self.assertFalse(L._bundle_staged_ok(self.dest, self.spec))

    def test_unknown_bundle_passes_through_untouched(self):
        d = self.tmp / "unknown"
        out = L._ensure_bundle_staged("daecore/not-a-known-bundle", d)
        self.assertEqual(Path(out), d)
        self.assertFalse(d.exists())  # no staging attempted for an unknown id

    def test_known_bundle_routes_to_staging(self):
        with mock.patch.object(L, "_stage_rerank_bundle", return_value=self.dest) as m:
            out = L._ensure_bundle_staged("daecore/gte-reranker-modernbert", self.dest)
        m.assert_called_once()
        self.assertEqual(out, self.dest)


if __name__ == "__main__":
    unittest.main()
