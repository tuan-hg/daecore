"""Reranker bundle stage-on-first-use (download-on-demand) orchestration."""
import contextlib
import dataclasses
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import lora_reranker as L
from daecore.inference import model_registry as mr
from daecore.inference.sequence_budget import (
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
)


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
        # An unregistered fixture retains the conservative total-pair floor.
        self.assertEqual(self.spec.max_seq_len, 512)
        self.assertEqual(
            json.loads((self.dest / ".staged-ok").read_text(encoding="utf-8")),
            L._bundle_stage_identity(self.spec),
        )
        self.assertTrue(L._bundle_staged_ok(self.dest, self.spec))

    def test_idempotent_no_redownload(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
            first = len(self.calls)
            L._stage_rerank_bundle(self.spec, self.dest)  # second call, already staged
        self.assertEqual(len(self.calls), first)  # no new downloads

    def test_read_only_model_home_refuses_incomplete_bundle(self):
        with mock.patch.dict(
            os.environ, {'DAECORE_MODELS_READ_ONLY': '1'}, clear=False,
        ):
            with mock.patch('huggingface_hub.hf_hub_download') as download:
                with self.assertRaisesRegex(RuntimeError, 'read-only model home'):
                    L._stage_rerank_bundle(self.spec, self.dest)
            download.assert_not_called()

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

    def test_content_tokenizer_drift_is_not_marked_ready(self):
        spec = dataclasses.replace(
            self.spec,
            content_tokenizer_sha256="a" * 64,
        )
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=self._ok_dl,
        ), mock.patch.object(
            L,
            "content_tokenizer_fingerprint",
            return_value="b" * 64,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "content tokenizer does not match",
            ):
                L._stage_rerank_bundle(spec, self.dest)
        self.assertFalse((self.dest / ".staged-ok").is_file())

    def test_registered_artifact_hash_mismatch_is_not_marked_ready(self):
        spec = dataclasses.replace(
            self.spec,
            artifact_sha256="a" * 64,
        )
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=self._ok_dl,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "registered artifact checksum mismatch",
            ):
                L._stage_rerank_bundle(spec, self.dest)
        self.assertFalse((self.dest / ".staged-ok").is_file())

    def test_successful_profile_replacement_drops_superseded_graph(self):
        spec = dataclasses.replace(
            self.spec,
            onnx_file="onnx/model_fp16.onnx",
        )
        self.dest.mkdir()
        (self.dest / "model_int8.onnx").write_bytes(b"superseded")
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=self._ok_dl,
        ):
            L._stage_rerank_bundle(spec, self.dest)

        self.assertTrue((self.dest / "model_fp16.onnx").is_file())
        self.assertFalse((self.dest / "model_int8.onnx").exists())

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


class SingleCopyStagingTests(unittest.TestCase):
    """Staging must leave ONE persistent copy of each artifact.

    Downloading through the global hub cache left every blob on disk twice —
    once as a cache blob, once as the flat staged copy — even though nothing
    ever reads the bundle through the hub. Across the reranker and classifier
    bundles that duplicate ran to gigabytes.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rr-onecopy-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.dest = self.tmp / "bundle"
        self.spec = L.RerankBundleSpec(
            bundle_id="daecore/test-rr", hf_repo="org/test-rr",
            onnx_file="onnx/model_int8.onnx", revision="0123abcd",
        )
        self.cache_dirs = []

    def _cache_dl(self, repo, filename, **kw):
        """Materialize the blob INSIDE the cache_dir the caller supplied.

        A real `hf_hub_download` writes to its cache and returns that path, so
        the stub must too — otherwise the test cannot see where the download
        landed, which is the whole point.
        """
        cache_dir = Path(kw["cache_dir"])
        self.cache_dirs.append(cache_dir)
        blob = cache_dir / "blobs" / Path(filename).name
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_text(f"content-of-{filename}", encoding="utf-8")
        return str(blob)

    def test_download_never_touches_the_global_hub_cache(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._cache_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
        self.assertTrue(self.cache_dirs, "every download must be given a cache_dir")
        for cache_dir in self.cache_dirs:
            self.assertEqual(cache_dir, L._stage_scratch_cache(self.dest))

    def test_exactly_one_persistent_copy_survives(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._cache_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
        self.assertTrue(L._bundle_staged_ok(self.dest, self.spec))
        self.assertFalse(
            L._stage_scratch_cache(self.dest).exists(),
            "the staging cache is duplication once the bundle is verified",
        )
        # The scratch is a SIBLING, so nothing that reads the bundle dir can
        # be perturbed by a stage that was interrupted.
        self.assertEqual(
            sorted(p.name for p in self.dest.iterdir()),
            sorted(["model_int8.onnx", ".staged-ok", *self.spec.files]),
        )

    def test_checksum_verification_still_runs(self):
        # The staged copy is re-hashed against its source before the sentinel;
        # a corrupted copy must abort the stage.
        real_copy = L._shutil.copy2

        def corrupt_copy(src, dst):
            real_copy(src, dst)
            if Path(dst).name == "config.json":
                Path(dst).write_text("tampered-in-transit", encoding="utf-8")

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._cache_dl), \
             mock.patch.object(L._shutil, "copy2", side_effect=corrupt_copy):
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                L._stage_rerank_bundle(self.spec, self.dest)
        self.assertFalse((self.dest / ".staged-ok").is_file())

    def test_failed_stage_keeps_the_cache_for_resume(self):
        def partial(repo, filename, **kw):
            if filename == "config.json":
                raise RuntimeError("simulated mid-download failure")
            return self._cache_dl(repo, filename, **kw)

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=partial):
            with self.assertRaises(RuntimeError):
                L._stage_rerank_bundle(self.spec, self.dest)
        # No sentinel, so the cache stays: the next attempt resumes from what
        # already landed instead of restarting the whole transfer.
        self.assertFalse((self.dest / ".staged-ok").is_file())
        self.assertTrue(L._stage_scratch_cache(self.dest).exists())

    def test_stranded_cache_is_swept_on_the_staged_fast_path(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._cache_dl):
            L._stage_rerank_bundle(self.spec, self.dest)
        # Simulate residue left by an earlier interrupted run that a later run
        # completed: the fast path must not let it outlive the bundle.
        scratch = L._stage_scratch_cache(self.dest)
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / "leftover").write_text("x", encoding="utf-8")
        L._stage_rerank_bundle(self.spec, self.dest)
        self.assertFalse(scratch.exists())

    def test_allow_list_is_enforced_before_any_network(self):
        # make_reranker checks the allow-list BEFORE resolving/staging a
        # bundle, so a typo-squat id can never reach the hub. (Local
        # `daecore/` ids are exempt by design — they resolve on disk.)
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch("huggingface_hub.hf_hub_download") as download, \
             mock.patch.object(L, "_ensure_bundle_staged") as staged:
            os.environ.pop("DAECORE_ALLOW_ARBITRARY_MODELS", None)
            with self.assertRaisesRegex(ValueError, "allow-list"):
                L.make_reranker(model_id="evil/typosquat-reranker")
        download.assert_not_called()
        staged.assert_not_called()


# Synthetic unregistered id used to prove that bring-your-own bundles retain
# LoraOnnxReranker's conservative 512-token pair-wide default.
_UNREGISTERED_BERT_FAMILY_TEST_ID = "daecore/test-bert-family-reranker"


class MakeRerankerArchitectureAwareTests(unittest.TestCase):
    """Only an exact registered bundle may override the safe pair-wide floor."""

    def _captured_kwargs(self, model_id, env_dir=None):
        captured = {}

        class _FakeReranker:
            def __init__(self, onnx_dir=None, providers=None, **kw):
                captured["kwargs"] = kw
                self.session = mock.Mock()
                self.session.get_providers.return_value = list(
                    providers or ["CPUExecutionProvider"]
                )

        with mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(L, "_ensure_bundle_staged", side_effect=lambda mid, d: Path(d)), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DAECORE_LORA_RERANKER_DIR", None)
            if env_dir is not None:
                os.environ["DAECORE_LORA_RERANKER_DIR"] = env_dir
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if model_id == "daecore/gte-reranker-modernbert" and env_dir is None
                else None
            )
            L.make_reranker(providers=providers, model_id=model_id)
        return captured["kwargs"]

    def test_known_modernbert_bundle_receives_registered_serving_contract(self):
        kwargs = self._captured_kwargs("daecore/gte-reranker-modernbert")
        self.assertEqual(
            kwargs.get("max_length"),
            PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
        )
        self.assertIsNotNone(kwargs.get("sequence_profile"))
        self.assertIsNotNone(kwargs.get("expected_content_tokenizer_sha256"))
        self.assertEqual(kwargs.get("weights_name"), "model_fp16.onnx")
        self.assertEqual(kwargs.get("required_provider"), "CUDAExecutionProvider")
        self.assertEqual(kwargs.get("batch_size"), 4)
        self.assertTrue(kwargs.get("length_sort"))

    def test_unknown_daecore_id_does_not_inherit_shared_budget(self):
        # _UNREGISTERED_BERT_FAMILY_TEST_ID is a `daecore/`-prefixed id with
        # NO entry in RERANK_BUNDLE_SPECS (e.g. an unregistered BERT-family
        # bring-your-own bundle) -- it must fall through to
        # LoraOnnxReranker's own conservative default, never silently
        # receive the ModernBERT budget.
        kwargs = self._captured_kwargs(_UNREGISTERED_BERT_FAMILY_TEST_ID)
        self.assertNotIn("max_length", kwargs)
        self.assertNotIn("sequence_profile", kwargs)

    def test_registered_bundle_refuses_non_cuda_provider_before_staging(self):
        with mock.patch.object(L, "_ensure_bundle_staged") as staged:
            with self.assertRaisesRegex(
                L.RerankerProviderUnavailable,
                "CUDAExecutionProvider",
            ):
                L.make_reranker(
                    providers=["CPUExecutionProvider"],
                    model_id="daecore/gte-reranker-modernbert",
                )
        staged.assert_not_called()

    def test_registered_cuda_runtime_is_preloaded_before_staging(self):
        events = []
        runtime = mock.Mock()
        def _preload(**_kwargs):
            print("preload diagnostic")
            events.append("preload")
        runtime.preload_dlls.side_effect = _preload

        class _Session:
            @staticmethod
            def get_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        class _FakeReranker:
            def __init__(self, **_kwargs):
                self.session = _Session()

        def _stage(_model_id, destination):
            events.append("stage")
            return Path(destination)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), \
             mock.patch.dict(sys.modules, {"onnxruntime": runtime}), \
             mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(L, "_ensure_bundle_staged", side_effect=_stage):
            L.make_reranker(
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                model_id="daecore/gte-reranker-modernbert",
            )

        self.assertEqual(events[:2], ["preload", "stage"])
        runtime.preload_dlls.assert_called_once_with(directory="")
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("preload diagnostic", stderr.getvalue())

    def test_registered_bundle_refuses_silent_provider_fallback(self):
        class _Session:
            @staticmethod
            def get_providers():
                return ["CPUExecutionProvider"]

        class _FakeReranker:
            def __init__(self, **_kwargs):
                self.session = _Session()

        with mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(
                 L,
                 "_ensure_bundle_staged",
                 return_value=Path("C:/staged-reranker"),
             ):
            with self.assertRaisesRegex(
                L.RerankerProviderUnavailable,
                "fell back",
            ):
                L.make_reranker(
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    model_id="daecore/gte-reranker-modernbert",
                )

    def test_byo_directory_override_never_forces_shared_budget(self):
        # DAECORE_LORA_RERANKER_DIR can point the DEFAULT id's bytes at a
        # bundle of any architecture -- the id string alone must never be
        # trusted to imply ModernBERT, even when it nominally names the
        # known ModernBERT bundle.
        with tempfile.TemporaryDirectory() as td:
            kwargs = self._captured_kwargs("daecore/gte-reranker-modernbert", env_dir=td)
        self.assertNotIn("max_length", kwargs)
        self.assertNotIn("sequence_profile", kwargs)


class _FakeTTY:
    def isatty(self):
        return True


class StagingProgressScopeTests(unittest.TestCase):
    """A reranker stage may quiet its OWN download, never the next stage's.

    ``HF_HUB_DISABLE_PROGRESS_BARS`` doubles as operator intent: the embedder's
    staging policy (``model_registry._quiet_hf_download``) lets a PRESENT value
    outrank an attached terminal. A reranker stage that plants it therefore
    masquerades as an operator opt-out and silences the progress of every
    embedder download that follows in the same process.
    """

    def setUp(self):
        from huggingface_hub.utils import (
            are_progress_bars_disabled,
            disable_progress_bars,
            enable_progress_bars,
        )
        self.tmp = Path(tempfile.mkdtemp(prefix="rr-progress-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # The hub's progress switch is a process-global, so restore whatever
        # this process had: a suppression leaked from here would silently
        # weaken every later staging test in the same interpreter.
        self.addCleanup(
            disable_progress_bars if are_progress_bars_disabled()
            else enable_progress_bars
        )
        self._saved_server_context = mr._SERVER_CONTEXT
        mr._SERVER_CONTEXT = False
        self.addCleanup(setattr, mr, "_SERVER_CONTEXT", self._saved_server_context)
        self.hfsrc = self.tmp / "hf"
        self.hfsrc.mkdir()
        self.dest = self.tmp / "bundle"
        self.spec = L.RerankBundleSpec(
            bundle_id="daecore/test-rr", hf_repo="org/test-rr",
            onnx_file="onnx/model_int8.onnx", revision="0123abcd",
        )

    def _dl(self, repo, filename, **kw):
        p = self.hfsrc / Path(filename).name
        p.write_text(f"content-of-{filename}", encoding="utf-8")
        return str(p)

    def _without_hub_disable_vars(self):
        """Patch os.environ with every HF_HUB_DISABLE_* key removed."""
        env = {
            k: v for k, v in os.environ.items()
            if not k.startswith("HF_HUB_DISABLE_")
        }
        return mock.patch.dict(os.environ, env, clear=True)

    def test_a_stage_leaves_a_later_embedder_stage_visible_on_a_tty(self):
        # Both stages run inside ONE env patch on purpose: re-entering a clean
        # environment between them would wash away the very pollution under
        # test and pass against the bug.
        with self._without_hub_disable_vars(), \
                mock.patch.object(sys, "stderr", _FakeTTY()), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=self._dl), \
                mock.patch("huggingface_hub.utils.disable_progress_bars"), \
                mock.patch("huggingface_hub.utils.enable_progress_bars") as enable:
            L._stage_rerank_bundle(self.spec, self.dest)
            self.assertNotIn("HF_HUB_DISABLE_PROGRESS_BARS", os.environ)
            # Ignore the scope's own restore; only the embedder stage that
            # follows is under test here.
            enable.reset_mock()
            mr._quiet_hf_download()
            self.assertTrue(enable.called)
            self.assertNotIn("HF_HUB_DISABLE_PROGRESS_BARS", os.environ)

    def test_the_stage_download_itself_stays_quiet(self):
        # Kills a "fix" that drops the suppression instead of scoping it: with
        # the real hub switches in play, bars are off while the bundle
        # downloads and the process is left exactly as it was found.
        from huggingface_hub.utils import (
            are_progress_bars_disabled,
            enable_progress_bars,
        )
        enable_progress_bars()
        if are_progress_bars_disabled():
            # An ambient operator opt-out is bound into the hub at import; the
            # scope cannot (and must not) change it, so there is nothing here
            # left to prove.
            self.skipTest("progress bars disabled by the ambient environment")
        during: list[bool] = []

        def dl(repo, filename, **kw):
            during.append(are_progress_bars_disabled())
            return self._dl(repo, filename, **kw)

        with self._without_hub_disable_vars(), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=dl):
            L._stage_rerank_bundle(self.spec, self.dest)
        self.assertTrue(during and all(during))
        self.assertFalse(are_progress_bars_disabled())

    def test_a_failed_stage_still_restores_progress(self):
        # The checksum/completeness refusals raise out of the download loop; a
        # suppression left behind there silences the next stage just as surely
        # as a successful one would.
        from huggingface_hub.utils import (
            are_progress_bars_disabled,
            enable_progress_bars,
        )
        enable_progress_bars()
        if are_progress_bars_disabled():
            self.skipTest("progress bars disabled by the ambient environment")

        def boom(repo, filename, **kw):
            raise RuntimeError("simulated mid-download failure")

        with self._without_hub_disable_vars(), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=boom):
            with self.assertRaises(RuntimeError):
                L._stage_rerank_bundle(self.spec, self.dest)
        self.assertFalse(are_progress_bars_disabled())

    def test_an_operator_opt_out_survives_a_stage(self):
        # Scoping must not become a general env janitor: a variable the
        # operator set outranks staging and has to outlive it.
        with mock.patch.dict(
            os.environ, {"HF_HUB_DISABLE_PROGRESS_BARS": "1"}, clear=False,
        ), mock.patch("huggingface_hub.hf_hub_download", side_effect=self._dl):
            L._stage_rerank_bundle(self.spec, self.dest)
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")


if __name__ == "__main__":
    unittest.main()
