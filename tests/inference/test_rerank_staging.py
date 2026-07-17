"""Reranker bundle stage-on-first-use (download-on-demand) orchestration."""
import inspect
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from daecore.inference import lora_reranker as L
from daecore.inference import model_registry as mr
from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET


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
        # The fixture spec omits max_seq_len, so it takes the conservative
        # RerankBundleSpec default (512, the BERT-family floor) -- the
        # sentinel records that value, not the ModernBERT-only budget.
        self.assertEqual(self.spec.max_seq_len, 512)
        self.assertEqual(
            (self.dest / ".staged-ok").read_text(encoding="utf-8"),
            "512\n0123abcd",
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


class SharedSequenceBudgetAlignmentTests(unittest.TestCase):
    """DENSE_SEQUENCE_BUDGET (1024) must be an EXPLICIT per-bundle
    opt-in, never a bare default a new/unrecognized spec silently inherits.
    ModernBERT (rotary position embeddings) is the only architecture that
    gets it; BERT-family bundles (absolute position embeddings) cap at
    their own native 512 (see tests/inference/test_model_registry.py for
    the embedder-side twin of this check, and MakeRerankerArchitectureAwareTests
    below for the make_reranker()-level wiring)."""

    def test_reranker_default_max_length_is_the_bert_family_floor(self):
        # The bare constructor default must NOT be the ModernBERT-only
        # shared budget -- a bring-your-own bundle (or any unrecognized
        # `daecore/<name>` id) constructed without an explicit override
        # must land on the conservative 512 floor, never 1024.
        default = inspect.signature(L.LoraOnnxReranker.__init__).parameters["max_length"].default
        self.assertEqual(default, 512)
        self.assertNotEqual(default, DENSE_SEQUENCE_BUDGET)

    def test_rerank_bundle_spec_default_is_the_bert_family_floor(self):
        # An omitted max_seq_len must land on the conservative 512 floor,
        # never inherit the ModernBERT-only shared budget -- mirrors
        # EmbedModelSpec's dataclass default. Only an EXPLICIT per-bundle
        # opt-in gets 1024 (see the daecore ModernBERT bundle assertion
        # below).
        spec = L.RerankBundleSpec(
            bundle_id="daecore/test-budget", hf_repo="org/test-budget",
            onnx_file="onnx/model_int8.onnx", revision="deadbeef",
        )
        self.assertEqual(spec.max_seq_len, 512)
        self.assertNotEqual(spec.max_seq_len, DENSE_SEQUENCE_BUDGET)

    def test_daecore_modernbert_bundle_opts_into_shared_budget_explicitly(self):
        from daecore import storage
        spec = L.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
        self.assertEqual(spec.max_seq_len, DENSE_SEQUENCE_BUDGET)

    def test_embedder_and_reranker_share_the_same_budget(self):
        # Alignment now lives at the EXPLICIT opt-in layer (the default
        # embedder spec and the default reranker bundle spec), not at the
        # bare constructor default -- see
        # test_reranker_default_max_length_is_the_bert_family_floor.
        from daecore import storage
        embed_len = mr.EMBED_MODEL_SPECS[storage.DEFAULT_EMBED_MODEL].max_seq_len
        rerank_len = L.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL].max_seq_len
        self.assertEqual(embed_len, rerank_len)
        self.assertEqual(embed_len, DENSE_SEQUENCE_BUDGET)


# Synthetic id for a hypothetical, unregistered `daecore/` reranker bundle --
# NOT a shipped model, and deliberately not in RERANK_BUNDLE_SPECS. Exists
# only to prove a BERT-family (non-ModernBERT) bring-your-own bundle falls
# through to LoraOnnxReranker's conservative 512 default rather than
# silently inheriting the ModernBERT-only shared budget.
_UNREGISTERED_BERT_FAMILY_TEST_ID = "daecore/test-bert-family-reranker"


class MakeRerankerArchitectureAwareTests(unittest.TestCase):
    """`make_reranker()` must not let a bring-your-own / unknown
    `daecore/<name>` reranker bundle silently inherit the ModernBERT dense
    budget. Only the verified `RERANK_BUNDLE_SPECS` entry -- and only when
    no BYO directory override is in play -- opts into DENSE_SEQUENCE_BUDGET
    explicitly; LoraOnnxReranker's own constructor default (the BERT-family
    floor, 512) covers everything else. Constructs against a fake
    LoraOnnxReranker so no real ONNX/tokenizer bundle is required."""

    def _captured_kwargs(self, model_id, env_dir=None):
        captured = {}

        class _FakeReranker:
            def __init__(self, onnx_dir=None, providers=None, **kw):
                captured["kwargs"] = kw

        with mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(L, "_ensure_bundle_staged", side_effect=lambda mid, d: Path(d)), \
             mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DAECORE_LORA_RERANKER_DIR", None)
            if env_dir is not None:
                os.environ["DAECORE_LORA_RERANKER_DIR"] = env_dir
            L.make_reranker(providers=None, model_id=model_id)
        return captured["kwargs"]

    def test_known_modernbert_bundle_gets_explicit_shared_budget(self):
        kwargs = self._captured_kwargs("daecore/gte-reranker-modernbert")
        self.assertEqual(kwargs.get("max_length"), DENSE_SEQUENCE_BUDGET)

    def test_unknown_daecore_id_does_not_inherit_shared_budget(self):
        # _UNREGISTERED_BERT_FAMILY_TEST_ID is a `daecore/`-prefixed id with
        # NO entry in RERANK_BUNDLE_SPECS (e.g. an unregistered BERT-family
        # bring-your-own bundle) -- it must fall through to
        # LoraOnnxReranker's own conservative default, never silently
        # receive the ModernBERT budget.
        kwargs = self._captured_kwargs(_UNREGISTERED_BERT_FAMILY_TEST_ID)
        self.assertNotIn("max_length", kwargs)

    def test_byo_directory_override_never_forces_shared_budget(self):
        # DAECORE_LORA_RERANKER_DIR can point the DEFAULT id's bytes at a
        # bundle of any architecture -- the id string alone must never be
        # trusted to imply ModernBERT, even when it nominally names the
        # known ModernBERT bundle.
        with tempfile.TemporaryDirectory() as td:
            kwargs = self._captured_kwargs("daecore/gte-reranker-modernbert", env_dir=td)
        self.assertNotIn("max_length", kwargs)


if __name__ == "__main__":
    unittest.main()
