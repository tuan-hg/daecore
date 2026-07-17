"""Embedder registry — spec consistency, tokenizer clamp, staging, routing."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import storage  # noqa: E402
from daecore.config import schema as config_schema  # noqa: E402
from daecore.inference import model_registry as mr  # noqa: E402
from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET  # noqa: E402

GTE = "Alibaba-NLP/gte-modernbert-base"


class SpecConsistencyTests(unittest.TestCase):
    def test_every_spec_dim_matches_storage_dim_table(self):
        # Drift guard: the spec dim and storage.infer_embed_dim (which builds
        # the vec0 table) must agree, or the index shape and the embedder
        # disagree at read time.
        for model_id, spec in mr.EMBED_MODEL_SPECS.items():
            self.assertEqual(
                storage.infer_embed_dim(model_id), spec.dim,
                f"dim drift for {model_id}",
            )

    def test_gte_is_the_universal_default_and_allowlisted(self):
        self.assertEqual(storage.DEFAULT_EMBED_MODEL, GTE)
        self.assertEqual(config_schema.DEFAULT_EMBED_MODEL, GTE)
        self.assertIn(GTE, storage.ALLOWED_EMBEDDER_MODELS)
        self.assertIn(GTE, mr.EMBED_MODEL_SPECS)

    def test_default_is_prefix_free(self):
        # The searcher prepends storage.EMBED_QUERY_PREFIX to queries; the
        # default spec must agree it is prefix-free, else queries are embedded
        # with a prefix documents never saw.
        self.assertEqual(mr.EMBED_MODEL_SPECS[GTE].query_prefix, "")
        self.assertEqual(storage.EMBED_QUERY_PREFIX, "")

    def test_gte_ships_int8_artifact(self):
        # The operator-chosen int8 default keeps the per-user download small.
        self.assertEqual(mr.EMBED_MODEL_SPECS[GTE].onnx_file, "onnx/model_int8.onnx")

    def test_gte_max_seq_len_reads_the_shared_sequence_budget(self):
        # Drift guard: the embedder's clamp and the reranker's truncation
        # window (tests/inference/test_rerank_staging.py) must both resolve
        # to the same DENSE_SEQUENCE_BUDGET constant, or "chunk -> embed ->
        # rerank" silently stops flowing the same window again.
        self.assertEqual(mr.EMBED_MODEL_SPECS[GTE].max_seq_len, DENSE_SEQUENCE_BUDGET)


class ClampTokenizerTests(unittest.TestCase):
    def _write(self, payload: dict) -> Path:
        d = Path(tempfile.mkdtemp())
        p = d / "tokenizer_config.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def test_overflow_sentinel_clamped_to_cap(self):
        p = self._write({"model_max_length": 10 ** 30, "pad_token": "[PAD]"})
        mr._clamp_tokenizer_max_length(p, 512)
        tc = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(tc["model_max_length"], 512)
        self.assertEqual(tc["pad_token"], "[PAD]")  # other keys preserved

    def test_already_finite_value_under_cap_untouched(self):
        p = self._write({"model_max_length": 256})
        mr._clamp_tokenizer_max_length(p, 512)
        self.assertEqual(json.loads(p.read_text())["model_max_length"], 256)

    def test_missing_field_is_set_to_cap(self):
        p = self._write({"pad_token": "[PAD]"})
        mr._clamp_tokenizer_max_length(p, 512)
        self.assertEqual(json.loads(p.read_text())["model_max_length"], 512)

    def test_finite_float_under_cap_is_left_alone(self):
        # A legitimate float length <= cap must NOT be forced up to the cap.
        p = self._write({"model_max_length": 256.0})
        mr._clamp_tokenizer_max_length(p, 512)
        self.assertEqual(json.loads(p.read_text())["model_max_length"], 256.0)

    def test_float_overflow_sentinel_is_clamped(self):
        p = self._write({"model_max_length": 1e30})
        mr._clamp_tokenizer_max_length(p, 512)
        self.assertEqual(json.loads(p.read_text())["model_max_length"], 512)


def _fake_download_factory(onnx_rel: str, sentinel_value, *, drop: tuple[str, ...] = ()):
    """Return a snapshot_download stub that materializes the staged files.

    Writes the ONNX graph plus every file in ``_REQUIRED_STAGE_FILES`` so the
    staged bundle is COMPLETE (the validation in `_stage_model`/`_staged_ok`
    requires the full set). ``drop`` omits the named required file(s) to
    simulate a partial/interrupted snapshot."""
    def _fake(repo, **kw):
        d = Path(kw["local_dir"])
        (d / onnx_rel).parent.mkdir(parents=True, exist_ok=True)
        (d / onnx_rel).write_bytes(b"\x00")
        for name in mr._REQUIRED_STAGE_FILES:
            if name in drop:
                continue
            if name == "tokenizer_config.json":
                (d / name).write_text(
                    json.dumps({"model_max_length": sentinel_value}), encoding="utf-8")
            else:
                (d / name).write_text("{}", encoding="utf-8")
        return str(d)
    return _fake


class StageModelTests(unittest.TestCase):
    def test_stage_uses_shared_models_home(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            model_root = Path(td) / 'shared-models'
            expected = model_root / 'staged' / GTE.replace('/', '--')
            with mock.patch.dict(
                'os.environ', {'DAECORE_MODELS_HOME': str(model_root)}, clear=False,
            ):
                self.assertEqual(mr._staged_dir(spec.model_id), expected.resolve())

    def test_read_only_model_home_refuses_incomplete_bundle(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td)):
                with mock.patch.dict(
                    'os.environ', {'DAECORE_MODELS_READ_ONLY': '1'}, clear=False,
                ):
                    with mock.patch(
                        'huggingface_hub.snapshot_download',
                    ) as download:
                        with self.assertRaisesRegex(RuntimeError, 'read-only model home'):
                            mr._stage_model(spec)
                    download.assert_not_called()

    def test_stage_downloads_clamps_and_writes_sentinel(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(spec.onnx_file, 10 ** 30)
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake) as dl:
                    dest = mr._stage_model(spec)
                    dl.assert_called_once()
                self.assertTrue((dest / spec.onnx_file).is_file())
                tc = json.loads((dest / "tokenizer_config.json").read_text())
                self.assertEqual(tc["model_max_length"], spec.max_seq_len)
                self.assertEqual(
                    (dest / mr._STAGE_SENTINEL).read_text().strip(),
                    str(spec.max_seq_len),
                )

                # Idempotent: a complete staged dir with the matching cap is
                # reused without re-downloading (a re-download would restore the
                # unclamped tokenizer config).
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake) as dl2:
                    dest2 = mr._stage_model(spec)
                    dl2.assert_not_called()
                self.assertEqual(dest, dest2)

    def test_stage_restages_when_sentinel_cap_differs(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(spec.onnx_file, 10 ** 30)
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake):
                    dest = mr._stage_model(spec)
                # Simulate a stale sentinel from a different cap.
                (dest / mr._STAGE_SENTINEL).write_text("999", encoding="utf-8")
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake) as dl:
                    mr._stage_model(spec)
                    dl.assert_called_once()  # re-download because cap changed

    def test_stage_rejects_incomplete_snapshot(self):
        # A snapshot missing a required tokenizer/config file must NOT be marked
        # ready — the sentinel is the only signal _staged_ok trusts, so an
        # unguarded write would cache an unusable bundle permanently.
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(
                    spec.onnx_file, 10 ** 30, drop=("tokenizer.json",),
                )
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake):
                    with self.assertRaises(RuntimeError):
                        mr._stage_model(spec)
                dest = mr._staged_dir(spec.model_id)
                # No sentinel → not trusted; a retry re-downloads instead of
                # serving the partial bundle forever.
                self.assertFalse((dest / mr._STAGE_SENTINEL).is_file())
                self.assertFalse(mr._staged_ok(dest, spec))

    def test_staged_ok_requires_every_file_not_just_sentinel(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            (dest / spec.onnx_file).parent.mkdir(parents=True, exist_ok=True)
            (dest / spec.onnx_file).write_bytes(b"\x00")
            (dest / mr._STAGE_SENTINEL).write_text(
                str(spec.max_seq_len), encoding="utf-8")
            # Every required file EXCEPT tokenizer.json present, sentinel valid.
            for name in mr._REQUIRED_STAGE_FILES:
                if name == "tokenizer.json":
                    continue
                (dest / name).write_text("{}", encoding="utf-8")
            self.assertFalse(
                mr._staged_ok(dest, spec),
                "sentinel + onnx is not enough — a missing tokenizer file must "
                "fail the completeness check",
            )
            (dest / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertTrue(mr._staged_ok(dest, spec))


class RegisterRoutingTests(unittest.TestCase):
    def test_daecore_prefixed_returns_none(self):
        # daecore/ ids are served by LoraOnnxEmbedder, never staged here.
        self.assertIsNone(mr.register_embed_model("daecore/bge-base-lora"))

    def test_native_id_without_spec_returns_none(self):
        # No spec → assumed fastembed-native; fastembed resolves it itself.
        self.assertIsNone(mr.register_embed_model("BAAI/bge-base-en-v1.5"))

    def test_spec_model_registers_and_returns_staged_path(self):
        with mock.patch.object(mr, "_register_custom") as reg, \
             mock.patch.object(mr, "_stage_model", return_value=Path("X")) as stg:
            out = mr.register_embed_model(GTE)
            reg.assert_called_once()
            stg.assert_called_once()
            self.assertEqual(out, str(Path("X")))


class RegisterCustomTests(unittest.TestCase):
    def test_add_custom_model_called_when_not_yet_known(self):
        import fastembed
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with mock.patch.object(fastembed.TextEmbedding, "list_supported_models", return_value=[]), \
             mock.patch.object(fastembed.TextEmbedding, "add_custom_model") as add:
            mr._register_custom(spec)
            add.assert_called_once()
            kwargs = add.call_args.kwargs
            self.assertEqual(kwargs["model"], GTE)
            self.assertEqual(kwargs["dim"], 768)
            self.assertEqual(kwargs["model_file"], "onnx/model_int8.onnx")

    def test_add_custom_model_skipped_when_already_registered(self):
        import fastembed
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with mock.patch.object(fastembed.TextEmbedding, "list_supported_models",
                               return_value=[{"model": GTE}]), \
             mock.patch.object(fastembed.TextEmbedding, "add_custom_model") as add:
            mr._register_custom(spec)
            add.assert_not_called()


class WarmEmbedderWiringTests(unittest.TestCase):
    """warm_embedder must thread the registry's specific_model_path into
    fastembed (composition seam, not just the registry unit)."""

    def _run(self, model_id, staged):
        from daecore.inference import warm
        captured = {}

        class FakeTE:
            def __init__(self, mid, **kw):
                captured["model"] = mid
                captured["kwargs"] = kw

        with mock.patch.object(mr, "register_embed_model", return_value=staged), \
             mock.patch("fastembed.TextEmbedding", FakeTE):
            warm.warm_embedder(model_id)
        return captured

    def test_specific_model_path_passed_for_staged_model(self):
        cap = self._run(GTE, "/staged/gte")
        self.assertEqual(cap["model"], GTE)
        self.assertEqual(cap["kwargs"].get("specific_model_path"), "/staged/gte")

    def test_no_specific_path_for_native_model(self):
        cap = self._run("BAAI/bge-base-en-v1.5", None)
        self.assertEqual(cap["kwargs"], {})

    def test_daecore_prefixed_skips_fastembed(self):
        # daecore/ ids must route to LoraOnnxEmbedder, never fastembed.
        from daecore.inference import warm
        with mock.patch("fastembed.TextEmbedding") as te, \
             mock.patch("daecore.inference.lora_embedder.LoraOnnxEmbedder") as lora:
            warm.warm_embedder("daecore/bge-base-lora")
            te.assert_not_called()
            lora.assert_called_once()


if __name__ == "__main__":
    unittest.main()
