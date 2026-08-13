"""Embedder registry — spec consistency, tokenizer clamp, staging, routing."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference import model_registry as mr  # noqa: E402

GTE = "Alibaba-NLP/gte-modernbert-base"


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


def _write_legacy_bundle(dest: Path, spec: mr.EmbedModelSpec) -> None:
    files = (spec.onnx_file, *mr._REQUIRED_STAGE_FILES)
    for relative in files:
        path = dest / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative == "tokenizer_config.json":
            path.write_text(
                json.dumps({"model_max_length": spec.max_seq_len}),
                encoding="utf-8",
            )
        elif relative == spec.onnx_file:
            path.write_bytes(b"\x00")
        else:
            path.write_text("{}", encoding="utf-8")
        metadata = (
            dest
            / ".cache"
            / "huggingface"
            / "download"
            / Path(f"{relative}.metadata")
        )
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(f"{spec.revision}\nobject-id\n0\n", encoding="utf-8")
    (dest / mr._STAGE_SENTINEL).write_text(
        str(spec.max_seq_len),
        encoding="utf-8",
    )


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

    def test_read_only_model_home_accepts_proven_legacy_bundle(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            with mock.patch.object(mr, "models_home", return_value=root):
                dest = mr._staged_dir(spec.model_id)
                _write_legacy_bundle(dest, spec)
                with mock.patch.dict(
                    "os.environ", {"DAECORE_MODELS_READ_ONLY": "1"}, clear=False,
                ), mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ), mock.patch(
                    "huggingface_hub.snapshot_download",
                ) as download:
                    resolved = mr._stage_model(spec)

                self.assertEqual(resolved, dest)
                self.assertEqual(
                    (dest / mr._STAGE_SENTINEL).read_text(encoding="utf-8"),
                    str(spec.max_seq_len),
                )
                download.assert_not_called()

    def test_writable_legacy_bundle_upgrades_marker_without_download(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            with mock.patch.object(mr, "models_home", return_value=root):
                dest = mr._staged_dir(spec.model_id)
                _write_legacy_bundle(dest, spec)
                with mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ), mock.patch(
                    "huggingface_hub.snapshot_download",
                ) as download:
                    resolved = mr._stage_model(spec)

                self.assertEqual(resolved, dest)
                self.assertEqual(
                    json.loads((dest / mr._STAGE_SENTINEL).read_text()),
                    mr._embed_stage_identity(spec),
                )
                download.assert_not_called()

    def test_read_only_legacy_bundle_rejects_wrong_hf_revision(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "models"
            with mock.patch.object(mr, "models_home", return_value=root):
                dest = mr._staged_dir(spec.model_id)
                _write_legacy_bundle(dest, spec)
                metadata = (
                    dest
                    / ".cache"
                    / "huggingface"
                    / "download"
                    / Path(f"{spec.onnx_file}.metadata")
                )
                metadata.write_text("wrong-revision\nobject-id\n0\n", encoding="utf-8")
                with mock.patch.dict(
                    "os.environ", {"DAECORE_MODELS_READ_ONLY": "1"}, clear=False,
                ), mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ), mock.patch(
                    "huggingface_hub.snapshot_download",
                ) as download:
                    with self.assertRaisesRegex(RuntimeError, "read-only model home"):
                        mr._stage_model(spec)

                download.assert_not_called()

    def test_stage_downloads_clamps_and_writes_sentinel(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(spec.onnx_file, 10 ** 30)
                with mock.patch(
                    "huggingface_hub.snapshot_download", side_effect=fake,
                ) as dl, mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
                    dest = mr._stage_model(spec)
                    dl.assert_called_once()
                self.assertTrue((dest / spec.onnx_file).is_file())
                tc = json.loads((dest / "tokenizer_config.json").read_text())
                self.assertEqual(tc["model_max_length"], spec.max_seq_len)
                self.assertEqual(
                    json.loads((dest / mr._STAGE_SENTINEL).read_text()),
                    mr._embed_stage_identity(spec),
                )
                self.assertEqual(dl.call_args.kwargs["revision"], spec.revision)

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
                with mock.patch(
                    "huggingface_hub.snapshot_download", side_effect=fake,
                ), mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
                    dest = mr._stage_model(spec)
                # Simulate a stale sentinel from a different cap.
                stale = {**mr._embed_stage_identity(spec), "max_seq_len": 999}
                (dest / mr._STAGE_SENTINEL).write_text(
                    json.dumps(stale), encoding="utf-8"
                )
                with mock.patch(
                    "huggingface_hub.snapshot_download", side_effect=fake,
                ) as dl, mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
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
                json.dumps(mr._embed_stage_identity(spec)), encoding="utf-8")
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


class StagingConcurrencyTests(unittest.TestCase):
    """A caller on a deadline must be told "staging", never parked behind it.

    An un-warmed daemon stages ~150 MB on its warmup thread. A tool call that
    queued on the staging lock spent the whole download inside the 30 s MCP
    deadline and timed out; the post-timeout watchdog then hard-exited the
    daemon mid-download.
    """

    def test_probe_reports_a_held_stage_lock_without_waiting(self):
        self.assertFalse(mr.staging_in_progress())
        mr._STAGE_LOCK.acquire()
        try:
            self.assertTrue(mr.staging_in_progress())
        finally:
            mr._STAGE_LOCK.release()
        # The probe gives the lock straight back, so it never becomes the
        # blocking it exists to detect.
        self.assertFalse(mr.staging_in_progress())

    def test_wait_false_refuses_instead_of_queueing(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                mr._STAGE_LOCK.acquire()  # stand in for the warmup thread's stage
                try:
                    with mock.patch("huggingface_hub.snapshot_download") as dl:
                        with self.assertRaises(mr.ModelStagingInProgress):
                            mr._stage_model(spec, wait=False)
                    dl.assert_not_called()
                finally:
                    mr._STAGE_LOCK.release()

    def test_register_embed_model_propagates_the_refusal(self):
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                mr._STAGE_LOCK.acquire()
                try:
                    with self.assertRaises(mr.ModelStagingInProgress):
                        mr.register_embed_model(spec.model_id, wait=False)
                finally:
                    mr._STAGE_LOCK.release()

    def test_default_still_waits_for_the_bundle(self):
        # Build/CLI paths exist to PRODUCE the bundle; they must keep blocking.
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(spec.onnx_file, 10 ** 30)
                with mock.patch(
                    "huggingface_hub.snapshot_download", side_effect=fake,
                ), mock.patch.object(
                    mr,
                    "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
                    dest = mr._stage_model(spec)  # no wait= -> blocking default
                self.assertTrue((dest / mr._STAGE_SENTINEL).is_file())

    def test_lock_is_released_when_staging_raises(self):
        # A checksum/completeness refusal raises OUT of the critical section.
        # Leaking the lock there would make every later caller report a stage
        # that is not running — a permanent, self-inflicted refusal.
        spec = mr.EMBED_MODEL_SPECS[GTE]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mr, "models_home", return_value=Path(td) / "models"):
                fake = _fake_download_factory(
                    spec.onnx_file, 10 ** 30, drop=("tokenizer.json",),
                )
                with mock.patch("huggingface_hub.snapshot_download", side_effect=fake):
                    with self.assertRaises(RuntimeError):
                        mr._stage_model(spec)
        self.assertFalse(mr.staging_in_progress())


class _FakeTTY:
    def isatty(self):
        return True


class _FakePipe:
    def isatty(self):
        return False


class StagingProgressTests(unittest.TestCase):
    """Progress belongs to an operator watching a terminal — and only there."""

    def setUp(self):
        self._saved_server_context = mr._SERVER_CONTEXT
        mr._SERVER_CONTEXT = False
        self.addCleanup(self._restore)

    def _restore(self):
        mr._SERVER_CONTEXT = self._saved_server_context

    def _quiet(self, stream, env=None):
        """Run _quiet_hf_download against `stream`; return (env, enabled?)."""
        base = {
            k: v for k, v in os.environ.items()
            if not k.startswith("HF_HUB_DISABLE_")
        }
        base.update(env or {})
        with mock.patch.dict("os.environ", base, clear=True), \
                mock.patch.object(sys, "stderr", stream), \
                mock.patch(
                    "huggingface_hub.utils.enable_progress_bars",
                ) as enable, \
                mock.patch(
                    "huggingface_hub.utils.disable_progress_bars",
                ) as disable:
            mr._quiet_hf_download()
            return dict(os.environ), enable.called, disable.called

    def test_tty_outside_a_server_shows_progress(self):
        env, enabled, disabled = self._quiet(_FakeTTY())
        self.assertNotIn("HF_HUB_DISABLE_PROGRESS_BARS", env)
        self.assertTrue(enabled)   # undo any sticky disable from an earlier stage
        self.assertFalse(disabled)
        # Telemetry / symlink chatter stays suppressed either way.
        self.assertEqual(env.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        self.assertEqual(env.get("HF_HUB_DISABLE_SYMLINKS_WARNING"), "1")

    def test_server_context_suppresses_progress_even_on_a_tty(self):
        mr.suppress_staging_progress()
        env, enabled, disabled = self._quiet(_FakeTTY())
        self.assertEqual(env.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")
        self.assertTrue(disabled)
        self.assertFalse(enabled)

    def test_redirected_stream_suppresses_progress(self):
        env, enabled, disabled = self._quiet(_FakePipe())
        self.assertEqual(env.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")
        self.assertTrue(disabled)
        self.assertFalse(enabled)

    def test_progress_run_suspends_an_active_cli_rail(self):
        # A progress bar is a direct third-party write to the same terminal;
        # without suspending, the rail repaints over it and leaves stale rows.
        with mock.patch.object(sys, "stderr", _FakeTTY()):
            guard = mr._staging_output_guard()
        self.assertIsNotNone(getattr(guard, "__enter__", None))
        self.assertNotIsInstance(guard, contextlib.nullcontext)

    def test_suppressed_run_leaves_the_renderer_alone(self):
        mr.suppress_staging_progress()
        with mock.patch.object(sys, "stderr", _FakeTTY()):
            self.assertIsInstance(mr._staging_output_guard(), contextlib.nullcontext)

    def test_explicit_operator_opt_out_outranks_the_terminal(self):
        env, enabled, _disabled = self._quiet(
            _FakeTTY(), env={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        self.assertEqual(env.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")
        self.assertFalse(enabled)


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


class ProviderFilterTests(unittest.TestCase):
    """`filter_embed_providers` — the registered graph's provider exclusions."""

    def test_registered_int8_graph_drops_cuda_keeps_cpu(self):
        filtered = mr.filter_embed_providers(
            GTE, ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(filtered, ["CPUExecutionProvider"])

    def test_registered_graph_keeps_directml(self):
        filtered = mr.filter_embed_providers(
            GTE, ["DmlExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertEqual(
            filtered, ["DmlExecutionProvider", "CPUExecutionProvider"],
        )

    def test_unknown_model_passes_through_unchanged(self):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.assertEqual(
            mr.filter_embed_providers("BAAI/bge-small-en-v1.5", providers),
            providers,
        )

    def test_filtering_never_returns_empty(self):
        # Every provider excluded -> CPU floor, never an empty list (an
        # empty providers list would make ORT pick its own default).
        self.assertEqual(
            mr.filter_embed_providers(GTE, ["CUDAExecutionProvider"]),
            ["CPUExecutionProvider"],
        )

    def test_gte_spec_declares_cuda_exclusion(self):
        # The int8 QDQ graph has no CUDA kernels: ONNX Runtime partitions it
        # into hundreds of CPU<->GPU fragments and one full-batch boundary
        # tensor can exhaust the CUDA arena (observed fatal on 8 GB). This
        # pin keeps the exclusion from being dropped without a measurement.
        spec = mr.get_embed_spec(GTE)
        self.assertIn("CUDAExecutionProvider", spec.unsupported_providers)

    def test_staged_path_none_for_unknown_model(self):
        self.assertIsNone(mr.staged_embed_onnx_path("no/such-model"))

    def test_staged_path_none_when_bundle_not_staged(self):
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(
                mr, "models_home", return_value=Path(home),
            ):
                self.assertIsNone(mr.staged_embed_onnx_path(GTE))


if __name__ == "__main__":
    unittest.main()
