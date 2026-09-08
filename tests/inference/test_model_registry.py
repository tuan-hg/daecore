"""Embedder registry — spec consistency, tokenizer clamp, staging, routing.

Staging runs through the shared managed-artifact layer with
``hf_hub_download`` monkeypatched to drop fixture bytes into the engine's
staging directory. The fixture spec's artifact digests are computed from the
fixture bytes (including the post-clamp installed identity), so verification
passes or fails exactly as registered.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference.model import assets as ma  # noqa: E402
from daecore.inference.model import registry as mr  # noqa: E402

GTE = "Alibaba-NLP/gte-modernbert-base"

_RAW_TC = json.dumps({"model_max_length": 10 ** 30, "pad_token": "[PAD]"}).encode("utf-8")


def _clamped_tc(cap: int) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "tokenizer_config.json"
        path.write_bytes(_RAW_TC)
        mr._clamp_tokenizer_max_length(path, cap)
        return path.read_bytes()


def _fixture_spec(*, max_seq_len: int = 512) -> tuple[mr.EmbedModelSpec, dict[str, bytes]]:
    """A small registered spec whose manifest matches its fixture bytes."""
    contents = {
        "onnx/model_int8.onnx": b"tiny-int8-graph",
        "config.json": b"{}",
        "tokenizer.json": b'{"model": {}}',
        "tokenizer_config.json": _RAW_TC,
        "special_tokens_map.json": b"{}",
    }
    clamped = _clamped_tc(max_seq_len)

    def artifact(source: str) -> ma.ArtifactFile:
        raw = contents[source]
        if source == "tokenizer_config.json":
            return ma.ArtifactFile(
                source, source,
                hashlib.sha256(raw).hexdigest(), len(raw),
                installed_sha256=hashlib.sha256(clamped).hexdigest(),
                installed_bytes=len(clamped),
            )
        return ma.ArtifactFile(source, source, hashlib.sha256(raw).hexdigest(), len(raw))

    spec = mr.EmbedModelSpec(
        model_id=GTE,
        dim=768,
        hf_repo="example/embedder",
        onnx_file="onnx/model_int8.onnx",
        revision="e" * 40,
        content_tokenizer_sha256="f" * 64,
        artifacts=tuple(artifact(name) for name in contents),
        max_seq_len=max_seq_len,
    )
    return spec, contents


def _fake_download(contents: dict[str, bytes], *, calls: list[str] | None = None):
    def download(repo_id, filename, *, revision=None, local_dir=None, **_kw):
        if calls is not None:
            calls.append(filename)
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[filename])
        return str(target)

    return download


class _ModelHome:
    """Context: isolated DAECORE_HOME so bundle dirs land in a temp root."""

    def __enter__(self):
        self._td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._patch = mock.patch.dict(
            "os.environ",
            {"DAECORE_HOME": self._td.name},
            clear=False,
        )
        self._patch.start()
        os.environ.pop("DAECORE_MODELS_HOME", None)
        os.environ.pop("DAECORE_MODELS_READ_ONLY", None)
        return Path(self._td.name)

    def __exit__(self, *exc):
        self._patch.stop()
        self._td.cleanup()
        return False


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

    def test_pinned_installed_identity_tracks_the_clamp_budget(self):
        # The production spec's installed tokenizer_config identity is a
        # digest of the clamp's output under _PINNED_TOKENIZER_CLAMP. The
        # clamp cap is DENSE_SEQUENCE_BUDGET, so changing the budget stales
        # the pin and staging would hard-fail for every user. This trips
        # loudly instead: re-download the pinned revision's
        # tokenizer_config.json, re-clamp, re-hash, and update the pinned
        # installed identity together with the constant.
        from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET

        spec = mr.EMBED_MODEL_SPECS[GTE]
        self.assertEqual(spec.max_seq_len, DENSE_SEQUENCE_BUDGET)
        self.assertEqual(DENSE_SEQUENCE_BUDGET, mr._PINNED_TOKENIZER_CLAMP)


class StageModelTests(unittest.TestCase):
    def test_bundle_dir_lives_in_the_shared_managed_cache(self):
        spec, _ = _fixture_spec()
        with _ModelHome() as home:
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                resolved = mr.embed_bundle(GTE)
            self.assertIsNotNone(resolved)
            expected_root = home.resolve() / "models" / "managed"
            self.assertEqual(resolved.dir().parents[1], expected_root)
            self.assertEqual(resolved.dir().parent.name, GTE.replace("/", "--"))
            # The explicit model-home override relocates the whole cache.
            override = home / "shared-models"
            with mock.patch.dict(
                "os.environ", {"DAECORE_MODELS_HOME": str(override)}, clear=False,
            ), mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                relocated = mr.embed_bundle(GTE).dir()
            self.assertEqual(relocated.parents[1], override.resolve() / "managed")

    def test_read_only_model_home_refuses_missing_bundle_before_network(self):
        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(
                "os.environ", {"DAECORE_MODELS_READ_ONLY": "1"}, clear=False,
            ), mock.patch("huggingface_hub.hf_hub_download") as download:
                with self.assertRaisesRegex(RuntimeError, "read-only model home"):
                    mr._stage_model(spec)
                download.assert_not_called()

    def test_stage_downloads_clamps_verifies_and_writes_sentinel(self):
        spec, contents = _fixture_spec()
        calls: list[str] = []
        with _ModelHome():
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(contents, calls=calls),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint",
                return_value=spec.content_tokenizer_sha256,
            ):
                dest = mr._stage_model(spec)
                # config.json and special_tokens_map.json are identical in
                # this fixture; the second path is hard-linked from the
                # content-addressed pool instead of downloaded again.
                self.assertEqual(
                    sorted(calls),
                    sorted(set(contents) - {'special_tokens_map.json'}),
                )
                self.assertTrue((dest / 'special_tokens_map.json').is_file())
                self.assertTrue((dest / spec.onnx_file).is_file())
                tc = json.loads((dest / "tokenizer_config.json").read_text())
                self.assertEqual(tc["model_max_length"], spec.max_seq_len)
                self.assertTrue((dest / ma.BUNDLE_SENTINEL).is_file())

                # Idempotent: a verified staged dir is reused without any
                # re-download (a re-download would restore the unclamped
                # tokenizer config).
                calls.clear()
                dest2 = mr._stage_model(spec)
                self.assertEqual(calls, [])
                self.assertEqual(dest, dest2)

    def test_wrong_content_tokenizer_identity_blocks_the_sentinel(self):
        spec, contents = _fixture_spec()
        with _ModelHome():
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(contents),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint", return_value="0" * 64,
            ):
                with self.assertRaisesRegex(RuntimeError, "content tokenizer"):
                    mr._stage_model(spec)
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                self.assertIsNone(mr.staged_embed_onnx_path(GTE))

    def test_changed_registered_geometry_stages_beside_the_old_bundle(self):
        # A max_seq_len change flows into the clamped installed identity, so
        # the manifest — and therefore the bundle directory — changes. The
        # previous bundle stays untouched beside it for rollback.
        old_spec, old_contents = _fixture_spec(max_seq_len=512)
        new_spec, new_contents = _fixture_spec(max_seq_len=1024)
        with _ModelHome():
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(old_contents),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint",
                return_value=old_spec.content_tokenizer_sha256,
            ):
                old_dest = mr._stage_model(old_spec)
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(new_contents),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint",
                return_value=new_spec.content_tokenizer_sha256,
            ):
                new_dest = mr._stage_model(new_spec)
            self.assertNotEqual(old_dest, new_dest)
            self.assertTrue((old_dest / ma.BUNDLE_SENTINEL).is_file())
            self.assertTrue((new_dest / ma.BUNDLE_SENTINEL).is_file())

    def test_staged_embed_onnx_path_requires_full_verification(self):
        spec, contents = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                self.assertIsNone(mr.staged_embed_onnx_path(GTE))
                with mock.patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=_fake_download(contents),
                ), mock.patch.object(
                    mr, "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
                    dest = mr._stage_model(spec)
                resolved = mr.staged_embed_onnx_path(GTE)
                self.assertEqual(resolved, dest / spec.onnx_file)
                # Same-sized corruption after readiness: exact verification
                # (not the sentinel, not timestamps) is what gates serving.
                graph = dest / spec.onnx_file
                graph.write_bytes(b"tiny-int8-grapX")
                ma._VERIFIED_MEMO.clear()
                self.assertIsNone(mr.staged_embed_onnx_path(GTE))


class StagingConcurrencyTests(unittest.TestCase):
    """A caller on a deadline must be told "staging", never parked behind it.

    An un-warmed daemon stages ~150 MB on its warmup thread. A tool call that
    queued on the staging lock spent the whole download inside the 30 s MCP
    deadline and timed out; the post-timeout watchdog then hard-exited the
    daemon mid-download.
    """

    def _hold_bundle_lock(self, dest):
        holder = threading.Event()
        release = threading.Event()

        def hold():
            # A real stager creates the staging sibling right after taking
            # the lock; the probe short-circuits to "not staging" without it.
            with ma.model_stage_lock(dest):
                ma.bundle_staging_dir(dest).mkdir(parents=True, exist_ok=True)
                holder.set()
                release.wait(10)

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        self.assertTrue(holder.wait(10))
        return release, thread

    def test_probe_reports_a_held_stage_lock_without_waiting(self):
        from daecore.inference.model.status import models_staging_in_progress

        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                self.assertFalse(models_staging_in_progress())
                dest = mr.embed_bundle(GTE).dir()
                release, thread = self._hold_bundle_lock(dest)
                try:
                    self.assertTrue(models_staging_in_progress())
                finally:
                    release.set()
                    thread.join(timeout=10)
                # The probe gives the lock straight back, so it never becomes
                # the blocking it exists to detect.
                self.assertFalse(models_staging_in_progress())

    def test_wait_false_refuses_instead_of_queueing(self):
        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                dest = mr.embed_bundle(GTE).dir()
                release, thread = self._hold_bundle_lock(dest)
                try:
                    with mock.patch("huggingface_hub.hf_hub_download") as dl:
                        with self.assertRaises(mr.ModelStagingInProgress) as caught:
                            mr._stage_model(spec, wait=False)
                    dl.assert_not_called()
                    # The refusal keeps the lock layer's own diagnosis — the
                    # wait=True timeout names the lock file and stall hint,
                    # which must reach the operator, not only __cause__.
                    self.assertIn("already being staged", str(caught.exception))
                    with self.assertRaises(mr.ModelStagingInProgress):
                        with mock.patch.object(mr, "_register_custom"):
                            mr.register_embed_model(spec.model_id, wait=False)
                finally:
                    release.set()
                    thread.join(timeout=10)

    def test_default_still_waits_for_the_bundle(self):
        # Build/CLI paths exist to PRODUCE the bundle; they must keep blocking.
        spec, contents = _fixture_spec()
        with _ModelHome():
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(contents),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint",
                return_value=spec.content_tokenizer_sha256,
            ):
                dest = mr._stage_model(spec)  # no wait= -> blocking default
            self.assertTrue((dest / ma.BUNDLE_SENTINEL).is_file())

    def test_lock_is_released_when_staging_raises(self):
        # A checksum/completeness refusal raises OUT of the critical section.
        # Leaking the lock there would make every later caller report a stage
        # that is not running — a permanent, self-inflicted refusal.
        from daecore.inference.model.status import models_staging_in_progress

        spec, contents = _fixture_spec()
        tampered = dict(contents)
        tampered["tokenizer.json"] = b'{"model": "tampered"}'
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {GTE: spec}):
                with mock.patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=_fake_download(tampered),
                ):
                    with self.assertRaises(RuntimeError):
                        mr._stage_model(spec)
                self.assertFalse(models_staging_in_progress())


class _FakeTTY:
    def isatty(self):
        return True


class _FakePipe:
    def isatty(self):
        return False


class StagingProgressTests(unittest.TestCase):
    """Progress belongs to an operator watching a terminal — and only there.

    The posture helpers moved into the shared managed layer with the staging
    engine; the behaviors they pin are unchanged.
    """

    def setUp(self):
        self._saved_server_context = ma._SERVER_CONTEXT
        ma._SERVER_CONTEXT = False
        self.addCleanup(self._restore)

    def _restore(self):
        ma._SERVER_CONTEXT = self._saved_server_context

    def _quiet(self, stream, env=None):
        """Run quiet_hub_download against `stream`; return (env, enabled?)."""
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
            ma.quiet_hub_download()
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
        ma.suppress_staging_progress()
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
            guard = ma._staging_output_guard()
        self.assertIsNotNone(getattr(guard, "__enter__", None))
        self.assertNotIsInstance(guard, contextlib.nullcontext)

    def test_suppressed_run_leaves_the_renderer_alone(self):
        ma.suppress_staging_progress()
        with mock.patch.object(sys, "stderr", _FakeTTY()):
            self.assertIsInstance(ma._staging_output_guard(), contextlib.nullcontext)

    def test_explicit_operator_opt_out_outranks_the_terminal(self):
        env, enabled, _disabled = self._quiet(
            _FakeTTY(), env={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        self.assertEqual(env.get("HF_HUB_DISABLE_PROGRESS_BARS"), "1")
        self.assertFalse(enabled)


class RegisterRoutingTests(unittest.TestCase):
    def test_any_non_release_model_is_refused(self):
        for model_id in ("daecore/bge-base-lora", "BAAI/bge-base-en-v1.5"):
            with self.assertRaisesRegex(ValueError, 'not registered'):
                mr.register_embed_model(model_id)

    def test_spec_model_registers_and_returns_staged_path(self):
        with mock.patch.object(mr, "_register_custom") as reg, \
             mock.patch.object(mr, "_stage_model", return_value=Path("X")) as stg, \
            mock.patch("daecore.inference.model.cache.record_runtime_bundle") as own:
            out = mr.register_embed_model(GTE)
            self.assertEqual((out, reg.call_count, stg.call_count), (str(Path("X")), 1, 1))
            own.assert_called_once_with(mr.embed_bundle(GTE), wait=True)

    def test_serving_open_never_stages_or_records_ownership(self):
        bundle = mock.Mock()
        bundle.dir.return_value = Path("X")
        with mock.patch.object(mr, "embed_bundle", return_value=bundle), \
             mock.patch.object(mr, "bundle_ready", return_value=True), \
             mock.patch.object(mr, "_register_custom") as register, \
             mock.patch.object(mr, "_stage_model") as stage, \
             mock.patch("daecore.inference.model.cache.record_runtime_bundle") as own:
            out = mr.open_registered_embed_model(GTE)

        self.assertEqual(out, str(Path("X")))
        register.assert_called_once_with(mr.get_embed_spec(GTE))
        stage.assert_not_called()
        own.assert_not_called()

    def test_serving_open_refuses_an_incomplete_bundle(self):
        bundle = mock.Mock()
        bundle.dir.return_value = Path("X")
        with mock.patch.object(mr, "embed_bundle", return_value=bundle), \
             mock.patch.object(mr, "bundle_ready", return_value=False), \
             mock.patch.object(mr, "_register_custom") as register:
            with self.assertRaisesRegex(FileNotFoundError, "missing or incomplete"):
                mr.open_registered_embed_model(GTE)
        register.assert_not_called()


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


class PrepareEmbedderWiringTests(unittest.TestCase):
    """prepare_embedder threads registry paths into the serving constructor."""

    def _run(self, model_id, staged):
        from daecore.inference.model import prepare
        captured = {}

        class FakeTE:
            def __init__(self, mid, **kw):
                captured["model"] = mid.model_id
                captured["kwargs"] = kw
                self.embed = lambda _texts: iter(([0.0] * 768,))

        with mock.patch.object(mr, "register_embed_model", return_value=staged), \
             mock.patch("daecore.inference.embedding.ManagedTextEmbedding", FakeTE):
            prepare.prepare_embedder(model_id)
        return captured

    def test_specific_model_path_passed_for_staged_model(self):
        cap = self._run(GTE, "/staged/gte")
        self.assertEqual(cap["model"], GTE)
        self.assertEqual(cap["kwargs"].get("specific_model_path"), "/staged/gte")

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
        with _ModelHome():
            self.assertIsNone(mr.staged_embed_onnx_path(GTE))


if __name__ == "__main__":
    unittest.main()
