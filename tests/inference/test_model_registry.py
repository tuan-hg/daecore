"""Embedder registry — spec consistency, exact staging, and routing.

Staging runs through the shared managed-artifact layer with
``hf_hub_download`` monkeypatched to drop fixture bytes into the engine's
staging directory. The fixture spec's artifact digests are computed from the
fixture bytes (including the tokenizer identity), so verification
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
from pathlib import Path
from unittest import mock

import pytest

from daecore.inference.model import assets as ma
from daecore.inference.model import registry as mr

MODEL = "daecore/embeddinggemma-300m-memory-ft-v2"

_RAW_TC = json.dumps({"model_max_length": 512, "pad_token": "[PAD]"}).encode("utf-8")


def _fixture_spec(*, max_seq_len: int = 512) -> tuple[mr.EmbedModelSpec, dict[str, bytes]]:
    """A small registered spec whose manifest matches its fixture bytes."""
    contents = {
        "model.onnx": b"tiny-graph",
        "config.json": b"{}",
        "tokenizer.json": b'{"model": {}}',
        "tokenizer_config.json": json.dumps({"model_max_length": max_seq_len, "pad_token": "[PAD]"}).encode(),
        "special_tokens_map.json": b"{}",
    }

    def artifact(source: str) -> ma.ArtifactFile:
        raw = contents[source]
        return ma.ArtifactFile(source, source, hashlib.sha256(raw).hexdigest(), len(raw))

    spec = mr.EmbedModelSpec(
        model_id=MODEL,
        dim=768,
        hf_repo="example/embedder",
        onnx_file="model.onnx",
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


class StageModelTests:
    def test_bundle_dir_lives_in_the_shared_managed_cache(self):
        spec, _ = _fixture_spec()
        with _ModelHome() as home:
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                resolved = mr.embed_bundle(MODEL)
            assert resolved is not None
            expected_root = home.resolve() / "models" / "managed"
            assert resolved.dir().parents[1] == expected_root
            assert resolved.dir().parent.name == MODEL.replace("/", "--")
            # The explicit model-home override relocates the whole cache.
            override = home / "shared-models"
            with mock.patch.dict(
                "os.environ", {"DAECORE_MODELS_HOME": str(override)}, clear=False,
            ), mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                relocated = mr.embed_bundle(MODEL).dir()
            assert relocated.parents[1] == override.resolve() / "managed"

    def test_read_only_model_home_refuses_missing_bundle_before_network(self):
        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(
                "os.environ", {"DAECORE_MODELS_READ_ONLY": "1"}, clear=False,
            ), mock.patch("huggingface_hub.hf_hub_download") as download:
                with pytest.raises(RuntimeError, match="read-only model home"):
                    mr._stage_model(spec)
                download.assert_not_called()

    def test_stage_downloads_verifies_and_writes_sentinel(self):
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
                # this fixture; the second path is copied and verified from the
                # content-addressed pool instead of downloaded again.
                assert sorted(calls) == sorted(set(contents) - {'special_tokens_map.json'})
                assert (dest / 'special_tokens_map.json').is_file()
                assert (dest / spec.onnx_file).is_file()
                tc = json.loads((dest / "tokenizer_config.json").read_text())
                assert tc["model_max_length"] == spec.max_seq_len
                assert (dest / ma.BUNDLE_SENTINEL).is_file()

                # Idempotent: a verified staged dir is reused without any
                # re-download (a re-download would restore the unclamped
                # tokenizer config).
                calls.clear()
                dest2 = mr._stage_model(spec)
                assert calls == []
                assert dest == dest2

    def test_wrong_content_tokenizer_identity_blocks_the_sentinel(self):
        spec, contents = _fixture_spec()
        with _ModelHome():
            with mock.patch(
                "huggingface_hub.hf_hub_download",
                side_effect=_fake_download(contents),
            ), mock.patch.object(
                mr, "content_tokenizer_fingerprint", return_value="0" * 64,
            ):
                with pytest.raises(RuntimeError, match="content tokenizer"):
                    mr._stage_model(spec)
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                assert mr.staged_embed_onnx_path(MODEL) is None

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
            assert old_dest != new_dest
            assert (old_dest / ma.BUNDLE_SENTINEL).is_file()
            assert (new_dest / ma.BUNDLE_SENTINEL).is_file()

    def test_staged_embed_onnx_path_requires_full_verification(self):
        spec, contents = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                assert mr.staged_embed_onnx_path(MODEL) is None
                with mock.patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=_fake_download(contents),
                ), mock.patch.object(
                    mr, "content_tokenizer_fingerprint",
                    return_value=spec.content_tokenizer_sha256,
                ):
                    dest = mr._stage_model(spec)
                resolved = mr.staged_embed_onnx_path(MODEL)
                assert resolved == dest / spec.onnx_file
                # Same-sized corruption after readiness: exact verification
                # (not the sentinel, not timestamps) is what gates serving.
                graph = dest / spec.onnx_file
                graph.write_bytes(b"tiny-int8-grapX")
                ma._VERIFIED_MEMO.clear()
                assert mr.staged_embed_onnx_path(MODEL) is None


class StagingConcurrencyTests:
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
        assert holder.wait(10)
        return release, thread

    def test_probe_reports_a_held_stage_lock_without_waiting(self):
        from daecore.inference.model_status import models_staging_in_progress

        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                assert not models_staging_in_progress()
                dest = mr.embed_bundle(MODEL).dir()
                release, thread = self._hold_bundle_lock(dest)
                try:
                    assert models_staging_in_progress()
                finally:
                    release.set()
                    thread.join(timeout=10)
                # The probe gives the lock straight back, so it never becomes
                # the blocking it exists to detect.
                assert not models_staging_in_progress()

    def test_wait_false_refuses_instead_of_queueing(self):
        spec, _ = _fixture_spec()
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                dest = mr.embed_bundle(MODEL).dir()
                release, thread = self._hold_bundle_lock(dest)
                try:
                    with mock.patch("huggingface_hub.hf_hub_download") as dl:
                        with pytest.raises(mr.ModelStagingInProgress) as caught:
                            mr._stage_model(spec, wait=False)
                    dl.assert_not_called()
                    # The refusal keeps the lock layer's own diagnosis — the
                    # wait=True timeout names the lock file and stall hint,
                    # which must reach the operator, not only __cause__.
                    assert "already being staged" in str(caught.value)
                    with pytest.raises(mr.ModelStagingInProgress):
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
            assert (dest / ma.BUNDLE_SENTINEL).is_file()

    def test_lock_is_released_when_staging_raises(self):
        # A checksum/completeness refusal raises OUT of the critical section.
        # Leaking the lock there would make every later caller report a stage
        # that is not running — a permanent, self-inflicted refusal.
        from daecore.inference.model_status import models_staging_in_progress

        spec, contents = _fixture_spec()
        tampered = dict(contents)
        tampered["tokenizer.json"] = b'{"model": "tampered"}'
        with _ModelHome():
            with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
                with mock.patch(
                    "huggingface_hub.hf_hub_download",
                    side_effect=_fake_download(tampered),
                ):
                    with pytest.raises(RuntimeError):
                        mr._stage_model(spec)
                assert not models_staging_in_progress()


class _FakeTTY:
    def isatty(self):
        return True


class _FakePipe:
    def isatty(self):
        return False


class StagingProgressTests:
    """Progress belongs to an operator watching a terminal — and only there.

    The posture helpers moved into the shared managed layer with the staging
    engine; the behaviors they pin are unchanged.
    """

    @pytest.fixture(autouse=True)
    def _outside_the_server(self, monkeypatch):
        monkeypatch.setattr(ma, "_SERVER_CONTEXT", False)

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
        assert "HF_HUB_DISABLE_PROGRESS_BARS" not in env
        assert enabled   # undo any sticky disable from an earlier stage
        assert not disabled
        # Telemetry / symlink chatter stays suppressed either way.
        assert env.get("HF_HUB_DISABLE_TELEMETRY") == "1"
        assert env.get("HF_HUB_DISABLE_SYMLINKS_WARNING") == "1"

    def test_server_context_suppresses_progress_even_on_a_tty(self):
        ma.suppress_staging_progress()
        env, enabled, disabled = self._quiet(_FakeTTY())
        assert env.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
        assert disabled
        assert not enabled

    def test_redirected_stream_suppresses_progress(self):
        env, enabled, disabled = self._quiet(_FakePipe())
        assert env.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
        assert disabled
        assert not enabled

    def test_a_hub_that_cannot_import_fails_with_its_own_error(self, monkeypatch):
        """Quieting never hides a broken hub install: the same import would only fail
        again during the download, as an error that no longer names the cause."""
        monkeypatch.setitem(sys.modules, "huggingface_hub.utils", None)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_DISABLE_")}
        with mock.patch.dict("os.environ", clean, clear=True), mock.patch.object(sys, "stderr", _FakePipe()):
            with pytest.raises(ImportError, match="huggingface_hub.utils"):
                with ma.quiet_hub_progress():
                    pass
            with pytest.raises(ImportError, match="huggingface_hub.utils"):
                ma.quiet_hub_download()

    def test_a_hub_without_the_progress_switches_is_left_as_it_is(self, monkeypatch):
        import huggingface_hub.utils as hub_utils

        for name in ("enable_progress_bars", "disable_progress_bars"):
            monkeypatch.delattr(hub_utils, name)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("HF_HUB_DISABLE_")}
        with mock.patch.dict("os.environ", clean, clear=True), mock.patch.object(sys, "stderr", _FakePipe()):
            with ma.quiet_hub_progress():
                pass
            ma.quiet_hub_download()
            assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"

    @pytest.mark.parametrize("suppressed", [False, True])
    def test_download_suspends_the_rail_only_while_progress_is_visible(
        self, model_home, monkeypatch, suppressed,
    ):
        import importlib

        spec, contents = _fixture_spec()
        bundle = ma.ManagedBundle("progress", spec.hf_repo, spec.revision, spec.artifacts)
        events = []
        active = [False]

        @contextlib.contextmanager
        def suspend(*, stream):
            assert isinstance(stream, _FakeTTY)
            active[0] = True
            events.append("enter")
            try:
                yield
            finally:
                active[0] = False
                events.append("exit")

        download = _fake_download(contents)

        def observed_download(*args, **kwargs):
            assert active[0] is (not suppressed)
            events.append("download")
            return download(*args, **kwargs)

        monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
        # Staging reaches the renderer only through the hook it registers on load.
        monkeypatch.setattr(importlib.import_module("daecore.term.lifecycle"), "suspend_live_output", suspend)
        monkeypatch.setattr(sys, "stderr", _FakeTTY())
        monkeypatch.setattr("huggingface_hub.hf_hub_download", observed_download)
        if suppressed:
            ma.suppress_staging_progress()
        result = ma.stage_managed_bundle(bundle)
        assert (result / ma.BUNDLE_SENTINEL).is_file()
        assert "download" in events and not active[0]
        if suppressed:
            assert set(events) == {"download"}
        else:
            assert events[0] == "enter" and events[-1] == "exit"

    def test_explicit_operator_opt_out_outranks_the_terminal(self):
        env, enabled, _disabled = self._quiet(
            _FakeTTY(), env={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        assert env.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
        assert not enabled


class RegisterRoutingTests:
    def test_any_non_release_model_is_refused(self):
        for model_id in ("daecore/bge-base-lora", "BAAI/bge-base-en-v1.5"):
            with pytest.raises(ValueError, match='not registered'):
                mr.register_embed_model(model_id)

    def test_spec_model_registers_and_returns_staged_path(self):
        with mock.patch.object(mr, "_register_custom") as reg, \
             mock.patch.object(mr, "_stage_model", return_value=Path("X")) as stg, \
            mock.patch("daecore.inference.model.cache.record_runtime_bundle") as own:
            out = mr.register_embed_model(MODEL)
            assert (out, reg.call_count, stg.call_count) == (str(Path("X")), 1, 1)
            own.assert_called_once_with(mr.embed_bundle(MODEL), wait=True)


class RegisterCustomTests:
    def test_add_custom_model_called_when_not_yet_known(self):
        import fastembed
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        with mock.patch.object(fastembed.TextEmbedding, "list_supported_models", return_value=[]), \
             mock.patch.object(fastembed.TextEmbedding, "add_custom_model") as add:
            mr._register_custom(spec)
            add.assert_called_once()
            kwargs = add.call_args.kwargs
            assert kwargs["model"] == MODEL
            assert kwargs["dim"] == 768
            assert kwargs["model_file"] == "model.onnx"

    def test_add_custom_model_skipped_when_already_registered(self):
        import fastembed
        spec = mr.EMBED_MODEL_SPECS[MODEL]
        with mock.patch.object(fastembed.TextEmbedding, "list_supported_models",
                               return_value=[{"model": MODEL}]), \
             mock.patch.object(fastembed.TextEmbedding, "add_custom_model") as add:
            mr._register_custom(spec)
            add.assert_not_called()


class PrepareEmbedderWiringTests:
    """prepare_embedder threads registry paths into the serving constructor."""

    def _run(self, model_id, staged):
        from daecore.inference import model_preparation as prepare
        captured = {}

        class FakeTE:
            def __init__(self, mid, **kw):
                captured["model"] = mid.model_id
                captured["kwargs"] = kw
                self.embed = lambda _texts: iter(([0.0] * 768,))

        with mock.patch.object(mr, "register_embed_model", return_value=staged), \
             mock.patch("daecore.inference.roles.embedding.ManagedTextEmbedding", FakeTE):
            prepare.prepare_embedder(model_id)
        return captured

    def test_specific_model_path_passed_for_staged_model(self):
        cap = self._run(MODEL, "/staged/gte")
        assert cap["model"] == MODEL
        assert cap["kwargs"].get("specific_model_path") == "/staged/gte"

class ProviderFilterTests:
    """`filter_embed_providers` — the registered graph's provider exclusions."""

    def test_registered_graph_keeps_vulkan(self):
        filtered = mr.filter_embed_providers(
            MODEL, ["WebGpuExecutionProvider", "CPUExecutionProvider"],
        )
        assert filtered == ["WebGpuExecutionProvider", "CPUExecutionProvider"]

    def test_registered_graph_keeps_cuda(self):
        filtered = mr.filter_embed_providers(
            MODEL, ["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert filtered == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_unknown_model_passes_through_unchanged(self):
        providers = ["WebGpuExecutionProvider", "CPUExecutionProvider"]
        assert mr.filter_embed_providers("BAAI/bge-small-en-v1.5", providers) == providers

    def test_filtering_never_returns_empty(self):
        from dataclasses import replace

        # Every provider excluded -> CPU floor, never an empty list (an
        # empty providers list would make ORT pick its own default).
        spec = replace(mr.get_embed_spec(MODEL), unsupported_providers=("WebGpuExecutionProvider",))
        with mock.patch.dict(mr.EMBED_MODEL_SPECS, {MODEL: spec}):
            assert mr.filter_embed_providers(MODEL, ["WebGpuExecutionProvider"]) == ["CPUExecutionProvider"]

    def test_release_spec_has_measured_geometry_for_each_qualified_provider(self):
        spec = mr.get_embed_spec(MODEL)
        assert spec.unsupported_providers == ()
        assert {provider for provider, _ in spec.batch_geometry} == {"CPUExecutionProvider", "CUDAExecutionProvider", "WebGpuExecutionProvider"}
