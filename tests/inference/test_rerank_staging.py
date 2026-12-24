"""Reranker bundle stage-on-first-use (download-on-demand) orchestration.

Staging runs through the shared managed-artifact layer; `hf_hub_download` is
monkeypatched to write fixture bytes into the engine's staging directory, so
no real network or model load happens. Fixture specs register digests
computed from the fixture bytes (or deliberately wrong ones for the refusal
tests).
"""
import dataclasses
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

from daecore.filesystem_walk import logical_path
from daecore.inference.hardware import ONNX_RUNTIME_VERSION
from daecore.inference.model import assets, bundle_state, stage_lock, staging
from daecore.inference.model.bundle_state import bundle_ready
from daecore.inference.roles import lora_reranker as L
from daecore.inference.roles import reranker_files
from daecore.inference.sequence_budget import (
    PRODUCTION_RERANK_PAIR_TOTAL_TOKENS,
)
from tests._helpers.rerank_staging import (
    _COMPANIONS,
    _content,
    _fixture_spec,
    _ModelHome,
)


class RerankStagingTests:
    @pytest.fixture(autouse=True)
    def _model_home(self):
        with _ModelHome():
            self.spec = _fixture_spec()
            self.dest = self.spec.managed_bundle().dir()
            self.calls = []
            yield

    def _ok_dl(self, repo, filename, *, local_dir=None, **kw):
        self.calls.append(filename)
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_content(filename))
        return str(target)

    def test_stages_flat_layout_with_shared_sentinel(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            resolved = reranker_files.stage_rerank_bundle(self.spec)
        assert resolved == self.dest
        # ONNX flattened from the repo's onnx/ subdir to the bundle root.
        assert (self.dest / "model_int8.onnx").is_file()
        for f in _COMPANIONS:
            assert (self.dest / f).is_file(), f
        # An unregistered fixture retains the conservative total-pair floor.
        assert self.spec.max_seq_len == 512
        assert (self.dest / assets.BUNDLE_SENTINEL).is_file()
        assert bundle_ready(self.spec.managed_bundle())

    def test_idempotent_no_redownload(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            reranker_files.stage_rerank_bundle(self.spec)
            first = len(self.calls)
            reranker_files.stage_rerank_bundle(self.spec)  # second call, already staged
        assert len(self.calls) == first  # no new downloads

    def test_read_only_model_home_refuses_incomplete_bundle(self):
        with mock.patch.dict(
            os.environ, {'DAECORE_MODELS_READ_ONLY': '1'}, clear=False,
        ):
            with mock.patch('huggingface_hub.hf_hub_download') as download:
                with pytest.raises(RuntimeError, match='read-only model home'):
                    reranker_files.stage_rerank_bundle(self.spec)
            download.assert_not_called()

    def test_download_failure_leaves_no_sentinel(self):
        def partial(repo, filename, **kw):
            if filename == "config.json":
                raise RuntimeError("simulated mid-download failure")
            return self._ok_dl(repo, filename, **kw)
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=partial):
            with pytest.raises(RuntimeError):
                reranker_files.stage_rerank_bundle(self.spec)
        # A partial bundle must NOT be trusted: no sentinel -> not ready.
        assert not (self.dest / assets.BUNDLE_SENTINEL).is_file()
        assert not bundle_ready(self.spec.managed_bundle())

    def test_content_tokenizer_drift_is_not_marked_ready(self):
        spec = dataclasses.replace(
            self.spec,
            content_tokenizer_sha256="a" * 64,
        )
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=self._ok_dl,
        ), mock.patch.object(
            reranker_files,
            "content_tokenizer_fingerprint",
            return_value="b" * 64,
        ):
            with pytest.raises(RuntimeError, match="content tokenizer does not match"):
                reranker_files.stage_rerank_bundle(spec)
        assert not (spec.managed_bundle().dir() / assets.BUNDLE_SENTINEL).is_file()

    def test_registered_artifact_hash_mismatch_is_not_marked_ready(self):
        # The registered graph digest disagrees with what the hub serves:
        # per-artifact source verification refuses before publication.
        wrong_graph = dataclasses.replace(
            self.spec.artifacts[0], source_sha256="a" * 64,
        )
        spec = dataclasses.replace(
            self.spec, artifacts=(wrong_graph, *self.spec.artifacts[1:]),
        )
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=self._ok_dl,
        ):
            with pytest.raises(RuntimeError, match="registered identity"):
                reranker_files.stage_rerank_bundle(spec)
        assert not (spec.managed_bundle().dir() / assets.BUNDLE_SENTINEL).is_file()

    def test_realizations_coexist_instead_of_overwriting(self):
        # The retired flat layout kept ONE graph per bundle dir and unlinked
        # the superseded one on every provider switch, so flipping CUDA↔VULKAN
        # cost a full re-download. Realization-addressed bundles retain both.
        int8 = self.spec
        fp16 = _fixture_spec(onnx_file="onnx/model_fp16.onnx")
        assert int8.managed_bundle().dir() != fp16.managed_bundle().dir()
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._ok_dl):
            reranker_files.stage_rerank_bundle(int8)
            reranker_files.stage_rerank_bundle(fp16)
        assert bundle_ready(int8.managed_bundle())
        assert bundle_ready(fp16.managed_bundle())
        assert (int8.managed_bundle().dir() / "model_int8.onnx").is_file()
        assert (fp16.managed_bundle().dir() / "model_fp16.onnx").is_file()


class SingleCopyStagingTests:
    """Staging must leave ONE persistent copy of each artifact.

    Downloading through the global hub cache left every blob on disk twice —
    once as a cache blob, once as the flat staged copy — even though nothing
    ever reads the bundle through the hub. Across the release bundles that
    duplicate ran to gigabytes.
    """

    @pytest.fixture(autouse=True)
    def _model_home(self):
        with _ModelHome():
            self.spec = _fixture_spec()
            self.dest = self.spec.managed_bundle().dir()
            self.local_dirs = []
            yield

    def _staged_dl(self, repo, filename, *, local_dir=None, **kw):
        """Materialize the file INSIDE the local_dir the caller supplied.

        A real `hf_hub_download` writes into its download directory and
        returns that path, so the stub must too — otherwise the test cannot
        see where the download landed, which is the whole point.
        """
        self.local_dirs.append(Path(local_dir))
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_content(filename))
        return str(target)

    def test_download_never_touches_the_global_hub_cache(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._staged_dl):
            reranker_files.stage_rerank_bundle(self.spec)
        assert self.local_dirs, "every download must be given a local_dir"
        for local_dir in self.local_dirs:
            assert logical_path(local_dir) == stage_lock.bundle_staging_dir(self.dest)

    def test_exactly_one_persistent_copy_survives(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._staged_dl):
            reranker_files.stage_rerank_bundle(self.spec)
        assert bundle_ready(self.spec.managed_bundle())
        assert not stage_lock.bundle_staging_dir(self.dest).exists(), "the staging directory is duplication once the bundle is verified"
        # The staging dir is a SIBLING, so nothing that reads the bundle dir
        # can be perturbed by a stage that was interrupted. (The readiness
        # probe above left its persisted verification stamp behind.)
        expected = ["model_int8.onnx", assets.BUNDLE_SENTINEL, bundle_state._VERIFIED_STAMP, *_COMPANIONS]
        assert sorted(p.name for p in self.dest.iterdir()) == sorted(expected)

    def test_failed_stage_keeps_the_staging_dir_for_resume(self):
        def partial(repo, filename, **kw):
            if filename == "config.json":
                raise RuntimeError("simulated mid-download failure")
            return self._staged_dl(repo, filename, **kw)

        with mock.patch("huggingface_hub.hf_hub_download", side_effect=partial):
            with pytest.raises(RuntimeError):
                reranker_files.stage_rerank_bundle(self.spec)
        # No sentinel, so the staging dir stays: the next attempt resumes from
        # what already landed instead of restarting the whole transfer — from
        # ANY process, because the directory name is stable.
        assert not (self.dest / assets.BUNDLE_SENTINEL).is_file()
        assert stage_lock.bundle_staging_dir(self.dest).exists()

    def test_ready_fast_path_preserves_shared_staging_state(self):
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=self._staged_dl):
            reranker_files.stage_rerank_bundle(self.spec)
        # A repair may have downloaded complete bytes just before a crash. A
        # serving fast path cannot prove the shared sibling is disposable.
        staging = stage_lock.bundle_staging_dir(self.dest)
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "leftover").write_text("x", encoding="utf-8")
        reranker_files.stage_rerank_bundle(self.spec)
        assert staging.exists()

    def test_allow_list_is_enforced_before_any_network(self):
        # make_reranker checks the exact release id before staging, so a
        # typo-squat id can never reach the hub.
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch("huggingface_hub.hf_hub_download") as download:
            with pytest.raises(ValueError, match="release model"):
                L.make_reranker(model_id="evil/typosquat-reranker")
        download.assert_not_called()


@mock.patch("daecore.inference.model.cache.record_runtime_bundle", lambda _bundle, **_kw: None)
class MakeRerankerArchitectureAwareTests:
    """The exact registered bundle carries the serving contract."""

    def _captured_kwargs(self, model_id):
        captured = {}
        class _FakeReranker:
            def __init__(self, onnx_dir=None, providers=None, **kw):
                captured["kwargs"] = kw
                self.session = mock.Mock()
                self.session.get_providers.return_value = list(
                    providers or ["CPUExecutionProvider"]
                )

        with mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(
                 L, "stage_rerank_bundle",
                 side_effect=lambda spec, **_kwargs: Path("C:/staged-reranker"),
             ):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            L.make_reranker(providers=providers, model_id=model_id)
        return captured["kwargs"]

    def test_known_modernbert_bundle_receives_registered_serving_contract(self):
        kwargs = self._captured_kwargs("daecore/ettin-150m-memory-reranker-ft-v1")
        assert kwargs.get("max_length") == PRODUCTION_RERANK_PAIR_TOTAL_TOKENS
        assert kwargs.get("sequence_profile") is not None
        assert kwargs.get("expected_content_tokenizer_sha256") is not None
        assert kwargs.get("weights_name") == "model.onnx"
        assert kwargs.get("required_provider") == "CUDAExecutionProvider"
        assert kwargs["geometry"].max_rows == 16

    def test_registered_bundle_refuses_an_unregistered_provider_before_staging(self):
        with mock.patch.object(L, "stage_rerank_bundle") as staged:
            with pytest.raises(L.RerankerProviderUnavailable, match="needs CUDA"):
                L.make_reranker(
                    providers=["DmlExecutionProvider"],
                    model_id="daecore/ettin-150m-memory-reranker-ft-v1",
                )
        staged.assert_not_called()

    def test_cuda_reranker_loads_no_cuda_libraries_in_the_caller(self):
        # Its CUDA session runs in the GPU worker, which loads the
        # NVIDIA libraries itself just before building it.
        staged = []
        runtime = mock.Mock()
        runtime.__version__ = ONNX_RUNTIME_VERSION

        class _Session:
            @staticmethod
            def get_providers():
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        class _FakeReranker:
            def __init__(self, **_kwargs):
                self.session = _Session()

        def _stage(spec, **_kwargs):
            staged.append(spec)
            return Path("C:/staged-reranker")

        with mock.patch.dict(sys.modules, {"onnxruntime": runtime}), \
             mock.patch("daecore.inference.providers._cuda_dlls_preloaded", False), \
             mock.patch.object(L, "LoraOnnxReranker", _FakeReranker), \
             mock.patch.object(L, "stage_rerank_bundle", side_effect=_stage):
            L.make_reranker(
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                model_id="daecore/ettin-150m-memory-reranker-ft-v1",
            )

        assert len(staged) == 1
        runtime.preload_dlls.assert_not_called()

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
                 "stage_rerank_bundle",
                 return_value=Path("C:/staged-reranker"),
             ):
            with pytest.raises(L.RerankerProviderUnavailable, match="fell back"):
                L.make_reranker(
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    model_id="daecore/ettin-150m-memory-reranker-ft-v1",
                )

class _FakeTTY:
    def isatty(self):
        return True


class StagingProgressScopeTests:
    """A reranker stage may quiet its OWN download, never the next stage's.

    ``HF_HUB_DISABLE_PROGRESS_BARS`` doubles as operator intent: the embedder's
    staging policy (``model.assets.quiet_hub_download``) lets a PRESENT value
    outrank an attached terminal. A reranker stage that plants it therefore
    masquerades as an operator opt-out and silences the progress of every
    embedder download that follows in the same process.
    """

    @pytest.fixture(autouse=True)
    def _model_home(self, monkeypatch):
        from huggingface_hub.utils import (
            are_progress_bars_disabled,
            disable_progress_bars,
            enable_progress_bars,
        )
        with _ModelHome():
            # The hub's progress switch is a process-global, so restore whatever
            # this process had: a suppression leaked from here would silently
            # weaken every later staging test in the same interpreter.
            restore = disable_progress_bars if are_progress_bars_disabled() else enable_progress_bars
            monkeypatch.setattr(staging, "_SERVER_CONTEXT", False)
            self.spec = _fixture_spec()
            self.dest = self.spec.managed_bundle().dir()
            yield
            restore()

    def _dl(self, repo, filename, *, local_dir=None, **kw):
        target = Path(local_dir) / Path(filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_content(filename))
        return str(target)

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
            reranker_files.stage_rerank_bundle(self.spec)
            assert "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ
            # Ignore the scope's own restore; only the embedder stage that
            # follows is under test here.
            enable.reset_mock()
            staging.quiet_hub_download()
            assert enable.called
            assert "HF_HUB_DISABLE_PROGRESS_BARS" not in os.environ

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
            pytest.skip("progress bars disabled by the ambient environment")
        during: list[bool] = []

        def dl(repo, filename, **kw):
            during.append(are_progress_bars_disabled())
            return self._dl(repo, filename, **kw)

        with self._without_hub_disable_vars(), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=dl):
            reranker_files.stage_rerank_bundle(self.spec)
        assert during and all(during)
        assert not are_progress_bars_disabled()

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
            pytest.skip("progress bars disabled by the ambient environment")

        def boom(repo, filename, **kw):
            raise RuntimeError("simulated mid-download failure")

        with self._without_hub_disable_vars(), \
                mock.patch("huggingface_hub.hf_hub_download", side_effect=boom):
            with pytest.raises(RuntimeError):
                reranker_files.stage_rerank_bundle(self.spec)
        assert not are_progress_bars_disabled()

    def test_an_operator_opt_out_survives_a_stage(self):
        # Scoping must not become a general env janitor: a variable the
        # operator set outranks staging and has to outlive it.
        with mock.patch.dict(
            os.environ, {"HF_HUB_DISABLE_PROGRESS_BARS": "1"}, clear=False,
        ), mock.patch("huggingface_hub.hf_hub_download", side_effect=self._dl):
            reranker_files.stage_rerank_bundle(self.spec)
            assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
