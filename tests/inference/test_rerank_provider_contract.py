"""Release-fixed reranker provider and output contracts."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.inference.hardware import ONNX_RUNTIME_VERSION
from daecore.inference.roles import lora_reranker as reranker
from daecore.storage.index import model_policy


def _cuda_spec():
    return reranker.RERANK_BUNDLE_SPECS[model_policy.DEFAULT_RERANKER_MODEL]


def test_session_creation_preserves_a_queue_fault(monkeypatch):
    from daecore._exclusive_lock import ExecutionQueueLockError

    fault = ExecutionQueueLockError('control', 13, 5)
    instance = object.__new__(reranker.LoraOnnxReranker)
    instance.weights_path = 'unused'
    instance._providers = ['CUDAExecutionProvider']
    instance.required_provider = 'CUDAExecutionProvider'
    instance.include_cpu_control_provider = False
    instance._geometry = None

    def fail(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(reranker, 'create_resident_session', fail)
    with pytest.raises(ExecutionQueueLockError) as caught:
        instance._load_session()
    assert caught.value is fault


def test_cuda_selects_the_correct_release_profile() -> None:
    bundle = _cuda_spec()
    spec = reranker.select_serving_realization(bundle, ["CUDAExecutionProvider"])

    assert spec.onnx_file == "model.onnx"
    assert bundle.serving_identity(spec)["artifact_sha256"] == (
        "7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073"
    )
    assert spec.precision == "fp16"
    assert spec.required_provider == "CUDAExecutionProvider"
    # ORT places the graph's shape and mask nodes on CPU under CUDA; the
    # control provider is the declared allowance, proved at preparation.
    assert spec.include_cpu_control_provider is True
    assert spec.runtime_requirement == f"onnxruntime-gpu[cuda,cudnn]=={ONNX_RUNTIME_VERSION}"
    assert spec.geometry.max_rows == 16
    assert spec.geometry.floor_rows == 1
    assert spec.geometry.max_tokens == bundle.max_seq_len


@pytest.mark.parametrize(
    ("spec_factory", "providers", "repair_mode"),
    (
        (_cuda_spec, ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"),
    ),
)
def test_unsupported_registered_runtime_refuses_before_staging(
    monkeypatch: pytest.MonkeyPatch,
    spec_factory,
    providers: list[str],
    repair_mode: str,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(__version__='0.0.0', disable_telemetry_events=lambda: None),
    )
    monkeypatch.setattr(
        reranker,
        "stage_rerank_bundle",
        lambda *_args, **_kwargs: pytest.fail("unsupported runtime must not stage a graph"),
    )

    with pytest.raises(reranker.RerankerProviderUnavailable) as exc_info:
        reranker.make_reranker(
            model_id=spec_factory().bundle_id,
            providers=providers,
        )

    message = str(exc_info.value)
    assert ONNX_RUNTIME_VERSION in message
    assert '0.0.0' in message
    assert f"daecore setup --accelerator {repair_mode}" in message


def test_registered_session_creation_failure_is_optional_degradation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"graph")

    class _Tokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def enable_truncation(self, **_kwargs):
            pass

        def no_padding(self):
            pass

    def _refuse_session(*_args, **_kwargs):
        raise RuntimeError("provider-only session refused the graph")

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    monkeypatch.setattr(reranker, "create_resident_session", _refuse_session)

    with pytest.raises(
        reranker.RerankerProviderUnavailable,
        match="provider-only session refused the graph",
    ):
        reranker.LoraOnnxReranker(
            onnx_dir=tmp_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            weights_name="model.onnx",
            required_provider="CUDAExecutionProvider",
        )


@pytest.mark.parametrize('implementation, label', [('ettin-cuda-v1', 'fused_cuda'), (None, 'original')])
def test_registered_cuda_session_carries_the_cpu_control_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    implementation,
    label,
) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model_fp16.onnx").write_bytes(b"graph")
    captured = {}

    class _Tokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def enable_truncation(self, **_kwargs):
            pass

        def no_padding(self):
            pass

    class _Session:
        scorer = implementation

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return []

    def _session(_path, **kwargs):
        captured.update(kwargs)
        return _Session()

    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    monkeypatch.setattr(reranker, "create_resident_session", _session)

    model = reranker.LoraOnnxReranker(
        onnx_dir=tmp_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        weights_name="model_fp16.onnx",
        required_provider="CUDAExecutionProvider",
        include_cpu_control_provider=_cuda_spec().realizations[0].include_cpu_control_provider,
    )

    assert captured["providers"] == [
        "CUDAExecutionProvider", "CPUExecutionProvider",
    ]
    assert captured["disable_cpu_fallback"] is False
    assert model.scorer == label


def _score_output(output):
    instance = object.__new__(reranker.LoraOnnxReranker)
    instance.input_names = {"input_ids", "attention_mask"}
    instance.pad_multiple_of_four = False
    instance._pad_id = 0
    instance.session = SimpleNamespace(run=lambda *_args, **_kwargs: [output])
    return instance._score_encodings([SimpleNamespace(ids=[1], attention_mask=[1], type_ids=[0])])


@pytest.mark.parametrize(
    ("output", "message"),
    (
        (np.array([[float("nan")]], dtype=np.float32), "non-finite"),
        (np.array([[0.1], [0.2]], dtype=np.float32), "wrong score count"),
    ),
)
def test_registered_scoring_refuses_invalid_provider_output(
    output: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(RuntimeError, match=message):
        _score_output(output)


def test_registered_scoring_accepts_one_dimensional_output() -> None:
    assert _score_output(np.array([0.1], dtype=np.float32)) == pytest.approx([0.1])
