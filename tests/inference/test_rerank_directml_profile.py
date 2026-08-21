"""Release-fixed DirectML reranker behavior."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from daecore import storage
from daecore.inference import lora_reranker as reranker


def _directml_spec():
    primary = reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]
    return reranker._select_serving_realization(
        primary,
        ["DmlExecutionProvider", "CPUExecutionProvider"],
    )


def _cuda_spec():
    return reranker.RERANK_BUNDLE_SPECS[storage.DEFAULT_RERANKER_MODEL]


def test_directml_selects_the_correct_release_profile() -> None:
    spec = _directml_spec()

    assert spec.onnx_file == "onnx/model.onnx"
    assert spec.artifact_sha256 == (
        "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93"
    )
    assert spec.precision == "fp32"
    assert spec.required_provider == "DmlExecutionProvider"
    assert spec.include_cpu_control_provider is True
    assert spec.runtime_requirement == "onnxruntime-directml==1.24.4"
    assert spec.batch_size == 8
    assert spec.length_sort is True


@pytest.mark.parametrize(
    ("spec_factory", "providers", "repair_mode"),
    (
        (_cuda_spec, ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"),
        (_directml_spec, ["DmlExecutionProvider", "CPUExecutionProvider"], "dml"),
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
        SimpleNamespace(__version__="1.25.0"),
    )
    monkeypatch.setattr(
        reranker,
        "_stage_rerank_bundle",
        lambda *_args: pytest.fail("unsupported runtime must not stage a graph"),
    )

    with pytest.raises(reranker.RerankerProviderUnavailable) as exc_info:
        reranker._construct_registered(
            storage.DEFAULT_RERANKER_MODEL,
            spec_factory(),
            providers,
        )

    message = str(exc_info.value)
    assert "1.24.4" in message
    assert "1.25.0" in message
    assert f"daecore update --accelerator {repair_mode}" in message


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

        def enable_padding(self, **_kwargs):
            pass

    class _Options:
        def __init__(self):
            self.enable_mem_pattern = True
            self.execution_mode = None

        def add_session_config_entry(self, _name, _value):
            pass

    def _refuse_session(*_args, **_kwargs):
        raise RuntimeError("provider-only session refused the graph")

    runtime = SimpleNamespace(
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
        InferenceSession=_refuse_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    monkeypatch.setattr(
        "daecore.inference.providers.resident_session_options",
        _Options,
    )

    with pytest.raises(
        reranker.RerankerProviderUnavailable,
        match="provider-only session refused the graph",
    ):
        reranker.LoraOnnxReranker(
            onnx_dir=tmp_path,
            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
            weights_name="model.onnx",
            required_provider="DmlExecutionProvider",
        )


def test_registered_directml_session_uses_explicit_control_node_cpu_fallback(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"graph")
    captured = {}

    class _Tokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def enable_truncation(self, **_kwargs):
            pass

        def enable_padding(self, **_kwargs):
            pass

    class _Options:
        def __init__(self):
            self.entries = {}
            self.enable_mem_pattern = True
            self.execution_mode = None

        def add_session_config_entry(self, name, value):
            self.entries[name] = value

    class _Session:
        def get_providers(self):
            return ["DmlExecutionProvider"]

        def get_inputs(self):
            return []

    def _session(_path, **kwargs):
        captured.update(kwargs)
        return _Session()

    runtime = SimpleNamespace(
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
        InferenceSession=_session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    monkeypatch.setattr(
        "daecore.inference.providers.resident_session_options",
        _Options,
    )

    reranker.LoraOnnxReranker(
        onnx_dir=tmp_path,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        weights_name="model.onnx",
        required_provider="DmlExecutionProvider",
        include_cpu_control_provider=True,
    )

    assert captured["providers"] == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    options = captured["sess_options"]
    assert "session.disable_cpu_ep_fallback" not in options.entries
    assert options.enable_mem_pattern is False
    assert options.execution_mode == "sequential"


def test_registered_constructor_passes_the_directml_provider_chain_policy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    class _Session:
        @staticmethod
        def get_providers():
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

    class _Reranker:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.session = _Session()

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(__version__="1.24.4"),
    )
    monkeypatch.setattr(reranker, "LoraOnnxReranker", _Reranker)
    monkeypatch.setattr(
        reranker,
        "_stage_rerank_bundle",
        lambda _spec, **_kwargs: tmp_path,
    )
    monkeypatch.setattr("daecore.inference.model.cache.record_runtime_bundle", lambda _b, **_k: None)
    reranker._construct_registered(
        storage.DEFAULT_RERANKER_MODEL,
        _directml_spec(),
        ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    assert captured["required_provider"] == "DmlExecutionProvider"
    assert captured["include_cpu_control_provider"] is True


def test_registered_cuda_session_remains_provider_only(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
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

        def enable_padding(self, **_kwargs):
            pass

    class _Options:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, name, value):
            self.entries[name] = value

    class _Session:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

        def get_inputs(self):
            return []

    def _session(_path, **kwargs):
        captured.update(kwargs)
        return _Session()

    runtime = SimpleNamespace(InferenceSession=_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=_Tokenizer))
    monkeypatch.setattr(
        "daecore.inference.providers.resident_session_options",
        _Options,
    )

    reranker.LoraOnnxReranker(
        onnx_dir=tmp_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        weights_name="model_fp16.onnx",
        required_provider="CUDAExecutionProvider",
    )

    assert captured["providers"] == ["CUDAExecutionProvider"]
    assert captured["sess_options"].entries["session.disable_cpu_ep_fallback"] == "1"


def test_sustained_slow_directml_warns_once_during_normal_calls(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    instance = object.__new__(reranker.LoraOnnxReranker)
    instance.sequence_profile = object()
    instance.length_sort = True
    instance.batch_size = 8
    instance.required_provider = "DmlExecutionProvider"
    instance._slow_full_window_streak = 0
    instance._slow_warning_emitted = False
    instance._encode_query = lambda _query: object()
    instance._encode_pair = lambda _query, _passage: SimpleNamespace(ids=[1])
    instance._pad_encodings = lambda encodings: encodings
    instance._score_encodings = lambda encodings: [0.0] * len(encodings)
    clock = iter((0.0, 3.2, 4.0, 7.3, 8.0, 11.4, 12.0, 15.5))
    monkeypatch.setattr(reranker._time, "perf_counter", lambda: next(clock))

    passages = [f"passage {index}" for index in range(50)]
    for _ in range(4):
        assert len(list(instance.rerank("query", passages))) == 50

    stderr = capsys.readouterr().err
    assert stderr.count("DirectML reranking is consistently slow") == 1
    assert "DirectML remains active" in stderr
    assert "daecore update --accelerator cuda" in stderr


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
    instance = object.__new__(reranker.LoraOnnxReranker)
    instance.input_names = {"input_ids", "attention_mask"}
    instance.session = SimpleNamespace(run=lambda *_args, **_kwargs: [output])
    encoding = SimpleNamespace(ids=[1], attention_mask=[1], type_ids=[0])

    with pytest.raises(RuntimeError, match=message):
        instance._score_encodings([encoding])


def test_registered_scoring_accepts_one_dimensional_output() -> None:
    instance = object.__new__(reranker.LoraOnnxReranker)
    instance.input_names = {"input_ids", "attention_mask"}
    instance.session = SimpleNamespace(
        run=lambda *_args, **_kwargs: [np.array([0.1], dtype=np.float32)],
    )
    encoding = SimpleNamespace(ids=[1], attention_mask=[1], type_ids=[0])

    assert instance._score_encodings([encoding]) == pytest.approx([0.1])
