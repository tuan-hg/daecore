"""Shared fixtures for inference subsystem contract tests."""
from __future__ import annotations

import pytest


@pytest.fixture
def prepared_model_ownership(monkeypatch):
    """Make mocked role preparation carry a successful ownership boundary."""

    from daecore.inference.model import cache

    monkeypatch.setattr(cache, "record_runtime_lease", lambda *_args, **_kwargs: None)


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    """A fresh installation home whose models stage beneath it, not in the suite's external models directory."""
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    monkeypatch.delenv('DAECORE_MODELS_READ_ONLY', raising=False)
    return home


@pytest.fixture
def models_home(model_home):
    """The models directory of the test's installation home."""
    return model_home / 'models'


@pytest.fixture
def identity_model(tmp_path):
    """A model that returns its input, for tests that need a real native session."""
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node('Identity', ['input'], ['output'])],
        'provider-boundary',
        [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 9
    path = tmp_path / 'identity.onnx'
    onnx.save(model, path)
    return path
