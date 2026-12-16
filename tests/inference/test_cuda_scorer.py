"""Only a matching device, graph and runtime may load the packaged CUDA operations."""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference import cuda_scorer as scoring
from daecore.inference.providers import create_session
from daecore.private_files import create_private_directory
from daecore.runtime_contracts import ONNX_RUNTIME_VERSION

CUDA = ['CUDAExecutionProvider', 'CPUExecutionProvider']


def test_packaged_operations_match_the_registered_build():
    from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.model_ids import RERANKER_MODEL_ID

    build = scoring.BUILD
    assert build.qualified_runtime == ONNX_RUNTIME_VERSION
    artifacts = {a.local_path: a.local_sha256 for a in RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID].artifacts}
    assert (build.model, build.weights) == (artifacts['model.onnx'], artifacts['model.onnx.data'])
    pins = {lib.name: lib.sha256 for lib in scoring.LIBRARIES.values()}
    for name, expected in {'ettin.onnx': build.graph, **pins}.items():
        data = (build.package / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        assert b'pkg.torch.onnx.stack_trace' not in data


def test_unsupported_chains_keep_the_original_session_arguments(tmp_path, monkeypatch):
    path = tmp_path / 'model.onnx'
    options = object()
    monkeypatch.setattr(scoring, 'BUILD', replace(scoring.BUILD, package=tmp_path))
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda path, **options: (path, options))
    for providers in (['CPUExecutionProvider'], ['CUDAExecutionProvider']):
        (original, arguments), implementation = create_session(runtime, path, providers, options, None)
        assert implementation is None and original == str(path)
        assert arguments['sess_options'] is options
    assert not scoring.eligible_model(path, CUDA, '1.25')
    assert not scoring.eligible_model(path.with_name('model.vulkan.onnx'), CUDA, ONNX_RUNTIME_VERSION)


def test_missing_package_cannot_activate(tmp_path, monkeypatch):
    monkeypatch.setattr(scoring, 'BUILD', replace(scoring.BUILD, package=tmp_path / 'absent'))
    assert not scoring.eligible_model(tmp_path / 'model.onnx', CUDA, ONNX_RUNTIME_VERSION)


@pytest.fixture
def files(tmp_path):
    if scoring.BUILD.library is None:
        pytest.skip('CUDA requires Windows or Linux')
    package = tmp_path / 'package'
    create_private_directory(package)
    model = tmp_path / 'model.onnx'
    graph, library, weights = b'g' * 82168, b'invalid library', b'weights'
    model.write_bytes(b'a' * 2231565)
    (package / 'ettin.onnx').write_bytes(graph)
    (package / scoring.BUILD.library.name).write_bytes(library)
    model.with_name('model.onnx.data').write_bytes(weights)
    binary = replace(scoring.BUILD.library, size=len(library), sha256=hashlib.sha256(library).hexdigest())
    return replace(scoring.BUILD, package=package, model=hashlib.sha256(model.read_bytes()).hexdigest(),
                   graph=hashlib.sha256(graph).hexdigest(), library=binary,
                   weights=hashlib.sha256(weights).hexdigest(), weight_size=len(weights)), model


def test_unsupported_library_keeps_the_original_cuda_graph_and_budget(files, monkeypatch):
    build, model = files
    monkeypatch.setattr(scoring, 'BUILD', build)
    assert scoring.eligible_model(model, CUDA, ONNX_RUNTIME_VERSION)
    options = object()
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda path, **kw: (path, kw))
    (original, kwargs), name = create_session(runtime, model, CUDA, options, 1234)
    assert name is None and original == str(model) and kwargs['sess_options'] is options
    assert kwargs['providers'][0][1]['gpu_mem_limit'] == '1234'
    model.write_bytes(b'b' * model.stat().st_size)
    assert not scoring.eligible_model(model, CUDA, ONNX_RUNTIME_VERSION)


@pytest.mark.parametrize('which', ['library', 'ettin.onnx', 'model.onnx', 'model.onnx.data'])
@pytest.mark.parametrize('change', ['missing', 'short', 'extra', 'different', 'alias'])
def test_damaged_artifacts_are_refused_before_loading(files, which, change):
    build, model = files
    if which == 'library':
        which = build.library.name
    path = model.with_name(which) if which.startswith('model.') else build.package / which
    raw = path.read_bytes()
    if change == 'missing':
        path.unlink()
    elif change == 'alias':
        path.with_name('alias').hardlink_to(path)
    else:
        path.write_bytes({'short': raw[:-1], 'extra': raw + b'x', 'different': b'x' + raw[1:]}[change])
    with pytest.raises((ValueError, FileNotFoundError)), build.verified_files(model):
        pytest.fail('unverified file passed the native loading boundary')


def test_verified_code_cannot_be_replaced_during_registration(files):
    build, model = files
    other = build.package / 'replacement'
    other.write_bytes(b'bad')
    path = build.package / build.library.name
    with build.verified_files(model) as (data, image, folder):
        assert hashlib.sha256(data).hexdigest() == build.graph
        assert (folder / 'model.onnx.data').read_bytes() == b'weights'
        if os.name == 'nt':
            with pytest.raises(OSError):
                other.replace(path)
            with pytest.raises(OSError):
                build.package.rename(build.package.with_name('other'))
        else:
            other.replace(path)
        with pytest.raises(OSError):
            image.write_bytes(b'bad')
        assert hashlib.sha256(image.read_bytes()).hexdigest() == build.library.sha256
    if other.exists():
        other.replace(path)
    with pytest.raises(ValueError, match='verification'), build.verified_files(model):
        pytest.fail('replacement was trusted')


@pytest.mark.skipif(os.name == 'nt', reason='Windows prevents replacing held files')
def test_linux_rejects_a_weights_swap_during_load(files):
    build, model = files
    with pytest.raises(ValueError, match='weights changed'), build.verified_files(model):
        replacement = model.with_name('replacement')
        replacement.write_bytes(b'changed')
        replacement.replace(model.with_name('model.onnx.data'))
