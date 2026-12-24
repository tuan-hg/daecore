"""Only a matching device, graph and runtime may load the packaged CUDA operations."""
from __future__ import annotations

import ctypes
import hashlib
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import cuda_scorer as scoring
from daecore.inference.providers import create_session
from daecore.private_files import create_private_directory
from daecore.runtime_contracts import ONNX_RUNTIME_VERSION

CUDA = ['CUDAExecutionProvider', 'CPUExecutionProvider']


def test_packaged_operations_match_the_registered_build():
    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS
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


def test_unsupported_chains_keep_the_original_session_arguments_and_only_a_cpu_session_has_no_pool(tmp_path, monkeypatch):
    path = tmp_path / 'model.onnx'
    monkeypatch.setattr(scoring, 'BUILD', replace(scoring.BUILD, package=tmp_path))
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda path, **options: (path, options))
    for providers, pool in ((['CPUExecutionProvider'], False), (['CUDAExecutionProvider'], True)):
        options = SimpleNamespace(enable_cpu_mem_arena=True)
        (original, arguments), implementation = create_session(runtime, path, providers, lambda options=options: options, None)
        assert implementation is None and original == str(path)
        assert arguments['sess_options'] is options and options.enable_cpu_mem_arena is pool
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
    (original, kwargs), name = create_session(runtime, model, CUDA, lambda: options, 1234)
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
        if path.parent == build.package:
            # An alias must never smuggle changed bytes past verification.
            path.with_name('alias').write_bytes(b'x' + raw[1:])
    else:
        path.write_bytes({'short': raw[:-1], 'extra': raw + b'x', 'different': b'x' + raw[1:]}[change])
    with pytest.raises((ValueError, FileNotFoundError)), build.verified_files(model):
        pytest.fail('unverified file passed the native loading boundary')


def test_installer_cache_links_are_verified_and_held(files, tmp_path):
    build, model = files
    for name in (build.library.name, 'ettin.onnx'):
        (tmp_path / name).hardlink_to(build.package / name)
    with build.verified_files(model) as (data, image, _):
        assert hashlib.sha256(data).hexdigest() == build.graph
        alias = tmp_path / build.library.name
        if os.name == 'nt':
            with pytest.raises(OSError):
                alias.write_bytes(b'changed')
        else:
            alias.write_bytes(b'changed')
        assert hashlib.sha256(image.read_bytes()).hexdigest() == build.library.sha256


@pytest.mark.skipif(os.name != 'nt', reason='Windows denies writers through any link')
def test_busy_cache_file_keeps_original_session(files, monkeypatch, tmp_path):
    build, model = files
    monkeypatch.setattr(scoring, 'BUILD', build)
    monkeypatch.setattr(ctypes, 'CDLL', lambda *_a, **_kw: pytest.fail('library has a writer'))
    alias = tmp_path / 'cached.dll'
    alias.hardlink_to(build.package / build.library.name)
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda path, **kw: path)
    with alias.open('r+b'):
        assert create_session(runtime, model, CUDA, object, 1234) == (str(model), None)


@pytest.mark.parametrize('name', ['ettin.onnx', 'library'])
def test_bad_optional_package_uses_the_original_without_loading_code(files, monkeypatch, name):
    build, model = files
    monkeypatch.setattr(scoring, 'BUILD', build)
    monkeypatch.setattr(ctypes, 'CDLL', lambda *_a, **_kw: pytest.fail('attempted to load unchecked code'))
    (build.package / (build.library.name if name == 'library' else name)).write_bytes(b'corrupt')
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=lambda path, **kw: (path, kw))
    (original, kwargs), scorer = create_session(runtime, model, CUDA, object, 1234)
    assert scorer is None and original == str(model)
    assert kwargs['providers'][0][1]['gpu_mem_limit'] == '1234'


@pytest.mark.parametrize('failure', ['register', 'session', 'memory'])
def test_optional_operation_failure_never_reuses_modified_options(files, monkeypatch, failure):
    build, model = files
    monkeypatch.setattr(scoring, 'BUILD', build)
    monkeypatch.setattr(ctypes, 'CDLL', lambda *_a, **_kw: SimpleNamespace(DaecoreCudaAvailable=lambda: 1))
    attempts = []

    class Options(dict):
        add_session_config_entry = dict.__setitem__

        def register_custom_ops_library(self, path):
            self['library'] = path
            attempts.append('register')
            if failure == 'register':
                raise RuntimeError('registration failed')

    def open_session(source, sess_options, providers):
        assert providers[0][1]['gpu_mem_limit'] == '1234'
        if isinstance(source, bytes):
            attempts.append('combined')
            if failure == 'memory':
                raise MemoryError
            raise RuntimeError('unsupported graph')
        attempts.append('original')
        return source, sess_options

    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION, InferenceSession=open_session)
    if failure == 'memory':
        with pytest.raises(MemoryError):
            create_session(runtime, model, CUDA, Options, 1234)
        assert attempts == ['register', 'combined']
    else:
        assert create_session(runtime, model, CUDA, Options, 1234) == ((str(model), {}), None)
        assert attempts == ['register', *(['combined'] if failure == 'session' else []), 'original']


def test_bad_weights_never_retry_as_an_ordinary_model(files, monkeypatch):
    build, model = files
    monkeypatch.setattr(scoring, 'BUILD', build)
    model.with_name('model.onnx.data').write_bytes(b'changed')
    runtime = SimpleNamespace(__version__=ONNX_RUNTIME_VERSION)
    with pytest.raises(ValueError, match='weights'):
        create_session(runtime, model, CUDA, object, 1234)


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


@pytest.mark.skipif('ETTIN_CUDA_TEST_MODEL' not in os.environ, reason='requires an isolated CUDA model copy')
def test_cuda_matches_original_scores_across_batch_shapes(tmp_path, monkeypatch):
    """Run explicitly on a GPU, with the same inputs and one model session at a time."""
    import numpy as np
    import onnxruntime as ort

    from daecore.inference.placement import inspect_placement
    from daecore.inference.providers import (
        ensure_cuda_ready,
        resident_session_options,
        session_arguments,
    )
    from daecore.inference.sessions.locked_session import device_serialization
    from daecore.testing.launch import activate

    model = Path(os.environ['ETTIN_CUDA_TEST_MODEL']).resolve(strict=True)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    def panel(session):
        if session.get_providers()[0] != CUDA[0] or session.get_provider_options()[CUDA[0]]['use_tf32'] != '0':
            raise RuntimeError('Incorrect qualification provider')
        random = np.random.default_rng(713)
        scores = []
        widths = (4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
                  511, 512, 513, 777, 1023, 1024, 1025, 1053, 1152, 1153)
        shapes = [((1, 2, 3, 4, 8)[index % 5], width) for index, width in enumerate(widths)]
        # Adaptive sizing can admit any row count. Include non-power-of-two
        # groups without assuming that sixteen long passages fit the device.
        shapes.extend((rows, 257) for rows in range(1, 17))
        for size, width in shapes:
            tokens = random.integers(100, 38000, size=(size, width), dtype=np.int64)
            mask = np.ones_like(tokens)
            for row in range(1, size):
                stop = max(3, width * row // size)
                tokens[row, stop:] = 0
                mask[row, stop:] = 0
            options = ort.RunOptions()
            options.add_run_config_entry('memory.enable_memory_arena_shrinkage', 'gpu:0')
            result, = session.run(None, {'input_ids': tokens, 'attention_mask': mask}, options)
            if result.shape != (size, 1) or result.dtype != np.float16 or not np.isfinite(result).all():
                raise RuntimeError('Invalid scorer output')
            scores.append(((size, width), result.tobytes()))
        return scores

    with activate(tmp_path) as lease:
        for key, value in lease.items():
            monkeypatch.setenv(key, value)
        assert scoring.eligible_model(model, CUDA, ort.__version__)
        failure = inspect_placement(model, CUDA, scratch_root=tmp_path)
        assert not failure, failure
        with device_serialization(CUDA):
            ensure_cuda_ready(CUDA)
            limit = 3 << 30
            reference = ort.InferenceSession(str(model), **session_arguments(
                CUDA, options=resident_session_options(), cuda_memory_limit_bytes=limit))
            expected = panel(reference)
            del reference
            combined, name = create_session(ort, model, CUDA, resident_session_options, limit)
            assert name == scoring.SCORER
            actual = panel(combined)
            del combined
        assert actual == expected
