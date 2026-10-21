"""Every CPU node an accelerator borrows must move only tiny shape values."""
import pytest

from daecore.inference.placement import inspect_placement as placement_failure
from tests._helpers.placement import fake_ort

ACCELERATED = ['WebGpuExecutionProvider', 'CUDAExecutionProvider']


@pytest.fixture
def placement_verdict(monkeypatch, tmp_path):
    """Feed an ORT profile through the public placement operation."""
    def prove(events, accelerated):
        fake_ort(monkeypatch, tmp_path, realized=[accelerated, 'CPUExecutionProvider'], events=events)
        monkeypatch.setattr('daecore.inference.providers.session_arguments',
                            lambda chain, *, options, cuda_memory_limit_bytes=None:
                            dict(sess_options=options, providers=chain))
        return placement_failure(tmp_path / 'model.onnx', [accelerated, 'CPUExecutionProvider'])

    return prove


def _event(provider: str, op_name: str) -> dict:
    return {'args': {'provider': provider, 'op_name': op_name}}


def _shape_event(op_name: str, inputs: list[dict], outputs: list[dict]) -> dict:
    return {
        'args': {
            'provider': 'CPUExecutionProvider',
            'op_name': op_name,
            'input_type_shape': inputs,
            'output_type_shape': outputs,
        },
    }


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_allows_tiny_integer_shape_ops_on_cpu(placement_verdict, accelerated):
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Add', [{'int64': []}, {'int64': []}], [{'int64': []}]),
        _shape_event('Div', [{'int64': []}, {'int64': []}], [{'int64': []}]),
        _shape_event('Gather', [{'int64': [3]}, {'int64': []}], [{'int64': []}]),
        _shape_event('Mul', [{'int64': []}, {'int64': []}], [{'int64': []}]),
        _shape_event('Equal', [{'int64': [4]}, {'int64': [4]}], [{'bool': [4]}]),
        _shape_event(
            'Where',
            [{'bool': [4]}, {'int64': [4]}, {'int64': [4]}],
            [{'int64': [4]}],
        ),
        _shape_event('Concat', [{'int64': [1]}, {'int64': [1]}], [{'int64': [2]}]),
        _shape_event('Unsqueeze', [{'int64': []}, {'int64': [1]}], [{'int64': [1]}]),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_the_bound_is_on_values_moved_not_on_operator_names(placement_verdict, accelerated):
    """A future export may assemble a mask with Range or Sub; five int64
    elements are bookkeeping whatever the operator is called."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Range', [{'int64': []}, {'int64': []}, {'int64': []}], [{'int64': [5]}]),
        _shape_event('Sub', [{'int64': [5]}, {'int64': []}], [{'int64': [5]}]),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_rejects_model_tensor_arithmetic_on_cpu(placement_verdict, accelerated):
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event(
            'Add',
            [{'float': [1, 128, 768]}, {'float': [768]}],
            [{'float': [1, 128, 768]}],
        ),
    ], accelerated) == 'Add ran on CPU over model tensors'


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_rejects_model_tensor_gather_on_cpu(placement_verdict, accelerated):
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event(
            'Gather',
            [{'float': [30522, 768]}, {'int64': [1, 128]}],
            [{'float': [1, 128, 768]}],
        ),
    ], accelerated) == 'Gather ran on CPU over model tensors'


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_rejects_a_float_round_trip_through_a_control_op(placement_verdict, accelerated):
    """A Cast or Slice over an activation tensor is a provider fallback, not
    shape bookkeeping, whatever the operator is called."""
    for op_name in ('Cast', 'Slice', 'Reshape'):
        assert placement_verdict([
            _event(accelerated, 'MatMul'),
            _shape_event(
                op_name, [{'float16': [1, 128, 768]}], [{'float': [1, 128, 768]}],
            ),
        ], accelerated) == f'{op_name} ran on CPU over model tensors'


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_rejects_a_large_integer_vector_on_cpu(placement_verdict, accelerated):
    """Token ids are int64 too; the element bound is what tells them apart."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Gather', [{'int64': [512]}, {'int64': [512]}], [{'int64': [512]}]),
    ], accelerated) == 'Gather ran on CPU over model tensors'


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_profile_refuses_a_cpu_node_without_tensor_metadata(placement_verdict, accelerated):
    """A node the profile cannot describe is refused as a metadata gap, not
    accused of moving model tensors."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _event('CPUExecutionProvider', 'Gather'),
    ], accelerated) == 'Gather ran on CPU without tensor metadata'


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_reading_a_model_tensor_shape_is_bookkeeping(placement_verdict, accelerated):
    """Shape and Size only read metadata; the bound applies to what they emit."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Shape', [{'float': [1, 128, 768]}], [{'int64': [3]}]),
        _shape_event('Size', [{'float16': [1, 128, 768]}], [{'int64': []}]),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', ACCELERATED)
def test_a_single_float_derived_from_shape_arithmetic_is_bookkeeping(placement_verdict, accelerated):
    """The release classifier's encoder derives its attention scale from a
    dimension: one int64 scalar is cast to float, multiplied, and square-rooted
    on CPU beside the shape math it came from. One number is not an
    activation, whatever its dtype."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Cast', [{'int64': []}], [{'float': []}]),
        _shape_event('Mul', [{'float': []}, {'float': []}], [{'float': []}]),
        _shape_event('Sqrt', [{'float': []}], [{'float': []}]),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', ACCELERATED)
@pytest.mark.parametrize('shape', [[1], [2], [16]])
def test_a_float_vector_of_any_length_on_cpu_is_provider_fallback(placement_verdict, accelerated, shape):
    """The scalar allowance stops at rank 0: a float vector, even of one
    element, is not proved to be shape bookkeeping and fails as model work."""
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Mul', [{'float': shape}, {'float': []}], [{'float': shape}]),
    ], accelerated) == 'Mul ran on CPU over model tensors'
