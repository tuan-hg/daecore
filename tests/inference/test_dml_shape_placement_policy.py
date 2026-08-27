"""DirectML CPU fallback must remain bounded to shape bookkeeping."""
from daecore.inference.assurance_provider import (
    _dml_profile_has_only_control_cpu_ops,
)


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


def test_profile_allows_tiny_integer_shape_ops_on_cpu():
    assert _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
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
    ])


def test_profile_rejects_model_tensor_arithmetic_on_cpu():
    assert not _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
        _shape_event(
            'Add',
            [{'float': [1, 128, 768]}, {'float': [768]}],
            [{'float': [1, 128, 768]}],
        ),
    ])


def test_profile_rejects_model_tensor_gather_on_cpu():
    assert not _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
        _shape_event(
            'Gather',
            [{'float': [30522, 768]}, {'int64': [1, 128]}],
            [{'float': [1, 128, 768]}],
        ),
    ])


def test_profile_rejects_untyped_shape_operator_on_cpu():
    assert not _dml_profile_has_only_control_cpu_ops([
        _event('DmlExecutionProvider', 'MatMul'),
        _event('CPUExecutionProvider', 'Gather'),
    ])
