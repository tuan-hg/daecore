"""Rebuild the packaged Ettin graph that scores correctly on Vulkan.

    python scripts/build_vulkan_scorer.py --model <model.vulkan.onnx> --output <new file>

The registered FP32 graph describes hidden positions with true/false tensors. On Vulkan the pinned
WebGPU plugin gets that mask wrong when a batch is a multiple of four tokens wide. This graph
computes the same masks from FP32 numbers and runs each layer's attention as one built-in operator.
The weights stay in the model bundle. Only the build needs the onnx package.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

LAYERS, HEADS, HEAD_WIDTH = 22, 12, 64
MICROSOFT = 'com.microsoft'


class _Rewrite:
    """The source graph's values by name, with the replacements made so far."""

    def __init__(self, graph):
        self.nodes = list(graph.node)
        self.producer = {name: node for node in self.nodes for name in node.output}
        self.readers: dict[str, list] = {}
        for node in self.nodes:
            for name in node.input:
                self.readers.setdefault(name, []).append(node)
        self.count = 0

    def add(self, operation, inputs, outputs, *, domain='', **attributes):
        from onnx import helper

        node = helper.make_node(operation, inputs, outputs, name=f'daecore_{self.count}', domain=domain, **attributes)
        self.count += 1
        for name in outputs:
            self.producer[name] = node
        return outputs[0]

    def up(self, name, *operations):
        """Follow a value back through one expected chain of operators."""
        for operation in operations:
            node = self.producer[name]
            if node.op_type != operation:
                raise ValueError(f'Unexpected graph layout: {node.op_type} where {operation} was expected')
            name = node.input[0]
        return name

    def reaches(self, name, ancestor):
        pending, seen = [name], set()
        while pending:
            name = pending.pop()
            if name == ancestor:
                return True
            if name in self.producer and name not in seen:
                seen.add(name)
                pending.extend(self.producer[name].input)
        return False

    def reader(self, name, operation):
        node, = self.readers[name]
        if node.op_type != operation:
            raise ValueError(f'Unexpected graph layout: {node.op_type} where {operation} was expected')
        return node


def _masks(rewrite: _Rewrite, distance: str) -> None:
    """Every value is 0 for a visible position or -65504 for a hidden one, as in the source graph."""
    add = rewrite.add
    add('Cast', ['attention_mask'], ['daecore_real'], to=1)
    add('Sub', ['daecore_one', 'daecore_real'], ['daecore_padding_row'])
    add('Unsqueeze', ['daecore_padding_row', 'daecore_mask_axes'], ['daecore_padding'])
    add('Sub', [distance, 'daecore_window'], ['daecore_beyond'])
    add('Clip', ['daecore_beyond', 'daecore_zero', 'daecore_one'], ['daecore_far'])
    add('Max', ['daecore_padding', 'daecore_far'], ['daecore_local'])
    add('Mul', ['daecore_local', 'daecore_hidden'], ['daecore_local_mask'])
    # The attention operator requires a square mask, so spread the padding over every row.
    add('Mul', ['daecore_far', 'daecore_zero'], ['daecore_square'])
    add('Max', ['daecore_padding', 'daecore_square'], ['daecore_global'])
    add('Mul', ['daecore_global', 'daecore_hidden'], ['daecore_global_mask'])


def _attention(rewrite: _Rewrite, softmax, layer: int, masks: dict[str, str]) -> None:
    add, producer = rewrite.add, rewrite.producer
    biased = producer[softmax.input[0]]
    product = producer[rewrite.up(softmax.input[0], 'Add', 'Mul')]
    if product.op_type != 'MatMul' or biased.input[1] not in masks:
        raise ValueError('Unexpected attention layout')
    # (batch, tokens, 3, 12, 64) -> slices -> transposed query, key and value.
    query = rewrite.up(product.input[0], 'Cast', 'Add', 'Mul', 'Cast', 'Transpose', 'Squeeze', 'Slice')
    key = rewrite.up(product.input[1], 'Transpose', 'Cast', 'Add', 'Mul', 'Cast', 'Transpose', 'Squeeze', 'Slice')
    values = rewrite.reader(softmax.output[0], 'MatMul')
    value = rewrite.up(values.input[1], 'Transpose', 'Squeeze', 'Slice')
    if not query == key == value:
        raise ValueError('Unexpected attention inputs')
    joined = rewrite.up(query, 'Reshape')
    result = rewrite.reader(rewrite.reader(values.output[0], 'Transpose').output[0], 'Reshape')

    name = f'daecore_layer_{layer}_'
    add('Split', [joined], [name + part for part in ('query', 'key', 'value')], axis=-1, num_outputs=3)
    for part in ('query', 'key'):
        item = f'{name}{part}_'
        # Keep the source graph's two products, sign and sum, so the rounding is unchanged.
        add('Reshape', [name + part, 'daecore_heads'], [item + 'heads'])
        add('Split', [item + 'heads'], [item + 'first', item + 'second'], axis=-1, num_outputs=2)
        add('Neg', [item + 'second'], [item + 'negative'])
        add('Concat', [item + 'negative', item + 'first'], [item + 'swapped'], axis=-1)
        add('Mul', [item + 'heads', 'daecore_cosine'], [item + 'cosine'])
        add('Mul', [item + 'swapped', 'daecore_sine'], [item + 'sine'])
        add('Add', [item + 'cosine', item + 'sine'], [item + 'sum'])
        add('Reshape', [item + 'sum', 'daecore_joined'], [item + 'rotated'])
    # An explicit scale of 1/8 keeps the source graph's scaling of the scores.
    add('MultiHeadAttention',
        [name + 'query_rotated', name + 'key_rotated', name + 'value', '', '', masks[biased.input[1]]],
        [result.output[0]], domain=MICROSOFT, num_heads=HEADS, scale=HEAD_WIDTH ** -0.5)


def _live(graph, producer) -> None:
    """Keep what the score reads, in order, with the recorded shapes that let the runtime reuse buffers."""
    used, emitted, ordered = set(), set(), []
    pending = [(result.name, False) for result in graph.output]
    while pending:
        name, ready = pending.pop()
        node = producer.get(name)
        if ready:
            if node.output[0] not in emitted:
                emitted.update(node.output)
                ordered.append(node)
        elif name and name not in used:
            used.add(name)
            if node is not None:
                pending.append((name, True))
                pending.extend((item, False) for item in reversed(node.input))
    for field, kept in ((graph.node, ordered),
                        (graph.value_info, [v for v in graph.value_info if v.name in emitted]),
                        (graph.initializer, [v for v in graph.initializer if v.name in used])):
        del field[:]
        field.extend(kept)
    # The exporter attaches training-machine paths and stack traces to every node.
    for node in graph.node:
        node.ClearField('metadata_props')


def corrected_graph(source: bytes) -> bytes:
    """The packaged graph, derived only from the registered export."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    from daecore.inference.vulkan_scorer import SOURCE_SHA256

    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError('Not the registered Vulkan graph. Requalify the scorer before building for another one.')
    model = onnx.load_model_from_string(source)
    graph = model.graph
    rewrite = _Rewrite(graph)

    # |row - column| in FP32, just before the source graph casts it back to integers for a comparison.
    distance, = [node.output[0] for node in rewrite.nodes if node.op_type == 'Abs']
    # Only the local mask compares distances.
    masks = {node.output[0]: 'daecore_local_mask' if rewrite.reaches(node.input[0], distance) else 'daecore_global_mask'
             for node in rewrite.nodes if node.op_type == 'Where'}
    if sorted(masks.values()) != ['daecore_global_mask', 'daecore_local_mask']:
        raise ValueError('Unexpected attention masks')
    _masks(rewrite, distance)
    for operation, name in (('Cos', 'daecore_cosine'), ('Sin', 'daecore_sine')):
        node, = [node for node in rewrite.nodes if node.op_type == operation]
        rewrite.add('Unsqueeze', [node.output[0], 'daecore_head_axis'], [name])

    attentions = [node for node in rewrite.nodes if node.op_type == 'Softmax']
    if len(attentions) != LAYERS:
        raise ValueError('Unexpected layer count')
    for layer, softmax in enumerate(attentions):
        _attention(rewrite, softmax, layer, masks)

    for name, value in {'daecore_zero': np.float32(0), 'daecore_one': np.float32(1),
                        'daecore_window': np.float32(64), 'daecore_hidden': np.float32(-65504),
                        'daecore_mask_axes': np.array([1, 2], np.int64), 'daecore_head_axis': np.array([2], np.int64),
                        'daecore_heads': np.array([0, 0, HEADS, HEAD_WIDTH], np.int64),
                        'daecore_joined': np.array([0, 0, HEADS * HEAD_WIDTH], np.int64)}.items():
        graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))
    _live(graph, rewrite.producer)
    if any(node.op_type in {'Softmax', 'Where', 'And', 'GatherND'} for node in graph.node):
        raise ValueError('The source masks are still in use')
    model.opset_import.append(helper.make_opsetid(MICROSOFT, 1))
    return model.SerializeToString(deterministic=True)


def main() -> None:
    from daecore.inference.vulkan_scorer import GRAPH_SHA256

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    data = corrected_graph(options.model.read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    print(len(data), digest)
    with options.output.open('xb') as stream:
        stream.write(data)
    if digest != GRAPH_SHA256:
        raise SystemExit('This differs from the packaged graph. Repeat the score comparison before shipping it.')


if __name__ == '__main__':
    main()
