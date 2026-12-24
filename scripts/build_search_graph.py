"""Rebuild the packaged graph that runs the search model on CUDA in fewer steps.

    python scripts/build_search_graph.py --model <model.onnx> --output <new file>

The registered export spells out every normalization, rotation and activation as single sums and products, and each of
them reads and writes whole arrays on the GPU. ONNX Runtime has one operator for each, so this graph uses those. The
weights stay in the model bundle. Only the build needs the onnx package.

The matrix products, and what lies between them, run in half precision, as the bundle stores the weights. The running sum
over the layers reaches 157,000 and would overflow there, so it stays in full precision, as do the masks, the softmax and
the pooling.

Pass the digest of a new export and the graph's new digest to daecore.inference.search_graph only after the ranking
gate: the vectors differ from the export's by up to 0.002 in a number.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from graph_rewrite import Rewrite, keep_live

LAYERS, HEADS, HEAD_WIDTH = 24, 3, 256
EPSILON = 9.999999974752427e-07
MICROSOFT = 'com.microsoft'
# ONNX's numbers for the two precisions.
FULL, HALF = 1, 10


def _half(rewrite: Rewrite, value: str) -> str:
    return rewrite.add('Cast', [value], [f'{value}_half'], to=HALF)


def _full(rewrite: Rewrite, value: str) -> str:
    return rewrite.add('Cast', [value], [f'{value}_full'], to=FULL)


def _stored(rewrite: Rewrite, weight: str) -> str:
    """A learned matrix in half precision, before the step that widens it for the export."""
    return rewrite.up(weight, 'Cast')


def _normalize(rewrite: Rewrite, value: str, export: str, name: str = '', *, half: bool = False) -> str:
    """Normalize ``value`` as the export normalizes its own ``export``, with the scale learned there."""
    root = rewrite.down(export, 'Pow', 'ReduceMean', 'Add', 'Sqrt', 'Reciprocal', 'Mul')
    scale, = (item for item in rewrite.reader(root, 'Mul').input if item != root)
    if half:
        scale = _half(rewrite, scale)
    return rewrite.add('SimplifiedLayerNormalization', [value, scale], [name or f'{export}_normalized'],
                       axis=-1, epsilon=EPSILON, stash_type=1)


def _normalized(rewrite: Rewrite, export: str) -> str:
    return rewrite.down(export, 'Pow', 'ReduceMean', 'Add', 'Sqrt', 'Reciprocal', 'Mul', 'Mul')


def _positions(rewrite: Rewrite) -> None:
    """The sizes of a batch and the place of each token, counted for the three query heads that follow one another."""
    add = rewrite.add
    add('Shape', ['attention_mask'], ['daecore_batch'], start=0, end=1)
    add('Shape', ['attention_mask'], ['daecore_tokens'], start=1, end=2)
    add('Mul', ['daecore_tokens', 'daecore_heads'], ['daecore_rows'])
    add('Squeeze', ['daecore_rows'], ['daecore_end'])
    add('Range', ['daecore_zero', 'daecore_end', 'daecore_one'], ['daecore_range'])
    add('Div', ['daecore_range', 'daecore_heads'], ['daecore_places'])
    add('Concat', ['daecore_batch', 'daecore_rows'], ['daecore_places_shape'], axis=0)
    add('Expand', ['daecore_places', 'daecore_places_shape'], ['daecore_query_places'])
    # The operator reads its table by position, and the table must be as long as the rows.
    add('Unsqueeze', ['daecore_range', 'daecore_front'], ['daecore_row'])
    add('Cast', ['daecore_row'], ['daecore_steps'], to=1)
    # Scores hold one row for each token and head. The mask is the same for the heads of a token.
    add('Concat', ['daecore_batch', 'daecore_tokens', 'daecore_single', 'daecore_tokens'], ['daecore_mask_shape'], axis=0)
    add('Concat', ['daecore_batch', 'daecore_tokens', 'daecore_heads', 'daecore_tokens'], ['daecore_split_shape'], axis=0)
    add('Concat', ['daecore_batch', 'daecore_rows', 'daecore_tokens'], ['daecore_joined_shape'], axis=0)


def _angles(rewrite: Rewrite, frequencies: str) -> list[str]:
    """Cosine and sine for every position, from the export's frequencies."""
    name = f'daecore_{frequencies}_'
    rewrite.add('MatMul', [frequencies, 'daecore_steps'], [name + 'columns'])
    rewrite.add('Transpose', [name + 'columns'], [name + 'angles'], perm=[0, 2, 1])
    tables = (rewrite.add('Squeeze', [rewrite.add(part, [name + 'angles'], [name + part]), 'daecore_first'],
                          [name + part + '_table']) for part in ('Cos', 'Sin'))
    return [_half(rewrite, table) for table in tables]


def _attention(rewrite: Rewrite, softmax, export: str, hidden: str, shared: dict) -> str:
    """Three query heads share one key and one value head, so the queries follow one another along the text."""
    add, producer = rewrite.add, rewrite.producer
    query, key, value = (node for node in rewrite.readers[_normalized(rewrite, export)] if node.op_type == 'MatMul')
    queries, keys = (rewrite.down(node.output[0], 'Reshape', 'Transpose') for node in (query, key))
    mask = producer[softmax.input[0]].input[1]
    turned, = (node for node in rewrite.readers[_normalized(rewrite, queries)] if node.op_type == 'Mul')
    frequencies = rewrite.up(turned.input[1], 'Unsqueeze', 'Cos', 'Concat', 'Transpose', 'MatMul')
    if frequencies not in shared:
        shared[frequencies] = _angles(rewrite, frequencies)
    if mask not in shared:
        shared[mask] = add('Reshape', [mask, 'daecore_mask_shape'], [f'daecore_{mask}'])

    name, inner = f'daecore_{softmax.output[0]}_', _half(rewrite, _normalize(rewrite, hidden, export))
    for part, node in (('query', query), ('key', key), ('value', value)):
        add('MatMul', [inner, _stored(rewrite, node.input[1])], [name + part])
    add('Reshape', [name + 'query', 'daecore_stacked'], [name + 'rows'])
    for part, source, places in (('rows', queries, 'daecore_query_places'), ('key', keys, 'daecore_first')):
        add('RotaryEmbedding', [_normalize(rewrite, name + part, source, half=True), places, *shared[frequencies]],
            [name + part + '_turned'], domain=MICROSOFT)
    add('FusedMatMul', [name + 'rows_turned', name + 'key_turned'], [name + 'scores'], domain=MICROSOFT, transB=1,
        alpha=HEAD_WIDTH ** -0.5)
    add('Reshape', [_full(rewrite, name + 'scores'), 'daecore_split_shape'], [name + 'split'])
    add('Add', [name + 'split', shared[mask]], [name + 'masked'])
    add('Softmax', [name + 'masked'], [name + 'shares'], axis=-1)
    add('Reshape', [name + 'shares', 'daecore_joined_shape'], [name + 'joined'])
    add('MatMul', [_half(rewrite, name + 'joined'), name + 'value'], [name + 'mixed'])
    add('Reshape', [name + 'mixed', 'daecore_flat'], [name + 'flat'])
    output = rewrite.reader(rewrite.down(softmax.output[0], 'MatMul', 'Transpose', 'Reshape'), 'MatMul')
    add('MatMul', [name + 'flat', _stored(rewrite, output.input[1])], [name + 'output'])
    return _normalize(rewrite, _full(rewrite, name + 'output'), output.output[0])


def _feed_forward(rewrite: Rewrite, export: str, hidden: str) -> str:
    add, name = rewrite.add, f'daecore_{export}_'
    inner = _half(rewrite, _normalize(rewrite, hidden, export))
    wide, gate = sorted((node for node in rewrite.readers[_normalized(rewrite, export)] if node.op_type == 'MatMul'),
                        key=lambda node: len(rewrite.readers[node.output[0]]), reverse=True)
    down = rewrite.reader(rewrite.down(gate.output[0], 'Mul'), 'MatMul')
    add('MatMul', [inner, _stored(rewrite, wide.input[1])], [name + 'wide'])
    add('FastGelu', [name + 'wide'], [name + 'active'], domain=MICROSOFT)
    add('MatMul', [inner, _stored(rewrite, gate.input[1])], [name + 'gate'])
    add('Mul', [name + 'active', name + 'gate'], [name + 'gated'])
    add('MatMul', [name + 'gated', _stored(rewrite, down.input[1])], [name + 'output'])
    return _normalize(rewrite, _full(rewrite, name + 'output'), down.output[0])


def _pooling(rewrite: Rewrite) -> None:
    """Add up tokens and squares as matrix products. ONNX Runtime calls NVIDIA's cuDNN for its reductions, and nothing
    else here needs that library."""
    add = rewrite.add
    total, count = (node for node in rewrite.nodes if node.op_type == 'ReduceSum')
    length, = (node for node in rewrite.nodes if node.op_type == 'ReduceL2')
    values, shown = rewrite.producer[total.input[0]].input
    if count.input[0] != shown:
        raise ValueError('Unexpected pooling layout')
    add('Transpose', [shown], ['daecore_shown'], perm=[0, 2, 1])
    # A shown token counts one, so its square does too.
    for node, column in ((total, values), (count, shown)):
        product = add('MatMul', ['daecore_shown', column], [f'daecore_{node.output[0]}'])
        add('Squeeze', [product, 'daecore_single'], [node.output[0]])
    row, column = (add('Unsqueeze', [length.input[0], axis], [f'daecore_length_{part}'])
                   for part, axis in (('row', 'daecore_single'), ('column', 'daecore_last')))
    add('Squeeze', [add('MatMul', [row, column], ['daecore_squares']), 'daecore_single'], ['daecore_square'])
    add('Sqrt', ['daecore_square'], [length.output[0]])


def _summed(rewrite: Rewrite, export: str, hidden: str, change: str) -> tuple[str, str]:
    """Add one part's change to the running values. Returns the new sum and the export's name for it."""
    following = rewrite.down(export, 'Add')
    return rewrite.add('Add', [hidden, change], [f'daecore_{following}']), following


def combined_graph(source: bytes) -> bytes:
    """The packaged graph, derived only from the registered export."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    from daecore.inference import word_table
    from daecore.inference.search_graph import SOURCE_SHA256

    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError('Not the registered search model. Pass the ranking gate again before building for another one.')
    # The lookup in the word table already runs apart from the GPU's steps.
    _lookup, steps = word_table.divided(source)
    model = onnx.load_model_from_string(steps)
    graph = model.graph
    rewrite = Rewrite(graph)
    _positions(rewrite)
    attentions = [node for node in rewrite.nodes if node.op_type == 'Softmax']
    if len(attentions) != LAYERS:
        raise ValueError('Unexpected layer count')
    export = hidden = rewrite.down(word_table.ROWS, 'Mul')
    shared: dict = {}
    for softmax in attentions:
        hidden, export = _summed(rewrite, export, hidden, _attention(rewrite, softmax, export, hidden, shared))
        hidden, export = _summed(rewrite, export, hidden, _feed_forward(rewrite, export, hidden))
    # The pooling reads this value.
    _normalize(rewrite, hidden, export, _normalized(rewrite, export))
    _pooling(rewrite)

    for name, value in {'daecore_zero': 0, 'daecore_one': 1, 'daecore_heads': [HEADS], 'daecore_single': [1],
                        'daecore_last': [2], 'daecore_first': [0], 'daecore_front': [0, 1],
                        'daecore_stacked': [0, -1, HEAD_WIDTH], 'daecore_flat': [0, -1, HEADS * HEAD_WIDTH]}.items():
        graph.initializer.append(numpy_helper.from_array(np.array(value, np.int64), name))
    keep_live(graph, rewrite.producer)
    single = {'Pow', 'Tanh', 'Reciprocal', 'Neg', 'ReduceMean', 'ReduceSum', 'ReduceL2'}
    if any(node.op_type in single for node in graph.node):
        raise ValueError('The graph still holds single steps of the export')
    model.opset_import.append(helper.make_opsetid(MICROSOFT, 1))
    return model.SerializeToString(deterministic=True)


def main() -> None:
    from daecore.inference.search_graph import GRAPH_SHA256

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    data = combined_graph(options.model.read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    print(len(data), digest)
    with options.output.open('xb') as stream:
        stream.write(data)
    if digest != GRAPH_SHA256:
        raise SystemExit('This differs from the packaged graph. Repeat the ranking gate before shipping it.')


if __name__ == '__main__':
    main()
