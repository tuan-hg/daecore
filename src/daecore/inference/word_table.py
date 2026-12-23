"""Leave the search model's word table in its file while a GPU runs the rest of the model.

The table holds the first vector of every token. It is two thirds of the model, and only the first step reads it. For
CUDA and Vulkan, Daecore opens the model as two sessions: that step on the CPU, where ONNX Runtime maps the table instead
of loading it, and all others on the GPU. The vectors stay the same. Metal keeps the full model until a Mac has been
measured.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from daecore.runtime_contracts import runtime_mode_for_provider

# The one export this was checked with. Any other file opens unchanged.
MODEL = 'model.onnx'
MODEL_SIZE = 4392411
MODEL_SHA256 = '04eb85c8ab0991122030856f246f4f9cb922a7c61c3045b8978a32df5d1cb4d3'
TABLE, TABLE_BYTES = 'backbone.embed_tokens.weight', 262144 * 768 * 4
TOKENS, ROWS = 'input_ids', 'embedding'

# The system may have dropped the file from its cache. One reader then waits for the disk row by row, 2 to 3 seconds for
# 384 passages. This many together took 0.4, and they are not slower when the file is cached.
READERS = 16

# Field numbers of ONNX's own format: the graph in a model, then the parts of a graph.
_GRAPH = 7
_NODE, _INITIALIZER, _INPUT, _OUTPUT, _VALUE_INFO = 1, 5, 11, 12, 13


def stays_in_file(path: Path, provider: str) -> bool:
    return (runtime_mode_for_provider(provider) in {'cuda', 'vulkan'} and path.name == MODEL and path.is_file()
            and path.stat().st_size == MODEL_SIZE
            and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256)


def bytes_in_file(path: Path, provider: str) -> int:
    """How much of this model's file a session on this device never loads."""
    return TABLE_BYTES if stays_in_file(path, provider) else 0


class DividedSession:
    """The two sessions behind the inputs and outputs of the full model."""

    def __init__(self, lookup, others):
        self._lookup, self._others = lookup, others

    def get_inputs(self):
        [tokens] = self._lookup.get_inputs()
        return [tokens if item.name == ROWS else item for item in self._others.get_inputs()]

    def run(self, output_names, feeds, run_options=None):
        [rows] = self._lookup.run([ROWS], {TOKENS: feeds[TOKENS]})
        kept = {name: value for name, value in feeds.items() if name != TOKENS}
        return self._others.run(output_names, {ROWS: rows, **kept}, run_options)

    def __getattr__(self, name: str):
        return getattr(self._others, name)


def divided(model: bytes) -> tuple[bytes, bytes]:
    """The lookup alone, and all other steps with the rows as an input in place of the token ids."""
    fields = list(_fields(model))
    around = b''.join(whole for number, _, whole in fields if number != _GRAPH)
    graphs = _divided_graph(next(content for number, content, _ in fields if number == _GRAPH))
    lookup, others = (around + _field(_GRAPH, graph) for graph in graphs)
    return lookup, others


def _divided_graph(graph: bytes) -> tuple[bytes, bytes]:
    fields = list(_fields(graph))
    # The graph already describes the rows, as a value between two steps.
    rows = next(content for number, content, _ in fields if number == _VALUE_INFO and _names(content, ROWS))
    lookup, others = [_field(_OUTPUT, rows)], []
    for number, content, whole in fields:
        if number in {_NODE, _INITIALIZER} and TABLE.encode() in content:
            lookup.append(whole)
        elif number == _INPUT and _names(content, TOKENS):
            lookup.append(whole)
            others.append(_field(_INPUT, rows))
        elif content is not rows:
            others.append(whole)
    return b''.join(lookup), b''.join(others)


def _names(value_info: bytes, name: str) -> bool:
    return next(_fields(value_info))[1] == name.encode()


def _fields(message: bytes):
    """Each field of a protobuf message: its number, its content and all of its bytes."""
    at = 0
    while at < len(message):
        start = at
        key, at = _number(message, at)
        # A plain number ends here. Everything else in these messages is a length and that many bytes.
        length, at = _number(message, at)
        if key & 7 not in {0, 2}:
            raise ValueError('unexpected field in the search model graph')
        end = at + length if key & 7 == 2 else at
        yield key >> 3, message[at:end], message[start:end]
        at = end


def _number(message: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = message[at]
        value |= (byte & 0x7F) << shift
        at += 1
        if byte < 0x80:
            return value, at
        shift += 7


def _field(number: int, content: bytes) -> bytes:
    return _encoded(number << 3 | 2) + _encoded(len(content)) + content


def _encoded(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


__all__ = ['READERS', 'DividedSession', 'bytes_in_file', 'divided', 'stays_in_file']
