"""Shared steps of the builders that derive a packaged model graph from a registered export."""
from __future__ import annotations


class Rewrite:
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

    def down(self, name, *operations):
        """Follow a value forward through its one reader of each expected operator."""
        for operation in operations:
            node, = [node for node in self.readers[name] if node.op_type == operation]
            name, = node.output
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


def keep_live(graph, producer) -> None:
    """Keep what the output reads, in order, with the recorded shapes that let the runtime reuse buffers."""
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
