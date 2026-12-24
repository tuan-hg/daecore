"""The size a parsed XML or HTML tree may have before a reader walks it."""
from __future__ import annotations

from daecore.document_extraction.limits import NESTING, XML_NODES, ExtractionLimit


def check_tree(root) -> None:
    count = 0
    pending = [(root, 1)]
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > XML_NODES or depth > NESTING:
            raise ExtractionLimit(f'document XML node or nesting limit exceeded ({XML_NODES:,} nodes, {NESTING} levels)')
        pending.extend((child, depth + 1) for child in node)
