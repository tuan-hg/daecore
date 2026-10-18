"""Plain, pipe-safe CLI data emitters.

Human-facing status, progress, and diagnostics belong to :mod:`daecore.term`.
These helpers mark the complementary path: records and best-effort serialized
data written without styling or terminal-dependent behavior.
"""
from __future__ import annotations

import json
import sys
from typing import Any, TextIO


def emit(
    value: object = "",
    *,
    stream: TextIO | None = None,
    end: str = "\n",
    flush: bool = False,
) -> None:
    """Write one plain value with print-compatible stream controls."""
    from daecore.term.safety import safe_text

    print(safe_text(value), file=stream if stream is not None else sys.stdout, end=end, flush=flush)


def emit_json(value: Any, *, stream: TextIO | None = None) -> None:
    """Write stable, indented JSON without adding terminal chrome."""
    rendered = json.dumps(value, indent=2, sort_keys=True)
    if stream is None or stream is sys.stdout:
        from daecore.cli.machine import result_started

        result_started()
    emit(rendered, stream=stream)


__all__ = ["emit", "emit_json"]
