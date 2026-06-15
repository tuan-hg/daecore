"""Every in-package `.embed(...)` call must embed in-process (`parallel=None`).

fastembed's spawn-method worker pool re-imports fastembed in a fresh process
and resolves the model name against fastembed's BUILT-IN registry. A custom
encoder registered at runtime via ``TextEmbedding.add_custom_model`` (the
gte-modernbert path in ``inference/model_registry``) is invisible to that
worker, so any embed call that passes ``parallel >= 1`` with a non-small batch
raises ``Model ... is not supported in OnnxTextEmbedding`` inside the worker —
and a worker that dies mid-embed deadlocks the parent (the ``daecore refresh``
hang that left the live index empty). No call site uses ``parallel > 1``, so a
single worker buys zero data-parallelism; in-process is both correct and faster.

This guard scans the working-tree source (conftest pins ``daecore`` to
``src/``) so re-introducing ``parallel=1`` — or any non-None literal — on an
embed call fails here before it can ship.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import daecore


def _embed_calls_with_literal_parallel() -> list[tuple[Path, int, object]]:
    """Every ``.embed(...)`` call in the daecore package that passes
    ``parallel=`` as a literal constant, as (file, lineno, value)."""
    pkg = Path(daecore.__file__).resolve().parent
    found: list[tuple[Path, int, object]] = []
    for py in sorted(pkg.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "embed"):
                continue
            for kw in node.keywords:
                if kw.arg == "parallel" and isinstance(kw.value, ast.Constant):
                    found.append((py, node.lineno, kw.value.value))
    return found


class EmbedParallelInProcessTests(unittest.TestCase):
    def test_no_embed_call_spawns_a_worker(self) -> None:
        offenders = [
            f"{py.name}:{lineno} parallel={value!r}"
            for py, lineno, value in _embed_calls_with_literal_parallel()
            if value is not None
        ]
        self.assertEqual(
            offenders,
            [],
            "embed() calls must pass parallel=None (in-process). A non-None "
            "parallel spawns a fastembed worker that can't see a runtime-"
            "registered custom encoder (gte) and can deadlock on worker death. "
            f"Offending sites: {offenders}",
        )

    def test_guard_is_not_vacuous(self) -> None:
        # Anti-tautology: the invariant above passes vacuously if the scan
        # finds no embed calls at all (broken path, renamed method, moved
        # package). Pin a floor on the number of explicit parallel=None calls.
        # Six sites were converted (indexer x4, lifecycle drainer,
        # conflict_signals); floor at 5 tolerates one consolidation but fails
        # if the in-process pins wholesale disappear.
        none_calls = [
            t for t in _embed_calls_with_literal_parallel() if t[2] is None
        ]
        self.assertGreaterEqual(
            len(none_calls),
            5,
            "expected >=5 explicit `.embed(parallel=None)` sites; found "
            f"{len(none_calls)} — the source scan may be broken or the "
            "in-process pins were removed.",
        )


if __name__ == "__main__":
    unittest.main()
