"""Daecore loads ONNX Runtime in one place: ``daecore.inference.onnx_runtime.load``, which turns its usage events off.

An import anywhere else would leave them on, and the privacy page says that they are off. A program for another
runtime's Python cannot count on that function, because the runtime can hold an older release. Such a program imports
the library itself and turns the events off right after its imports.
"""
from __future__ import annotations

import ast
import re
import textwrap

import pytest

from tests.architecture import _census

OWNER = 'src/daecore/inference/onnx_runtime.py'
FOR_ANOTHER_RUNTIME = {'src/daecore/inference/hardware.py', 'src/daecore/inference/provider_check.py'}

_LIBRARY = re.compile(r'onnxruntime(\.|\Z)')
_IN_TEXT = re.compile(r'\b(import|from)\s+onnxruntime\b')


def _imports_it(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(_LIBRARY.match(alias.name) for alias in node.names)
    return isinstance(node, ast.ImportFrom) and not node.level and bool(_LIBRARY.match(node.module or ''))


def _turns_events_off(node: ast.AST | None) -> bool:
    call = getattr(node, 'value', None)
    return isinstance(call, ast.Call) and getattr(call.func, 'attr', '') == 'disable_telemetry_events'


def _programs(tree: ast.AST):
    """The strings that hold source code for another process. The parts of an f-string make one program."""
    parts = {id(part) for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for part in node.values}
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = ''.join(part.value if isinstance(part, ast.Constant) else '_' for part in node.values)
        else:
            text = node.value if isinstance(node, ast.Constant) and id(node) not in parts else None
        if isinstance(text, str) and _IN_TEXT.search(text):
            yield textwrap.dedent(text)


def _loads(tree: ast.AST) -> list[bool]:
    """Every place that loads the library, as whether the first statement after its imports turns the events off."""
    found = []
    for node in ast.walk(tree):
        for name in ('body', 'orelse', 'finalbody'):
            block = getattr(node, name, None)
            for at, statement in enumerate(block if isinstance(block, list) else ()):
                if _imports_it(statement):
                    after = (item for item in block[at + 1:] if not isinstance(item, ast.Import | ast.ImportFrom))
                    found.append(_turns_events_off(next(after, None)))
        if isinstance(node, ast.Call) and node.args:
            importer = getattr(node.func, 'attr', getattr(node.func, 'id', ''))
            target = getattr(node.args[0], 'value', None)
            if importer in {'import_module', '__import__'} and isinstance(target, str) and _LIBRARY.match(target):
                found.append(False)
    for program in _programs(tree):
        try:
            found += _loads(ast.parse(program))
        except SyntaxError:
            found.append(False)
    return found


def test_the_library_is_loaded_only_with_its_usage_events_turned_off():
    loads = {path.relative_to(_census.REPO).as_posix(): found for path in _census.source_python_files()
             if (found := _loads(ast.parse(path.read_text(encoding='utf-8'))))}
    assert set(loads) == {OWNER, *FOR_ANOTHER_RUNTIME}, (
        'load ONNX Runtime with daecore.inference.onnx_runtime.load(), which turns its usage events off')
    assert all(map(all, loads.values())), f'turn the events off right after the imports: {loads}'


@pytest.mark.parametrize(('code', 'found'), [
    ('import onnxruntime', [False]),
    ('def f():\n    import numpy, onnxruntime as ort\n    return ort', [False]),
    ('from onnxruntime.capi import x', [False]),
    ('try:\n    pass\nexcept ImportError:\n    from onnxruntime import x', [False]),
    ("importlib.import_module('onnxruntime')", [False]),
    ("__import__('onnxruntime.datasets')", [False]),
    ("run('import json; import onnxruntime as ort; print(ort)')", [False]),
    ("run(f'import onnxruntime\\nprint({name!r})')", [False]),
    ("run('import onnxruntime as ort; ort.disable_telemetry_events()')", [True]),
    ('import onnxruntime as ort\nimport json\nort.disable_telemetry_events()', [True]),
    ('import onnxruntime as ort\nort.InferenceSession(x)\nort.disable_telemetry_events()', [False]),
    ("import onnxruntime_ep_webgpu\n'onnxruntime' in sys.modules\nmetadata.version('onnxruntime')", []),
])
def test_the_scan_sees_every_way_to_load_the_library(code, found):
    assert _loads(ast.parse(code)) == found
