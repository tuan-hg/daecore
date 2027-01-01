"""The code on the public page for programs, exactly as a reader copies it."""
from __future__ import annotations

import ast
import re
import textwrap

from tests.relay._support import ROOT

_BLOCKS = re.findall(r'^( *)```python\n(.*?)^\1```$', (ROOT / 'docs/programs.md').read_text(encoding='utf-8'),
                     re.DOTALL | re.MULTILINE)
PROGRAM, _SAVE = (textwrap.dedent(code) for _indent, code in _BLOCKS)
# The save stands where the page puts it: inside the first program's `async with` block.
_BLOCK = '    async with daecore() as client:\n'
SAVING = (PROGRAM[:PROGRAM.index(_BLOCK)] + _BLOCK + textwrap.indent(_SAVE, ' ' * 8)
          + PROGRAM[PROGRAM.index('\n\nsys.stdout'):])


def saved_memory() -> dict:
    """The arguments the page gives `remember`."""
    [call] = [node for node in ast.walk(ast.parse(_SAVE))
              if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'call_tool']
    tool, arguments = map(ast.literal_eval, call.args)
    assert tool == 'remember'
    return arguments
