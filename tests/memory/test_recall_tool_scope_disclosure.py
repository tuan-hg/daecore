"""Regression guard for the per-source ``recall_*`` scope-limitation disclosure.

The strict-scope filter applies to generated-memory recall but NOT to
per-source canonical recalls. Operators discover this only via the
docstring on each generated ``recall_<source>`` tool, so the disclosure
must survive future docstring edits.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _stub_sqlite_vec() -> None:
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_sqlite_vec()

from daecore.server.tools.recall import _make_recall_tool  # noqa: E402


def _fake_source(name: str) -> object:
    return types.SimpleNamespace(
        name=name,
        purpose='',
        examples=(),
        parser='auto',
        reconstitute=False,
    )


class TestScopeDisclosureInDocstring(unittest.TestCase):
    def test_recall_handoffs_docstring_mentions_scope_and_limitations_doc(self):
        tool = _make_recall_tool(_fake_source('handoffs'), all_sources=())
        ds = tool.__doc__ or ''
        self.assertIn('scope', ds.lower())
        self.assertIn('LIMITATIONS.md', ds)

    def test_custom_source_docstring_mentions_scope_and_limitations_doc(self):
        tool = _make_recall_tool(_fake_source('project_notes'), all_sources=())
        ds = tool.__doc__ or ''
        self.assertIn('scope', ds.lower())
        self.assertIn('LIMITATIONS.md', ds)

    def test_disclosure_uses_strict_scope_label(self):
        tool = _make_recall_tool(_fake_source('decisions'), all_sources=())
        ds = tool.__doc__ or ''
        self.assertIn('strict-scope', ds.lower())


if __name__ == '__main__':
    unittest.main()
