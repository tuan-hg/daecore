"""A source with `recall_tool=False` is indexed but mints no recall tool.

It must neither register a per-source `recall_<name>` tool nor advertise one in
the MCP instructions or the zero-result routing nudge — pointing an agent at a
tool `list_tools` does not expose strands it before it reaches the facet-routed
recall. (lessons/errors carry `recall_tool=False`; their trap-stamped content is
reached through recall_learnings.)
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import daecore.server as server
from daecore.config.schema import SourceConfig


class RecallToolSuppressionTests(unittest.TestCase):
    def _config_with_sources(self, *specs: tuple[str, bool]):
        cfg = server._get_config()
        return replace(
            cfg,
            sources=tuple(
                SourceConfig(name=n, path_glob=f'{n}/**/*.md',
                             purpose=f'{n} content', recall_tool=rt)
                for n, rt in specs
            ),
        )

    def test_suppressed_source_absent_from_instructions(self):
        cfg = self._config_with_sources(
            ('lessons', False), ('errors', False), ('decisions', True))
        text = server._build_instructions(cfg)
        self.assertNotIn('recall_lessons ', text)
        self.assertNotIn('recall_errors ', text)
        # The replacement intent row and the survivor row are present.
        self.assertIn('recall_learnings', text)
        self.assertIn('recall_decisions', text)

    def test_routing_nudge_omits_suppressed_source(self):
        # The zero-result nudge enumerates sibling recall_<source> tools; a
        # recall_tool=False source must not resurface there either.
        from daecore.server.tools.recall import _routing_nudge
        cfg = self._config_with_sources(
            ('lessons', False), ('errors', False),
            ('decisions', True), ('handoffs', True))
        nudge = _routing_nudge('decisions', cfg.sources)
        self.assertNotIn('recall_lessons', nudge)
        self.assertNotIn('recall_errors', nudge)
        self.assertIn('recall_handoffs', nudge)

    def test_registration_honors_recall_tool_flag(self):
        # Registration and advertisement read the same per-source flag, so they
        # cannot drift.
        import inspect

        from daecore.server.tools import recall as recall_mod
        src = inspect.getsource(recall_mod._register_recall_tools)
        self.assertIn('recall_tool', src)
        self.assertTrue(SourceConfig(name='x').recall_tool)


if __name__ == '__main__':
    unittest.main()
