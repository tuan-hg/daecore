"""Advertisement and registration must agree on retired tool names.

A source named `lessons` or `errors` must neither register the retired
`recall_<name>` tool nor advertise it in the MCP instructions — an
instruction row pointing at a tool that list_tools does not expose strands
the agent before it reaches recall_learnings.
"""
from __future__ import annotations

import unittest
from dataclasses import replace

import daecore.server as server
from daecore.config.schema import SourceConfig


class RetiredToolAdvertisementTests(unittest.TestCase):
    def _config_with_sources(self, *names: str):
        cfg = server._get_config()
        return replace(
            cfg,
            sources=tuple(
                SourceConfig(name=n, path_glob=f'{n}/**/*.md', purpose=f'{n} content')
                for n in names
            ),
        )

    def test_retired_names_absent_from_instructions(self):
        cfg = self._config_with_sources('lessons', 'errors', 'decisions')
        text = server._build_instructions(cfg)
        self.assertNotIn('recall_lessons ', text)
        self.assertNotIn('recall_errors ', text)
        # The replacement intent row and the survivor row are present.
        self.assertIn('recall_learnings', text)
        self.assertIn('recall_decisions', text)

    def test_routing_nudge_omits_retired_names(self):
        # The zero-result nudge enumerates sibling recall_<source> tools; a
        # source named lessons/errors must not resurface there either.
        from daecore.server.tools.recall import _routing_nudge
        cfg = self._config_with_sources('lessons', 'errors', 'decisions', 'handoffs')
        nudge = _routing_nudge('decisions', cfg.sources)
        self.assertNotIn('recall_lessons', nudge)
        self.assertNotIn('recall_errors', nudge)
        self.assertIn('recall_handoffs', nudge)

    def test_registration_and_advertisement_share_one_authority(self):
        from daecore.server.tools import recall as recall_mod
        import inspect
        src = inspect.getsource(recall_mod._register_recall_tools)
        self.assertIn('RETIRED_TOOL_NAMES', src)
        self.assertEqual(
            server.RETIRED_TOOL_NAMES, frozenset({'recall_lessons', 'recall_errors'}),
        )


if __name__ == '__main__':
    unittest.main()
