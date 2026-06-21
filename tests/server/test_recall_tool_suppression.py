"""A source with `recall_tool=False` is indexed but mints no recall tool.

It must neither register a per-source `recall_<name>` tool nor advertise one in
the MCP instructions or the zero-result routing nudge — pointing an agent at a
tool `list_tools` does not expose strands it before it reaches the facet-routed
recall. (lessons/errors and archive siblings are trap-shaped; their content is
reached through recall_learnings.)
"""
from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

import daecore.server as server
from daecore.config.schema import SourceConfig


class RecallToolSuppressionTests(unittest.TestCase):
    def _config_with_sources(self, *specs):
        cfg = server._get_config()
        return replace(
            cfg,
            sources=tuple(
                self._source_from_spec(spec)
                for spec in specs
            ),
        )

    def _source_from_spec(self, spec):
        if len(spec) == 2:
            name, recall_tool = spec
            parser = 'auto'
        else:
            name, recall_tool, parser = spec
        return SourceConfig(
            name=name,
            path_glob=f'{name}/**/*.md',
            parser=parser,
            purpose=f'{name} content',
            recall_tool=recall_tool,
        )

    def test_suppressed_source_absent_from_instructions(self):
        cfg = self._config_with_sources(
            ('lessons', False), ('errors', False), ('decisions', True))
        text = server._build_instructions(cfg)
        self.assertNotIn('recall_' + 'lessons ', text)
        self.assertNotIn('recall_' + 'errors ', text)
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
        self.assertNotIn('recall_' + 'lessons', nudge)
        self.assertNotIn('recall_' + 'errors', nudge)
        self.assertIn('recall_handoffs', nudge)

    def test_registration_honors_recall_tool_flag(self):
        # Registration and advertisement read the same per-source flag, so they
        # cannot drift.
        from daecore.server.tools import recall as recall_mod

        cfg = self._config_with_sources(
            ('custom_notes', False),
            ('handoffs', True),
        )
        registered = []

        def _tool(name=None):
            def _decorator(fn):
                registered.append(name or fn.__name__)
                return fn
            return _decorator

        old_mcp = recall_mod.mcp
        recall_mod.mcp = SimpleNamespace(tool=_tool)
        try:
            recall_mod._register_recall_tools(cfg)
        finally:
            recall_mod.mcp = old_mcp

        self.assertEqual(registered, ['recall_handoffs'])
        self.assertFalse(SourceConfig(name='x', recall_tool=False).recall_tool)

    def test_facet_covered_sources_do_not_register_even_when_enabled(self):
        # Suppression keys on TRAP_SOURCE_NAMES (canonical names lessons/errors)
        # + TRAP_BASE_SHAPES (base_shape in {dated_entries, dated_incidents}); every
        # source uses the auto parser, so the canonical lessons/errors names are
        # what suppress here.
        from daecore.server.tools import recall as recall_mod

        cfg = self._config_with_sources(
            ('lessons', True, 'auto'),
            ('errors', True, 'auto'),
            ('decisions', True),
            ('rules', True),
            ('design', True),
            ('handoffs', True),
            ('project_notes', True),
        )
        registered = []

        def _tool(name=None):
            def _decorator(fn):
                registered.append(name or fn.__name__)
                return fn
            return _decorator

        old_mcp = recall_mod.mcp
        recall_mod.mcp = SimpleNamespace(tool=_tool)
        try:
            recall_mod._register_recall_tools(cfg)
        finally:
            recall_mod.mcp = old_mcp

        self.assertEqual(registered, ['recall_handoffs', 'recall_project_notes'])

    def test_canonical_trap_names_suppressed_with_auto_parser_and_recall_tool(self):
        # Codex F2: a hand-authored config naming a source `lessons`/`errors` with
        # the default parser='auto' + recall_tool=True must NOT re-mint the retired
        # recall_lessons/recall_errors — the canonical trap logs always route
        # through recall_learnings. (Archived/renamed bullet logs are covered by
        # shape, not by an enumerated name.)
        from daecore.server.tools import recall as recall_mod

        cfg = self._config_with_sources(
            ('lessons', True, 'auto'),
            ('errors', True, 'auto'),
            ('handoffs', True, 'auto'),
        )
        registered = []

        def _tool(name=None):
            def _decorator(fn):
                registered.append(name or fn.__name__)
                return fn
            return _decorator

        old_mcp = recall_mod.mcp
        recall_mod.mcp = SimpleNamespace(tool=_tool)
        try:
            recall_mod._register_recall_tools(cfg)
        finally:
            recall_mod.mcp = old_mcp

        self.assertEqual(registered, ['recall_handoffs'])

    def test_instructions_and_nudge_omit_facet_covered_enabled_sources(self):
        # FLAGGED (Rule D): parser values changed to 'auto'; suppression still fires
        # via TRAP_SOURCE_NAMES for the canonical lessons/errors names.
        from daecore.server.tools.recall import _routing_nudge

        cfg = self._config_with_sources(
            ('lessons', True, 'auto'),
            ('errors', True, 'auto'),
            ('decisions', True),
            ('rules', True),
            ('design', True),
            ('handoffs', True),
            ('project_notes', True),
        )

        instructions = server._build_instructions(cfg)
        nudge = _routing_nudge('project_notes', cfg.sources)

        for retired in (
            'recall_' + 'lessons:',
            'recall_' + 'errors:',
            'recall_decisions:',
            'recall_rules:',
            'recall_design:',
        ):
            self.assertNotIn(retired, instructions)
            self.assertNotIn(retired, nudge)
        self.assertIn('recall_handoffs', instructions)
        self.assertIn('recall_handoffs', nudge)


if __name__ == '__main__':
    unittest.main()
