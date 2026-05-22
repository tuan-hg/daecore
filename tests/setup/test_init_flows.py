"""Tests for :mod:`daecore.setup.init_flows`.

The scaffold flow is invoked by ``daecore init --auto`` when the target
repo has too few markdown files for auto-detect to produce a useful
config. Pin three contracts:

  - Writes the expected docs + daecore.toml in ``no_prompt`` mode.
  - Refuses to overwrite existing files unless ``force`` is set.
  - The generated TOML produces a valid ``daecore.toml`` schema with one
    ``[[sources]]`` block per chosen category.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.init_flows import (  # noqa: E402
    _scaffold_daecore_toml_for_starters,
    run_scaffold_flow,
)


class TestRunScaffoldFlowDefaults:
    def test_no_prompt_writes_default_categories(self, tmp_path, capsys):
        rc = run_scaffold_flow(tmp_path, no_prompt=True, force=False)
        assert rc == 0
        docs = tmp_path / 'docs'
        assert docs.is_dir()
        # Default categories per the module
        for cat in ('lessons', 'decisions', 'how-to'):
            assert (docs / f'{cat}.md').exists()
        toml = tmp_path / 'daecore.toml'
        assert toml.exists()
        content = toml.read_text(encoding='utf-8')
        assert 'schema_version = 1' in content
        # The how-to category sanitizes the hyphen for source name
        assert 'name = "how_to"' in content

    def test_no_prompt_prints_next_steps_and_mcp_snippet(self, tmp_path, capsys):
        run_scaffold_flow(tmp_path, no_prompt=True, force=False)
        out = capsys.readouterr().out
        assert 'Next:' in out
        assert '`daecore setup`' in out
        assert '`daecore refresh`' in out
        assert '.mcp.json' in out
        assert 'daecore-mcp' in out


class TestRunScaffoldFlowOverwriteSafety:
    def test_skips_existing_doc_without_force(self, tmp_path, capsys):
        docs = tmp_path / 'docs'
        docs.mkdir()
        custom = docs / 'lessons.md'
        custom.write_text('# my real notes', encoding='utf-8')

        run_scaffold_flow(tmp_path, no_prompt=True, force=False)
        # Custom content preserved
        assert custom.read_text(encoding='utf-8') == '# my real notes'
        out = capsys.readouterr().out
        assert 'skipped docs/lessons.md' in out

    def test_overwrites_existing_doc_with_force(self, tmp_path):
        docs = tmp_path / 'docs'
        docs.mkdir()
        existing = docs / 'lessons.md'
        existing.write_text('# my real notes', encoding='utf-8')

        run_scaffold_flow(tmp_path, no_prompt=True, force=True)
        # Starter content replaced the custom note
        assert '# my real notes' not in existing.read_text(encoding='utf-8')

    def test_skips_existing_toml_without_force(self, tmp_path, capsys):
        toml = tmp_path / 'daecore.toml'
        toml.write_text('# preexisting custom config\n', encoding='utf-8')

        run_scaffold_flow(tmp_path, no_prompt=True, force=False)
        assert toml.read_text(encoding='utf-8') == '# preexisting custom config\n'
        out = capsys.readouterr().out
        assert 'skipped daecore.toml' in out


class TestScaffoldTomlGeneration:
    def test_single_category(self):
        toml = _scaffold_daecore_toml_for_starters(['lessons'])
        assert 'name = "lessons"' in toml
        assert 'path = "docs/lessons.md"' in toml
        assert 'parser =' in toml

    def test_hyphenated_category_is_sanitized(self):
        toml = _scaffold_daecore_toml_for_starters(['how-to'])
        # Source name must be a-z0-9_; how-to becomes how_to.
        assert 'name = "how_to"' in toml
        # Path keeps the hyphenated filename — that's the real disk name.
        assert 'path = "docs/how-to.md"' in toml

    def test_multiple_categories_emit_distinct_sources(self):
        toml = _scaffold_daecore_toml_for_starters(['lessons', 'decisions', 'how-to'])
        # Count only the table-header lines, not the comment reference at the top.
        header_lines = [
            line for line in toml.splitlines()
            if line.strip() == '[[sources]]'
        ]
        assert len(header_lines) == 3

    def test_emits_graph_disabled_block(self):
        # Scaffold mode defers graph until the user has real content.
        toml = _scaffold_daecore_toml_for_starters(['lessons'])
        assert '[graph]' in toml
        assert 'enabled = false' in toml

    def test_emits_fusion_defaults(self):
        toml = _scaffold_daecore_toml_for_starters(['lessons'])
        assert '[fusion]' in toml
        assert 'mode = "rrf"' in toml

    def test_generated_toml_parses_as_load_config(self, tmp_path):
        """End-to-end: the generated TOML survives a real `load_config` round-trip."""
        try:
            from daecore.config import load_config
        except Exception:
            pytest.skip('config module not importable in this env')

        # Build a small target dir with a docs/ + generated daecore.toml
        run_scaffold_flow(tmp_path, no_prompt=True, force=False)
        cfg = load_config(tmp_path / 'daecore.toml')
        assert len(cfg.sources) == 3  # lessons, decisions, how_to
        names = {s.name for s in cfg.sources}
        assert names == {'lessons', 'decisions', 'how_to'}
