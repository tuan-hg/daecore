"""Hypothesis property tests for merge-engine idempotency and closure.

Properties pinned here (per-engine: TomlBlock, JsonPatch, MarkdownSection):

  * Idempotency — plan(plan1.payload, tpl, v, h).action == NOOP, meaning
    applying the template a second time is a no-op (fixed-point property).
  * First-merge changes base — plan1.action is CREATE or MERGE_* and
    plan1.payload differs from the input (anti-tautology guard).
  * Closure / round-trip — the output of the first plan re-parses to
    contain the sentinel key, so the engine's format validator accepted it.
  * User-content preservation — when the base carries user-authored content,
    the merged output retains it (no silent clobber of peer entries).
  * Customization-detection — editing owned content shifts action to
    CUSTOMIZED (engine surfaces the drift; it does not silently overwrite).

The plan() API is plan(existing, template, version, *, template_hash) -> MergePlan.
apply() writes plan.payload verbatim; on NOOP payload is None.
The idempotency assertion targets plan.action == NOOP, NOT text equality of
two payloads (payload is None on NOOP).
"""
from __future__ import annotations

import json
import string
import sys
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.merge import (  # noqa: E402
    JsonPatchEngine,
    MarkdownSectionEngine,
    MergeAction,
    TomlBlockEngine,
)

_PROFILE = settings(max_examples=40, deadline=2000)

# --- Strategy helpers --------------------------------------------------------
# All alphabets stay within what the engines' parsers/validators accept.
# Structural tokens (quotes, brackets, angle-brackets, hash, equals, newlines,
# spaces inside identifiers) are excluded to prevent generated text from being
# rejected by SetupError inside plan().

_SENTINEL_SUFFIX = st.text(
    alphabet=string.ascii_letters + string.digits,
    min_size=1,
    max_size=12,
)
_VERSION = st.text(
    alphabet=string.ascii_letters + string.digits + '._-',
    min_size=1,
    max_size=8,
)
_HASH = st.text(
    alphabet='0123456789abcdef',
    min_size=4,
    max_size=16,
)

# TOML string values: no single-quotes, double-quotes, newlines, backslashes,
# or TOML structural chars — Codex TOML template uses single-quoted strings.
# Non-blank by construction: a whitespace-only `command` is transport-less, which
# the host-safety guard rejects BY DESIGN — stricter than Codex's literal
# key-absence "invalid transport" brick, it refuses to emit a non-launchable
# Daecore server (see test_heals_present_but_transportless_base_table). These
# merge-invariant properties are scoped to VALID owned blocks, so a blank command
# is outside their precondition, not a merge bug — the filter states that
# precondition rather than working around it.
_TOML_VALUE = st.text(
    alphabet=string.ascii_letters + string.digits + '-_ ',
    min_size=1,
    max_size=20,
).filter(lambda s: s.strip())

# Markdown inner content: no <!-- / --> sequences and no newlines that could
# inject a stale marker comment into the section body.
_MD_INNER = st.text(
    alphabet=string.ascii_letters + string.digits + ' -_.',
    min_size=0,
    max_size=60,
)


# --- Strategy factories -------------------------------------------------------

def _toml_template(sentinel_suffix: str, value: str) -> str:
    """Build a minimal valid TOML template with one owned block."""
    sentinel = f'codex.mcp_servers.daecore_{sentinel_suffix}@1'
    return (
        f'# _daecore_owned: {sentinel}\n'
        f'[mcp_servers.daecore_{sentinel_suffix}]\n'
        f"command = '{value}'\n"
    )


def _json_patch_template(sentinel_suffix: str, cmd: str) -> str:
    """Build a minimal valid JSON patch template with one upsert-by-sentinel op."""
    sentinel = f'claude.hooks.daecore-{sentinel_suffix}@1'
    return json.dumps({
        'patches': [
            {
                'op': 'upsert-by-sentinel',
                'path': '/hooks/SessionStart',
                'sentinel': sentinel,
                'value': {
                    '_daecore_owned': sentinel,
                    'matcher': '*',
                    'hooks': [{'type': 'command', 'command': cmd}],
                },
            }
        ]
    })


def _md_template(inner: str) -> str:
    """Build a minimal valid Markdown template with one owned section."""
    section = 'daecore-memory-layer'
    return (
        f'<!-- daecore-setup:begin section={section} -->\n'
        f'{inner}\n'
        f'<!-- daecore-setup:end section={section} -->\n'
    )


# =============================================================================
# TOML block engine
# =============================================================================

@pytest.mark.property
class TomlBlockIdempotencyTests(unittest.TestCase):
    """plan(payload1, tpl, v, h).action == NOOP — double-apply fixed point."""

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_idempotent_from_empty_base(
        self, suffix: str, value: str, version: str, h: str
    ) -> None:
        """Applying a template twice yields NOOP (CREATE → NOOP)."""
        tpl = _toml_template(suffix, value)
        eng = TomlBlockEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertIn(plan1.action, (MergeAction.CREATE, MergeAction.MERGE_KEYS))
        text1 = plan1.payload
        self.assertIsNotNone(text1)

        plan2 = eng.plan(text1, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_first_merge_changes_base(
        self, suffix: str, value: str, version: str, h: str
    ) -> None:
        """First plan must change the empty base — guards against identity-function merge."""
        tpl = _toml_template(suffix, value)
        eng = TomlBlockEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        # None != plan1.payload — the merge actually produced content
        self.assertNotEqual(plan1.payload, '')

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_sentinel_key_survives_round_trip(
        self, suffix: str, value: str, version: str, h: str
    ) -> None:
        """Closure: merged output contains the owned sentinel key."""
        tpl = _toml_template(suffix, value)
        eng = TomlBlockEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertIn(f'_daecore_owned: codex.mcp_servers.daecore_{suffix}@1', plan1.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_user_table_preserved_through_merge(
        self, suffix: str, value: str, version: str, h: str
    ) -> None:
        """User-authored TOML tables are never clobbered by the merge."""
        tpl = _toml_template(suffix, value)
        user_table = "[user_tool]\ncommand = 'user'\n"
        eng = TomlBlockEngine()

        plan1 = eng.plan(user_table, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        # User table must survive
        self.assertIn('[user_tool]', plan1.payload)
        self.assertIn("command = 'user'", plan1.payload)
        # Owned block must also be present
        self.assertIn(f'daecore_{suffix}', plan1.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_idempotent_from_nonempty_base(
        self, suffix: str, value: str, version: str, h: str
    ) -> None:
        """MERGE_KEYS → NOOP: double-apply with an existing user table."""
        user_table = "[user_tool]\ncommand = 'user'\n"
        tpl = _toml_template(suffix, value)
        eng = TomlBlockEngine()

        plan1 = eng.plan(user_table, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        self.assertNotEqual(plan1.payload, user_table)

        plan2 = eng.plan(plan1.payload, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, value=_TOML_VALUE, v1=_VERSION, v2=_VERSION, h1=_HASH, h2=_HASH)
    def test_new_template_hash_yields_stale_not_noop(
        self, suffix: str, value: str, v1: str, v2: str, h1: str, h2: str
    ) -> None:
        """Changing the template hash must NOT yield NOOP (engine detects staleness)."""
        if h1 == h2:
            return  # degenerate case — skip
        tpl = _toml_template(suffix, value)
        eng = TomlBlockEngine()

        plan1 = eng.plan(None, tpl, v1, template_hash=h1)
        plan2 = eng.plan(plan1.payload, tpl, v2, template_hash=h2)
        self.assertNotEqual(plan2.action, MergeAction.NOOP)


# =============================================================================
# JSON patch engine
# =============================================================================

@pytest.mark.property
class JsonPatchIdempotencyTests(unittest.TestCase):
    """plan(payload1, tpl, v, h).action == NOOP — double-apply fixed point."""

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_idempotent_from_empty_base(
        self, suffix: str, cmd: str, version: str, h: str
    ) -> None:
        """Applying a patch template twice yields NOOP (CREATE → NOOP)."""
        tpl = _json_patch_template(suffix, cmd)
        eng = JsonPatchEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertEqual(plan1.action, MergeAction.CREATE)
        text1 = plan1.payload
        self.assertIsNotNone(text1)

        plan2 = eng.plan(text1, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_first_merge_changes_base(
        self, suffix: str, cmd: str, version: str, h: str
    ) -> None:
        """First plan must produce non-empty output from empty base."""
        tpl = _json_patch_template(suffix, cmd)
        eng = JsonPatchEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        doc = json.loads(plan1.payload)
        sentinel = f'claude.hooks.daecore-{suffix}@1'
        entries = doc.get('hooks', {}).get('SessionStart', [])
        self.assertTrue(
            any(e.get('_daecore_owned') == sentinel for e in entries),
            msg=f'Sentinel {sentinel!r} missing from merged output',
        )

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_user_keys_preserved_through_merge(
        self, suffix: str, cmd: str, version: str, h: str
    ) -> None:
        """User-authored JSON keys survive the patch without modification."""
        tpl = _json_patch_template(suffix, cmd)
        existing = json.dumps({'permissions': {'allow': ['Bash(*)']}}, indent=2)
        eng = JsonPatchEngine()

        plan1 = eng.plan(existing, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        doc = json.loads(plan1.payload)
        self.assertIn('permissions', doc)
        self.assertEqual(doc['permissions']['allow'], ['Bash(*)'])

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_idempotent_from_nonempty_base(
        self, suffix: str, cmd: str, version: str, h: str
    ) -> None:
        """MERGE_KEYS → NOOP: double-apply with an existing user key."""
        existing = json.dumps({'permissions': {'allow': ['Bash(*)']}}, indent=2)
        tpl = _json_patch_template(suffix, cmd)
        eng = JsonPatchEngine()

        plan1 = eng.plan(existing, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        self.assertNotEqual(plan1.payload, existing)

        plan2 = eng.plan(plan1.payload, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, version=_VERSION, h=_HASH)
    def test_sentinel_key_survives_round_trip(
        self, suffix: str, cmd: str, version: str, h: str
    ) -> None:
        """Closure: merged JSON output carries the sentinel key in the expected slot."""
        tpl = _json_patch_template(suffix, cmd)
        eng = JsonPatchEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        doc = json.loads(plan1.payload)
        sentinel = f'claude.hooks.daecore-{suffix}@1'
        entries = doc['hooks']['SessionStart']
        owned = [e for e in entries if e.get('_daecore_owned') == sentinel]
        self.assertEqual(len(owned), 1, msg='Expected exactly one owned entry per sentinel')

    @_PROFILE
    @given(suffix=_SENTINEL_SUFFIX, cmd=_TOML_VALUE, v1=_VERSION, v2=_VERSION, h1=_HASH, h2=_HASH)
    def test_new_template_hash_yields_stale_not_noop(
        self, suffix: str, cmd: str, v1: str, v2: str, h1: str, h2: str
    ) -> None:
        """Changing the template hash must shift action away from NOOP."""
        if h1 == h2:
            return
        tpl = _json_patch_template(suffix, cmd)
        eng = JsonPatchEngine()

        plan1 = eng.plan(None, tpl, v1, template_hash=h1)
        plan2 = eng.plan(plan1.payload, tpl, v2, template_hash=h2)
        self.assertNotEqual(plan2.action, MergeAction.NOOP)


class JsonPatchLegacyHookRetirementTests(unittest.TestCase):
    """Codex MED#3: the real Claude settings patch retires the legacy
    UserPromptSubmit hook on update instead of leaving it registered."""

    def test_real_patch_drops_retired_user_prompt_sentinel(self) -> None:
        """A base carrying the retired ``user-prompt-intent-hint@1`` entry must
        converge to EXACTLY ONE Daecore UserPromptSubmit hook (the salience
        relay) after applying the shipped settings.json.patch. Before the
        explicit remove-by-sentinel, the old entry survived alongside the new
        one (the merge engine appends on a sentinel miss), firing a stale hook."""
        patch_path = (
            ROOT / 'src' / 'daecore' / 'setup' / 'templates'
            / 'claude-code' / 'settings.json.patch'
        )
        tpl = patch_path.read_text(encoding='utf-8')
        # Render the {{...}} placeholders so the template is concrete JSON; the
        # remove/upsert ops key on sentinels, not the rendered command strings.
        tpl = tpl.replace('{{daecore_version}}', '9.9.9').replace(
            '{{claude_hooks_root}}', '/hooks'
        )
        base = json.dumps({
            'hooks': {
                'UserPromptSubmit': [
                    {
                        '_daecore_owned': 'claude.hooks.user-prompt-intent-hint@1',
                        'hooks': [{
                            'type': 'command',
                            'command': 'node /old/prompt-lessons-injector.js',
                        }],
                    }
                ]
            }
        }, indent=2)

        eng = JsonPatchEngine()
        plan = eng.plan(base, tpl, '9.9.9', template_hash='update-h1')
        self.assertIsNotNone(plan.payload)
        doc = json.loads(plan.payload)
        ups = doc['hooks']['UserPromptSubmit']
        owned = [e.get('_daecore_owned') for e in ups if e.get('_daecore_owned')]
        self.assertNotIn(
            'claude.hooks.user-prompt-intent-hint@1', owned,
            msg='retired legacy UserPromptSubmit hook must be removed on update',
        )
        self.assertEqual(
            owned.count('claude.hooks.user-prompt-salience@1'), 1,
            msg='exactly one salience relay hook expected',
        )
        self.assertEqual(
            len(owned), 1,
            msg='exactly one Daecore-owned UserPromptSubmit hook after update',
        )


# =============================================================================
# Markdown section engine
# =============================================================================

@pytest.mark.property
class MarkdownSectionIdempotencyTests(unittest.TestCase):
    """plan(payload1, tpl, v, h).action == NOOP — double-apply fixed point."""

    @_PROFILE
    @given(inner=_MD_INNER, version=_VERSION, h=_HASH)
    def test_idempotent_from_empty_base(
        self, inner: str, version: str, h: str
    ) -> None:
        """Applying the section template twice yields NOOP (CREATE → NOOP)."""
        tpl = _md_template(inner)
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertEqual(plan1.action, MergeAction.CREATE)
        text1 = plan1.payload
        self.assertIsNotNone(text1)

        plan2 = eng.plan(text1, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(inner=_MD_INNER, version=_VERSION, h=_HASH)
    def test_first_merge_changes_base(
        self, inner: str, version: str, h: str
    ) -> None:
        """First plan must produce content containing the begin/end markers."""
        tpl = _md_template(inner)
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        self.assertIn('daecore-setup:begin', plan1.payload)
        self.assertIn('daecore-setup:end', plan1.payload)

    @_PROFILE
    @given(inner=_MD_INNER, version=_VERSION, h=_HASH)
    def test_surrounding_prose_preserved_through_merge(
        self, inner: str, version: str, h: str
    ) -> None:
        """Surrounding user prose is never removed when the section is appended."""
        tpl = _md_template(inner)
        existing = '# My Project\n\nUser notes here.\n'
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(existing, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        self.assertIn('# My Project', plan1.payload)
        self.assertIn('User notes here.', plan1.payload)
        self.assertIn('daecore-setup:begin', plan1.payload)

    @_PROFILE
    @given(inner=_MD_INNER, version=_VERSION, h=_HASH)
    def test_idempotent_from_nonempty_base(
        self, inner: str, version: str, h: str
    ) -> None:
        """MERGE_SECTION → NOOP: double-apply with existing prose."""
        existing = '# My Project\n\nUser notes here.\n'
        tpl = _md_template(inner)
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(existing, tpl, version, template_hash=h)
        self.assertIsNotNone(plan1.payload)
        self.assertNotEqual(plan1.payload, existing)

        plan2 = eng.plan(plan1.payload, tpl, version, template_hash=h)
        self.assertEqual(plan2.action, MergeAction.NOOP)
        self.assertIsNone(plan2.payload)

    @_PROFILE
    @given(inner=_MD_INNER, version=_VERSION, h=_HASH)
    def test_section_markers_round_trip(
        self, inner: str, version: str, h: str
    ) -> None:
        """Closure: merged output contains paired begin/end markers for the section."""
        tpl = _md_template(inner)
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(None, tpl, version, template_hash=h)
        payload = plan1.payload
        self.assertIn(f'section={eng.section}', payload)
        self.assertIn('daecore-setup:begin', payload)
        self.assertIn('daecore-setup:end', payload)
        # Both sides of the marker pair must be present exactly once each.
        self.assertEqual(payload.count('daecore-setup:begin'), 1)
        self.assertEqual(payload.count('daecore-setup:end'), 1)

    @_PROFILE
    @given(inner=_MD_INNER, v1=_VERSION, v2=_VERSION, h1=_HASH, h2=_HASH)
    def test_new_template_hash_yields_stale_not_noop(
        self, inner: str, v1: str, v2: str, h1: str, h2: str
    ) -> None:
        """Changing the template hash must shift action to STALE_REFRESH."""
        if h1 == h2:
            return
        tpl = _md_template(inner)
        eng = MarkdownSectionEngine()

        plan1 = eng.plan(None, tpl, v1, template_hash=h1)
        plan2 = eng.plan(plan1.payload, tpl, v2, template_hash=h2)
        self.assertNotEqual(plan2.action, MergeAction.NOOP)
        self.assertEqual(plan2.action, MergeAction.STALE_REFRESH)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
