"""Unit coverage for the four merge engines under `daecore.setup.merge`.

Every engine is tested across the six setup-merge action paths:
CREATE, MERGE_SECTION / MERGE_KEYS, NOOP, STALE_REFRESH, CUSTOMIZED.
"""
from __future__ import annotations

import copy
import json
import os
import tomllib

import pytest

from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import MergeAction, SetupError
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from tests._helpers.setup_targets import on_disk

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

MD_TEMPLATE = (
    '<!-- daecore-setup:begin section=daecore-continuity -->\n'
    '## Daecore\nintent table\n'
    '<!-- daecore-setup:end section=daecore-continuity -->\n'
)


class MarkdownSectionTests:
    """Section-marker upsert preserves surrounding prose and detects edits."""

    def test_create_when_file_absent(self):
        plan = MarkdownSectionEngine().plan(
            None, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22'
        )
        assert plan.action == MergeAction.CREATE
        assert '## Daecore' in plan.payload

    def test_merge_section_preserves_existing_prose(self):
        existing = '# Project\n\nSurrounding text.\n'
        plan = MarkdownSectionEngine().plan(
            existing, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22'
        )
        assert plan.action == MergeAction.MERGE_SECTION
        assert '# Project' in plan.payload
        assert 'Surrounding text.' in plan.payload

    def test_noop_after_install(self, tmp_path):
        eng = MarkdownSectionEngine()
        plan = eng.plan(None, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'AGENTS.md'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         MD_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.NOOP

    def test_an_edit_inside_the_section_is_restored(self, tmp_path):
        eng = MarkdownSectionEngine()
        plan = eng.plan(None, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'AGENTS.md'
        eng.apply(target, plan, preimage=on_disk(target))
        edited = target.read_text(encoding='utf-8').replace('intent table', 'USER EDIT')
        plan2 = eng.plan(edited, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.STALE_REFRESH and plan2.is_writable
        assert 'USER EDIT' not in plan2.payload and 'intent table' in plan2.payload

    def test_STALE_REFRESH_on_new_template_hash(self, tmp_path):
        eng = MarkdownSectionEngine()
        plan = eng.plan(None, MD_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'AGENTS.md'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         MD_TEMPLATE, '1.0.1', template_hash='NEWHASH1')
        assert plan2.action == MergeAction.STALE_REFRESH


JSON_PATCH = json.dumps({
    'patches': [
        {
            'op': 'upsert-by-sentinel',
            'path': '/hooks/SessionStart',
            'sentinel': 's@1',
            'value': {
                '_daecore_owned': 's@1',
                'matcher': '*',
                'hooks': [{'type': 'command', 'command': 'node x.js'}],
            },
        }
    ]
})

JSON_ORDERED_PATCH = json.dumps({
    'patches': [
        {
            'op': 'upsert-by-sentinel',
            'path': '/hooks/SessionStart',
            'sentinel': 'first@1',
            'value': {
                '_daecore_owned': 'first@1',
                'hooks': [{'type': 'command', 'command': 'node first.js'}],
            },
        },
        {
            'op': 'upsert-by-sentinel',
            'path': '/hooks/SessionStart',
            'sentinel': 'second@1',
            'value': {
                '_daecore_owned': 'second@1',
                'hooks': [{'type': 'command', 'command': 'node second.js'}],
            },
        },
    ],
})


def _render_test_json(doc):
    return json.dumps(doc, indent=2, sort_keys=True) + '\n'


class JsonPatchTests:
    """Sentinel-aware patches upsert without disturbing adjacent user keys."""

    def test_create_when_settings_absent(self):
        plan = JsonPatchEngine().plan(None, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.CREATE
        assert '"s@1"' in plan.payload

    def test_ensure_value_adds_required_host_schema_without_owning_it(self):
        patch = json.dumps({
            'patches': [
                {
                    'op': 'ensure-value',
                    'path': '/version',
                    'sentinel': 'cursor.hooks.schema@1',
                    'value': 1,
                },
                json.loads(JSON_PATCH)['patches'][0],
            ],
        })

        plan = JsonPatchEngine().plan(None, patch, '1.0.0', template_hash='h1')
        doc = json.loads(plan.payload)

        assert doc['version'] == 1
        with pytest.raises(SetupError, match='must equal'):
            JsonPatchEngine().plan(
                json.dumps({'version': 2}),
                patch,
                '1.0.0',
                template_hash='h1',
            )

    @pytest.mark.parametrize('existing', [True, False])
    def test_ensure_value_distinguishes_json_booleans_from_numbers(self, existing):
        expected = 1 if existing else 0
        patch = json.dumps({
            'patches': [{
                'op': 'ensure-value',
                'path': '/version',
                'sentinel': 'cursor.hooks.schema@1',
                'value': expected,
            }],
        })

        with pytest.raises(SetupError, match='must equal'):
            JsonPatchEngine().plan(
                json.dumps({'version': existing}),
                patch,
                '1.0.0',
                template_hash='h1',
            )

    def test_merge_preserves_user_keys(self):
        existing = json.dumps({'permissions': {'allow': ['*']}}, indent=2)
        plan = JsonPatchEngine().plan(existing, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.MERGE_KEYS
        assert 'permissions' in plan.payload
        assert 's@1' in plan.payload

    def test_adopts_single_legacy_plain_entry(self):
        existing = json.dumps({
            'hooks': {
                'SessionStart': [
                    {
                        'matcher': '*',
                        'hooks': [{'type': 'command', 'command': 'node x.js'}],
                    },
                ],
            },
        }, indent=2)

        plan = JsonPatchEngine().plan(existing, JSON_PATCH, '1.0.0', template_hash='aa11bb22')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 's@1'

    def test_removes_exact_legacy_peer_when_owned_entry_exists(self):
        plain = {
            'matcher': '*',
            'hooks': [{'type': 'command', 'command': 'node x.js'}],
        }
        owned = {
            '_daecore_owned': 's@1',
            'matcher': '*',
            'hooks': [{'type': 'command', 'command': 'node x.js'}],
        }
        existing = json.dumps({'hooks': {'SessionStart': [plain, owned]}}, indent=2)

        plan = JsonPatchEngine().plan(existing, JSON_PATCH, '1.0.0', template_hash='aa11bb22')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 's@1'

    def test_collapses_duplicate_owned_entries(self):
        owned = {
            '_daecore_owned': 's@1',
            'matcher': '*',
            'hooks': [{'type': 'command', 'command': 'node x.js'}],
        }
        existing = json.dumps({'hooks': {'SessionStart': [owned, owned]}}, indent=2)

        plan = JsonPatchEngine().plan(existing, JSON_PATCH, '1.0.0', template_hash='aa11bb22')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 's@1'

    def test_multiple_legacy_equivalent_entries_all_collapse_to_owned_entry(self):
        """Canonical-identity matching is unambiguous by construction — the
        script path in the incoming value is Daecore's own, so any number
        of pre-existing entries that resolve to it are stale re-encodings
        of the same hook, not coincidental look-alikes. All of them adopt
        into the single owned entry rather than being left alongside it."""
        plain = {
            'matcher': '*',
            'hooks': [{'type': 'command', 'command': 'node x.js'}],
        }
        existing = json.dumps({
            'hooks': {'SessionStart': [plain, plain]},
        }, indent=2)

        plan = JsonPatchEngine().plan(existing, JSON_PATCH, '1.0.0', template_hash='aa11bb22')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 's@1'

    def test_noop_round_trip(self, tmp_path):
        eng = JsonPatchEngine()
        plan = eng.plan(None, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'settings.json'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.NOOP

    def test_an_edited_owned_entry_is_restored(self, tmp_path):
        eng = JsonPatchEngine()
        plan = eng.plan(None, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'settings.json'
        eng.apply(target, plan, preimage=on_disk(target))
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['hooks']['SessionStart'][0]['hooks'][0]['command'] = 'node EDITED.js'
        edited = json.dumps(doc, indent=2)
        plan2 = eng.plan(edited, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.STALE_REFRESH and plan2.is_writable
        assert 'node EDITED.js' not in plan2.payload

    def test_unowned_array_neighbors_do_not_change_owned_plan(self, tmp_path):
        eng = JsonPatchEngine()
        user_a = {'hooks': [{'type': 'command', 'command': 'node user-a.js'}]}
        user_b = {'hooks': [{'type': 'command', 'command': 'node user-b.js'}]}
        initial = json.dumps({'hooks': {'SessionStart': [user_a, user_b]}})
        target = tmp_path / 'settings.json'
        eng.apply(
            target,
            eng.plan(initial, JSON_ORDERED_PATCH, '1.0.0', template_hash='h1'),
            preimage=on_disk(target),
        )
        installed = json.loads(target.read_text(encoding='utf-8'))

        variants = []
        removed = copy.deepcopy(installed)
        removed['hooks']['SessionStart'].pop(0)
        variants.append(removed)
        inserted = copy.deepcopy(installed)
        inserted['hooks']['SessionStart'].insert(
            3,
            {'hooks': [{'type': 'command', 'command': 'node plugin.js'}]},
        )
        variants.append(inserted)
        moved = copy.deepcopy(installed)
        moved['hooks']['SessionStart'].insert(
            3,
            moved['hooks']['SessionStart'].pop(0),
        )
        variants.append(moved)

        for variant in variants:
            plan = eng.plan(
                _render_test_json(variant),
                JSON_ORDERED_PATCH,
                '1.0.0',
                template_hash='h1',
            )
            assert plan.action == MergeAction.NOOP
            assert plan.payload is None

    def test_unowned_neighbor_with_foreign_json_formatting_is_noop(self, tmp_path):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(
            target,
            eng.plan(None, JSON_ORDERED_PATCH, '1.0.0', template_hash='h1'),
            preimage=on_disk(target),
        )
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['hooks']['SessionStart'].insert(
            1,
            {'hooks': [{'type': 'command', 'command': 'node plugin.js'}]},
        )
        plugin_rendered = json.dumps(doc, indent=4)

        plan = eng.plan(
            plugin_rendered,
            JSON_ORDERED_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.NOOP
        assert plan.payload is None

    def test_nonsemantic_marker_matching_current_patch_is_one_time_stale(self, tmp_path):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, JSON_PATCH, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['_daecore_setup_content_hash'] = 'nonsemantic'

        plan = eng.plan(
            _render_test_json(doc),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        eng.apply(target, plan, preimage=on_disk(target))
        assert eng.plan(
            target.read_text(encoding='utf-8'),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        ).action == MergeAction.NOOP

    def test_owned_entry_moved_to_wrong_event_is_restored(self, tmp_path):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, JSON_PATCH, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        doc = json.loads(target.read_text(encoding='utf-8'))
        owned = doc['hooks']['SessionStart'].pop(0)
        doc['hooks']['Stop'] = [owned]

        plan = eng.plan(
            _render_test_json(doc),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.STALE_REFRESH

    def test_missing_owned_entry_is_restored(self, tmp_path):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, JSON_PATCH, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['hooks']['SessionStart'].clear()

        plan = eng.plan(
            _render_test_json(doc),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.STALE_REFRESH

    def test_duplicate_owned_entry_is_restored(self, tmp_path):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, JSON_PATCH, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['hooks']['SessionStart'].append(
            copy.deepcopy(doc['hooks']['SessionStart'][0]),
        )

        plan = eng.plan(
            _render_test_json(doc),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.STALE_REFRESH

    def test_owned_order_change_is_restored_and_payload_converges(self, tmp_path):
        eng = JsonPatchEngine()
        patches = json.loads(JSON_ORDERED_PATCH)['patches']
        first = patches[0]['value']
        second = patches[1]['value']
        user = {'hooks': [{'type': 'command', 'command': 'node user.js'}]}
        initial = json.dumps({'hooks': {'SessionStart': [first, user, second]}})
        target = tmp_path / 'settings.json'
        eng.apply(
            target,
            eng.plan(initial, JSON_ORDERED_PATCH, '1.0.0', template_hash='h1'),
            preimage=on_disk(target),
        )
        doc = json.loads(target.read_text(encoding='utf-8'))
        entries = doc['hooks']['SessionStart']
        entries[0], entries[2] = entries[2], entries[0]

        plan = eng.plan(
            _render_test_json(doc),
            JSON_ORDERED_PATCH,
            '1.0.0',
            template_hash='h1',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        proposed_entries = json.loads(plan.payload)['hooks']['SessionStart']
        assert [entry.get('_daecore_owned') for entry in proposed_entries] == [
            'first@1',
            None,
            'second@1',
        ]
        assert proposed_entries[1] == user

        eng.apply(target, plan, preimage=on_disk(target))
        assert eng.plan(
            target.read_text(encoding='utf-8'),
            JSON_ORDERED_PATCH,
            '1.0.0',
            template_hash='h1',
        ).action == MergeAction.NOOP

    def test_stale_on_template_hash_change(self, tmp_path):
        eng = JsonPatchEngine()
        plan = eng.plan(None, JSON_PATCH, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'settings.json'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         JSON_PATCH, '1.0.1', template_hash='NEWHASH1')
        assert plan2.action == MergeAction.STALE_REFRESH


def _hook_upsert_patch(sentinel, command, *, path='/hooks/SessionStart', matcher=None, timeout=5):
    """Build an `upsert-by-sentinel` patch template for a single hook command.

    Module-level (not a class helper) so the legacy-encoding tests and the
    metadata-tightening tests below can share one fixture builder without
    one test class inheriting the other's test methods — a subclass here
    would make pytest collect the parent's tests a second time under the
    child's name, executing identical cases twice for zero extra signal.
    """
    value = {
        '_daecore_owned': sentinel,
        'hooks': [{'type': 'command', 'command': command, 'timeout': timeout}],
    }
    if matcher is not None:
        value['matcher'] = matcher
    return json.dumps({
        'patches': [{
            'op': 'upsert-by-sentinel',
            'path': path,
            'sentinel': sentinel,
            'value': value,
        }],
    })


class JsonPatchLegacyEncodingTests:
    """Legacy Claude-hook entries survive across setup generations under
    several different JSON encodings for the exact same invocation — an
    args-form split vs a single quoted `command` string, forward vs
    backslash path separators, and drive-letter case. The merge engine
    must recognise all of them as the same hook so an update converges
    to one owned entry instead of stacking duplicates."""

    _patch = staticmethod(_hook_upsert_patch)

    def test_command_string_vs_args_form_equivalence_removed(self):
        legacy = {
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': ['C:/Users/dev/.claude/hooks/session/daemon.js'],
                'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [legacy]}}, indent=2)
        patch = self._patch(
            'claude.hooks.daemon@1',
            'node "C:/Users/dev/.claude/hooks/session/daemon.js"',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.daemon@1'

    @pytest.mark.skipif(os.name != 'nt', reason='backslash and letter-case spellings name one file only on Windows')
    def test_forward_backslash_and_case_variants_removed(self):
        # timeout matches _patch()'s hardcoded 5 — this test is about path
        # encoding (forward/backslash/case), not metadata, so timeout is
        # held equal on both sides to isolate that dimension.
        legacy_forward = {
            'matcher': 'Agent',
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': ['C:/Users/Dev/.claude/hooks/pre/reminder.js'],
                'timeout': 5,
            }],
        }
        legacy_backslash_mixed_case = {
            'matcher': 'Agent',
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': ['c:\\USERS\\dev\\.claude\\hooks/pre/REMINDER.js'],
                'timeout': 5,
            }],
        }
        existing = json.dumps({
            'hooks': {'PreToolUse': [legacy_forward, legacy_backslash_mixed_case]},
        }, indent=2)
        patch = self._patch(
            'claude.hooks.reminder@1',
            'node "C:\\Users\\Dev\\.claude\\hooks/pre/reminder.js"',
            path='/hooks/PreToolUse',
            matcher='Agent',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['PreToolUse']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.reminder@1'

    def test_quoted_path_with_space_handled(self):
        path = 'C:\\Users\\Jane Doe\\.claude\\hooks\\prompt\\relay.js'
        legacy = {
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': [path],
                'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'UserPromptSubmit': [legacy]}}, indent=2)
        patch = self._patch(
            'claude.hooks.relay@1',
            f'node "{path}"',
            path='/hooks/UserPromptSubmit',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['UserPromptSubmit']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.relay@1'

    def test_three_pre_existing_variants_collapse_to_single_sentinel_entry(self):
        path_forward = 'C:/Users/dev/.claude/hooks/session/daemon.js'
        path_backslash = 'C:\\Users\\dev\\.claude\\hooks\\session\\daemon.js'
        legacy_args_forward = {
            'matcher': '*',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path_forward], 'timeout': 5,
            }],
        }
        legacy_args_backslash = {
            'matcher': '*',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path_backslash], 'timeout': 5,
            }],
        }
        legacy_command_string = {
            'matcher': '*',
            'hooks': [{'type': 'command', 'command': f'node "{path_backslash}"', 'timeout': 5}],
        }
        existing = json.dumps({
            'hooks': {'SessionStart': [
                legacy_args_forward, legacy_args_backslash, legacy_command_string,
            ]},
        }, indent=2)
        patch = self._patch(
            'claude.hooks.daemon@1',
            f'node "{path_backslash}"',
            matcher='*',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.daemon@1'

    def test_foreign_entry_with_similar_shape_is_not_removed(self):
        foreign = {
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': ['C:/Users/dev/.claude/hooks/session/user-authored-hook.js'],
                'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [foreign]}}, indent=2)
        patch = self._patch(
            'claude.hooks.daemon@1',
            'node "C:/Users/dev/.claude/hooks/session/daemon.js"',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 2
        assert any(e.get('_daecore_owned') == 'claude.hooks.daemon@1' for e in entries)
        assert any('_daecore_owned' not in e for e in entries)

    def test_merging_legacy_encoded_base_twice_is_idempotent(self, tmp_path):
        legacy = {
            'matcher': '*',
            'hooks': [{
                'type': 'command',
                'command': 'node',
                'args': ['C:/Users/dev/.claude/hooks/session/daemon.js'],
                'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [legacy]}}, indent=2)
        patch = self._patch(
            'claude.hooks.daemon@1',
            'node "C:\\Users\\dev\\.claude\\hooks/session/daemon.js"',
            matcher='*',
        )
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        target.write_text(existing, encoding='utf-8')

        plan1 = eng.plan(target.read_text(encoding='utf-8'), patch, '1.0.0', template_hash='h1')
        eng.apply(target, plan1, preimage=on_disk(target))
        first_pass = target.read_text(encoding='utf-8')

        plan2 = eng.plan(first_pass, patch, '1.0.0', template_hash='h1')
        assert plan2.action == MergeAction.NOOP
        assert plan2.payload is None


class JsonPatchOwnedMatcherTests:
    """`matcher`/`timeout` are intentionally excluded from identity.

    A sentinel-less peer at a Daecore-owned script path is Daecore's own
    stale registration, not user content — so the template's current
    `matcher`/`timeout` win on adoption, and same-script entries collapse
    to the single owned entry however their `matcher`/`timeout` differ.
    Only a DIFFERENT script survives. This is what lets Daecore update its
    own hooks (e.g. widen a matcher to add a tool) instead of stranding the
    old entry as a permanent double-fire.
    """

    def test_encoding_only_difference_with_shared_matcher_still_collapses(self):
        """Non-regression guard: holding `matcher` and `timeout` equal on
        both sides, an args-form vs quoted-command-string re-encoding must
        still collapse to the single owned entry — the metadata gate must
        not over-tighten the identity-based collapse this whole engine
        exists for."""
        path = 'C:/Users/dev/.claude/hooks/session/daemon.js'
        legacy_args_form = {
            'matcher': '*',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path], 'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [legacy_args_form]}}, indent=2)
        patch = _hook_upsert_patch(
            'claude.hooks.daemon@1',
            f'node "{path}"',
            matcher='*',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.daemon@1'

    def test_widened_matcher_collapses_stale_entry_template_wins(self):
        """The live PostToolUse case: a stale entry carries the old, narrower
        matcher and the template widens it (adds a tool). The stale entry is
        Daecore's own, so it collapses into the single owned entry with the
        template's wider matcher — never left behind as a double-fire."""
        path = 'C:/Users/dev/.claude/hooks/post/relay.js'
        stale_narrow = {
            'matcher': 'Edit|Write|MultiEdit|Bash|TodoWrite',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path], 'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'PostToolUse': [stale_narrow]}}, indent=2)
        patch = _hook_upsert_patch(
            'claude.hooks.posttool@1',
            f'node "{path}"',
            path='/hooks/PostToolUse',
            matcher='Edit|Write|MultiEdit|Bash|PowerShell|TodoWrite',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['PostToolUse']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.posttool@1'
        assert entries[0]['matcher'] == 'Edit|Write|MultiEdit|Bash|PowerShell|TodoWrite'

    def test_different_timeout_collapses_template_wins(self):
        """Same script, hand-tuned `timeout` on the stale entry: still
        Daecore's own hook, so it collapses to the single owned entry
        carrying the template's timeout."""
        path = 'C:/Users/dev/.claude/hooks/session/daemon.js'
        stale = {
            'matcher': '*',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path], 'timeout': 30,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [stale]}}, indent=2)
        patch = _hook_upsert_patch(
            'claude.hooks.daemon@1',
            f'node "{path}"',
            matcher='*',
            timeout=5,
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 1
        assert entries[0]['_daecore_owned'] == 'claude.hooks.daemon@1'
        assert entries[0]['hooks'][0]['timeout'] == 5

    def test_foreign_script_with_different_path_is_left_untouched(self):
        """Ownership boundary: a peer entry that invokes a DIFFERENT script
        (not the template's) never collapses — only same-script stale
        registrations are Daecore's to reassert."""
        owned_path = 'C:/Users/dev/.claude/hooks/session/daemon.js'
        foreign_path = 'C:/Users/dev/.claude/hooks/session/my-own.js'
        foreign_entry = {
            'matcher': '*',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [foreign_path], 'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'SessionStart': [foreign_entry]}}, indent=2)
        patch = _hook_upsert_patch(
            'claude.hooks.daemon@1',
            f'node "{owned_path}"',
            matcher='*',
        )

        plan = JsonPatchEngine().plan(existing, patch, '1.0.0', template_hash='h1')

        doc = json.loads(plan.payload)
        entries = doc['hooks']['SessionStart']
        assert len(entries) == 2
        assert any(
            e['hooks'][0].get('args') == [foreign_path] and '_daecore_owned' not in e
            for e in entries
        )
        assert any(e.get('_daecore_owned') == 'claude.hooks.daemon@1' for e in entries)

    def test_widened_matcher_merge_is_idempotent(self, tmp_path):
        """After the stale entry collapses, re-running setup is a NOOP — the
        owned entry is already in place and no stale peer remains."""
        path = 'C:/Users/dev/.claude/hooks/post/relay.js'
        stale_narrow = {
            'matcher': 'Edit|Write|MultiEdit|Bash|TodoWrite',
            'hooks': [{
                'type': 'command', 'command': 'node', 'args': [path], 'timeout': 5,
            }],
        }
        existing = json.dumps({'hooks': {'PostToolUse': [stale_narrow]}}, indent=2)
        patch = _hook_upsert_patch(
            'claude.hooks.posttool@1',
            f'node "{path}"',
            path='/hooks/PostToolUse',
            matcher='Edit|Write|MultiEdit|Bash|PowerShell|TodoWrite',
        )
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        target.write_text(existing, encoding='utf-8')

        plan1 = eng.plan(target.read_text(encoding='utf-8'), patch, '1.0.0', template_hash='h1')
        eng.apply(target, plan1, preimage=on_disk(target))
        first_pass = target.read_text(encoding='utf-8')
        doc1 = json.loads(first_pass)
        assert len(doc1['hooks']['PostToolUse']) == 1

        plan2 = eng.plan(first_pass, patch, '1.0.0', template_hash='h1')
        assert plan2.action == MergeAction.NOOP
        assert plan2.payload is None


MCP_KEY_PATCH = json.dumps({
    'patches': [
        {
            'op': 'upsert-by-key',
            'path': '/mcpServers/daecore',
            'sentinel': 'claude.mcp.daecore@1',
            'value': {
                '_daecore_owned': 'claude.mcp.daecore@1',
                'command': 'daecore-mcp',
                'args': [],
            },
        }
    ]
})


class JsonPatchKeyOpsTests:
    """Object-key upsert/remove for paths like `/mcpServers/daecore`.

    Companion to the array-upsert tests above; closes a packaging
    gap (Claude MCP server registration) that lived outside the existing
    array-only patch surface.
    """

    def test_upsert_by_key_creates_when_mcp_json_absent(self):
        plan = JsonPatchEngine().plan(None, MCP_KEY_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.CREATE
        doc = json.loads(plan.payload)
        assert doc['mcpServers']['daecore']['command'] == 'daecore-mcp'
        assert doc['mcpServers']['daecore']['_daecore_owned'] == 'claude.mcp.daecore@1'

    def test_upsert_by_key_preserves_sibling_mcp_servers(self):
        existing = json.dumps({
            'mcpServers': {
                'brave-search': {'command': 'cmd', 'args': ['/c', 'npx', 'brave']},
            },
        }, indent=2)
        plan = JsonPatchEngine().plan(existing, MCP_KEY_PATCH, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.MERGE_KEYS
        doc = json.loads(plan.payload)
        # Sibling intact.
        assert doc['mcpServers']['brave-search']['command'] == 'cmd'
        # Daecore added.
        assert doc['mcpServers']['daecore']['command'] == 'daecore-mcp'

    def test_upsert_by_key_replaces_a_retired_owned_sentinel(self):
        """Every marked entry belongs to the single artifact owner of this file."""
        existing = json.dumps({
            'mcpServers': {
                'daecore': {
                    '_daecore_owned': 'claude.mcp.daecore@OLDVERSION',
                    'command': 'old-binary',
                },
            },
        }, indent=2)
        plan = JsonPatchEngine().plan(
            existing, MCP_KEY_PATCH, '1.0.0', template_hash='aa11bb22',
        )
        assert plan.action is MergeAction.MERGE_KEYS
        assert json.loads(plan.payload)['mcpServers']['daecore'] == (
            json.loads(MCP_KEY_PATCH)['patches'][0]['value']
        )

    def test_remove_by_key_only_drops_owned_entry(self, tmp_path):
        """`remove-by-key` must NOT touch a peer entry that lacks the sentinel."""
        eng = JsonPatchEngine()
        plan = eng.plan(None, MCP_KEY_PATCH, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'mcp.json'
        eng.apply(target, plan, preimage=on_disk(target))
        # Now drop a user-authored peer alongside the owned entry.
        doc = json.loads(target.read_text(encoding='utf-8'))
        doc['mcpServers']['user-tool'] = {'command': 'user', 'args': []}
        target.write_text(json.dumps(doc, indent=2), encoding='utf-8')

        # Apply a remove-by-key patch.
        remove_patch = json.dumps({
            'patches': [
                {
                    'op': 'remove-by-key',
                    'path': '/mcpServers/daecore',
                    'sentinel': 'claude.mcp.daecore@1',
                }
            ]
        })
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         remove_patch, '1.0.0', template_hash='aa11bb22')
        eng.apply(target, plan2, preimage=on_disk(target))
        doc2 = json.loads(target.read_text(encoding='utf-8'))
        # Daecore entry gone.
        assert 'daecore' not in doc2['mcpServers']
        # Peer entry survives.
        assert doc2['mcpServers']['user-tool']['command'] == 'user'


TOML_TEMPLATE = (
    '# _daecore_owned: codex.mcp_servers.daecore@1\n'
    '[mcp_servers.daecore]\n'
    "command = 'py'\n"
    "args = ['x.py']\n"
)

TOML_TEMPLATE_MULTI = (
    '# _daecore_owned: codex.mcp_servers.daecore@1\n'
    '[mcp_servers.daecore]\n'
    "command = 'py'\n"
    "args = ['relay.py']\n"
    '\n'
    '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
    '[mcp_servers.daecore.env]\n'
    "DAECORE_DAEMON_PORT = '7424'\n"
)


class TomlBlockTests:
    """Sentinel-anchored block upsert; literal-string paths survive Windows."""

    def test_create_when_config_absent(self):
        plan = TomlBlockEngine().plan(None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.CREATE
        assert '[mcp_servers.daecore]' in plan.payload

    @pytest.mark.parametrize('malformed', ['[[table]', '[table]]'])
    def test_malformed_table_headers_are_rejected(self, malformed):
        template = (
            '# _daecore_owned: codex.mcp_servers.daecore@1\n'
            '[mcp_servers.daecore]\n'
            "command = 'new'\n"
        )
        existing = f"{malformed}\nvalue = 'user'\n"

        with pytest.raises(SetupError):
            TomlBlockEngine().plan(
                existing,
                template,
                '1.0.0',
                template_hash='aa11bb22',
            )

    def test_array_of_tables_owned_block_includes_child_hook_table(self):
        template = (
            '# _daecore_owned: codex.hooks.session-context-bind@1\n'
            '[[hooks.SessionStart]]\n'
            "matcher = 'startup|resume|clear|compact'\n"
            '[[hooks.SessionStart.hooks]]\n'
            "type = 'command'\n"
            "command = 'node C:/hooks/example-owned.js'\n"
        )
        eng = TomlBlockEngine()
        plan = eng.plan(None, template, '1.0.0', template_hash='aa11bb22')
        assert plan.payload.count('[[hooks.SessionStart]]') == 1
        assert plan.payload.count('[[hooks.SessionStart.hooks]]') == 1

        second = eng.plan(
            plan.payload, template, '1.0.0', template_hash='aa11bb22'
        )
        assert second.action == MergeAction.NOOP

    def test_array_of_tables_merge_preserves_unowned_session_start_hook(self):
        template = (
            '# _daecore_owned: codex.hooks.session-context-bind@1\n'
            '[[hooks.SessionStart]]\n'
            "matcher = 'startup|resume|clear|compact'\n"
            '[[hooks.SessionStart.hooks]]\n'
            "type = 'command'\n"
            "command = 'node C:/hooks/example-owned.js'\n"
        )
        existing = (
            '[[hooks.SessionStart]]\n'
            "matcher = 'startup'\n"
            '[[hooks.SessionStart.hooks]]\n'
            "type = 'command'\n"
            "command = 'node C:/hooks/user-owned.js'\n"
        )
        plan = TomlBlockEngine().plan(
            existing, template, '1.0.0', template_hash='aa11bb22'
        )
        assert plan.action == MergeAction.MERGE_KEYS
        assert "command = 'node C:/hooks/user-owned.js'" in plan.payload
        assert "command = 'node C:/hooks/example-owned.js'" in plan.payload
        assert plan.payload.count('[[hooks.SessionStart]]') == 2

    def test_merge_keys_with_unrelated_user_tables(self):
        existing = "[mcp_servers.other]\ncommand = 'other'\n"
        plan = TomlBlockEngine().plan(existing, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.MERGE_KEYS
        assert 'mcp_servers.other' in plan.payload
        assert 'mcp_servers.daecore' in plan.payload

    @pytest.mark.parametrize('legacy', [
        "[mcp_servers.daecore]\ncommand = 'old-python'\nargs = ['old-launcher.py']\n",
        '[mcp_servers.daecore]\nurl = "https://example.invalid/mcp"\nhttp_headers = { Authorization = "Bearer fixture" }\n',
    ], ids=['old-launcher', 'custom-transport'])
    def test_an_unmarked_server_table_unlike_the_template_is_reported_not_replaced(self, legacy):
        existing = "[mcp_servers.other]\ncommand = 'other'\n\n" + legacy
        plan = TomlBlockEngine().plan(existing, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        # Ordinary setup skips CUSTOMIZED; only an approved refresh writes this payload.
        assert plan.action is MergeAction.CUSTOMIZED
        assert '[mcp_servers.daecore]' in plan.rationale
        assert plan.payload.count('[mcp_servers.daecore]') == 1
        assert "command = 'py'" in plan.payload and "command = 'other'" in plan.payload

    def test_an_unmarked_child_table_unlike_the_template_is_reported_too(self):
        template = (
            TOML_TEMPLATE
            + '\n'
            + '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
            + '[mcp_servers.daecore.env]\n'
            + "DAECORE_EMBED_MODEL = 'new-model'\n"
        )
        existing = (
            "[mcp_servers.daecore]\n"
            "command = 'py'\n"
            "args = ['x.py']\n"
            "\n"
            "[mcp_servers.daecore.env]\n"
            "DAECORE_EMBED_MODEL = 'old-model'\n"
            "\n"
            "[mcp_servers.other]\n"
            "command = 'other'\n"
        )
        plan = TomlBlockEngine().plan(existing, template, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.CUSTOMIZED
        assert '[mcp_servers.daecore.env]' in plan.rationale
        assert '[mcp_servers.daecore]' not in plan.rationale.replace('[mcp_servers.daecore.env]', '')

    def test_an_unmarked_table_equal_to_the_template_is_adopted_once(self, tmp_path):
        existing = "[mcp_servers.daecore]\ncommand = 'py'\nargs = ['x.py']\n\n[mcp_servers.other]\ncommand = 'other'\n"
        eng = TomlBlockEngine()
        plan = eng.plan(existing, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.MERGE_KEYS
        assert plan.payload.count('[mcp_servers.daecore]') == 1
        target = tmp_path / 'config.toml'
        target.write_text(existing, encoding='utf-8')
        eng.apply(target, plan, preimage=on_disk(target))
        again = eng.plan(target.read_text(encoding='utf-8'), TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert again.action is MergeAction.NOOP

    def test_a_host_written_tool_approval_table_still_migrates(self):
        template = (
            TOML_TEMPLATE
            + '\n'
            + '# _daecore_owned: codex.mcp_servers.daecore.tools.recall@1\n'
            + '[mcp_servers.daecore.tools.recall]\n'
            + 'approval_mode = "approve"\n'
        )
        existing = (
            "[mcp_servers.daecore]\n"
            "command = 'py'\n"
            "args = ['x.py']\n"
            "\n"
            '[mcp_servers.daecore.tools.recall]\n'
            'approval_mode = "auto"\n'
        )
        plan = TomlBlockEngine().plan(existing, template, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.MERGE_KEYS
        assert plan.payload.count('[mcp_servers.daecore.tools.recall]') == 1
        assert tomllib.loads(plan.payload)['mcp_servers']['daecore']['tools']['recall'] == {'approval_mode': 'approve'}

    def test_a_key_added_after_a_blank_line_in_an_owned_table_is_an_edit_to_it(self, tmp_path):
        eng = TomlBlockEngine()
        target = tmp_path / 'config.toml'
        eng.apply(target, eng.plan(None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22'), preimage=on_disk(target))
        edited = target.read_text(encoding='utf-8').rstrip('\n') + '\n\nstartup_timeout_sec = 90\n'
        plan = eng.plan(edited, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.STALE_REFRESH

    @pytest.mark.parametrize('owned, stranded', [
        (
            "# _daecore_owned: codex.mcp_servers.old@1\n[mcp_servers.old]\ncommand = 'old'\n",
            "# _daecore_owned: malformed\nargs = ['--old-only']\n",
        ),
        (
            "# _daecore_owned: codex.hooks.SessionStart.old@1\n[[hooks.SessionStart]]\nmatcher = 'old'\n"
            "[[hooks.SessionStart.hooks]]\ncommand = 'old-hook'\n",
            "# _daecore_owned: malformed\n[[hooks.SessionStart.hooks]]\ncommand = 'user-hook'\n",
        ),
    ], ids=['key-after-marker', 'array-descendant'])
    def test_pruning_never_hands_a_stale_blocks_settings_to_another_table(self, owned, stranded):
        existing = (
            "[mcp_servers.other]\ncommand = 'other'\n\n"
            "[[hooks.SessionStart]]\nmatcher = 'user'\n[[hooks.SessionStart.hooks]]\ncommand = 'user-hook-0'\n\n"
            + owned + stranded
        )
        tomllib.loads(existing)
        with pytest.raises(SetupError, match='does not own'):
            TomlBlockEngine().plan(existing, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        with pytest.raises(SetupError, match='does not own'):
            TomlBlockEngine().remove(existing, sentinels=[])

    def test_healing_a_missing_transport_never_overwrites_a_different_unmarked_sibling(self):
        existing = '[mcp_servers.daecore.env]\nKEEP = "user value"\n'
        plan = TomlBlockEngine().plan(existing, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.CUSTOMIZED
        assert '[mcp_servers.daecore.env]' in plan.rationale

    @pytest.mark.parametrize('template', [
        "# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\ncommand = 'py'\n"
        "# kept beside the transport\n"
        "# _daecore_owned: codex.mcp_servers.daecore.env@1\n[mcp_servers.daecore.env]\nDAECORE_DAEMON_PORT = '7424'\n",
        "# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\ncommand = 'py'\n"
        "# kept beside the transport\n\n# preface of the next block\n"
        "# _daecore_owned: codex.mcp_servers.daecore.env@1\n[mcp_servers.daecore.env]\nDAECORE_DAEMON_PORT = '7424'\n",
    ], ids=['attached-comment', 'attached-then-preface'])
    def test_an_install_recorded_under_the_old_boundary_still_matches(self, template):
        """Minted by the engine whose ordinary blocks ended at a blank line: unchanged, it stays NOOP."""
        installed = (
            '# daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:56901541\n\n'
            "# _daecore_owned: codex.mcp_servers.daecore@1\n[mcp_servers.daecore]\ncommand = 'py'\n"
            "# kept beside the transport\n"
            "# _daecore_owned: codex.mcp_servers.daecore.env@1\n[mcp_servers.daecore.env]\nDAECORE_DAEMON_PORT = '7424'\n"
        )
        plan = TomlBlockEngine().plan(installed, template, '1.0.0', template_hash='aa11bb22')
        assert plan.action is MergeAction.NOOP

    def test_noop_round_trip(self, tmp_path):
        eng = TomlBlockEngine()
        plan = eng.plan(None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'config.toml'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.NOOP

    def test_stale_on_template_hash_change(self, tmp_path):
        eng = TomlBlockEngine()
        plan = eng.plan(None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'config.toml'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(target.read_text(encoding='utf-8'),
                         TOML_TEMPLATE, '1.0.1', template_hash='NEWHASH1')
        assert plan2.action == MergeAction.STALE_REFRESH

    def test_heals_transportless_config_missing_base_table(self):
        """Regression for the Codex-brick defect: a config whose base
        ``[mcp_servers.daecore]`` table (the transport) went missing while the
        ``.env`` sub-table remains is DAMAGE, not user customization. It must
        HEAL via an action that applies under ``--yes`` (STALE_REFRESH), never
        the CUSTOMIZED-skip that left the host unable to launch."""
        broken = (
            '# daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:deadbeef\n'
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '7424'\n"
        )
        plan = TomlBlockEngine().plan(
            broken, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        assert plan.action != MergeAction.CUSTOMIZED
        assert '[mcp_servers.daecore]' in plan.payload
        assert "command = 'py'" in plan.payload
        assert 'no transport' in plan.rationale

    def test_refuses_payload_that_would_strand_server_without_transport(self):
        """Host-safety guard: a malformed template that would produce a Daecore
        MCP server with no transport (only the ``.env`` sub-table, no base table
        carrying ``command``) must fail LOUD — setup never writes a config that
        bricks the host's parse."""
        bad_template = (
            '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '7424'\n"
        )
        with pytest.raises(SetupError, match='without a transport'):
            TomlBlockEngine().plan(
                None, bad_template, '1.0.0', template_hash='aa11bb22',
            )

    def test_an_owned_content_edit_with_transport_intact_is_restored(self, tmp_path):
        """With the base table (transport) present and only owned content edited,
        Daecore restores its own content: everything inside its markers is its own."""
        eng = TomlBlockEngine()
        plan = eng.plan(None, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'config.toml'
        eng.apply(target, plan, preimage=on_disk(target))
        edited = target.read_text(encoding='utf-8').replace("'7424'", "'9999'")
        plan2 = eng.plan(edited, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.STALE_REFRESH and 'edited' in plan2.rationale
        assert "'9999'" not in plan2.payload

    def test_prunes_retired_sentinel_marked_tool_blocks_only(self):
        """A SENTINEL-MARKED per-tool table an older template shipped but the
        current one dropped is a palimpsest and is pruned on refresh. A
        sentinel-LESS table is NOT pruned here: in Codex, `.tools.*` approval is
        USER policy about Daecore's tools, and an engine given no production tool
        set cannot tell a served tool from a retired one, so it leaves it."""
        existing = (
            '# _daecore_owned: codex.mcp_servers.daecore@1\n'
            '[mcp_servers.daecore]\n'
            "command = 'py'\n"
            "args = ['relay.py']\n"
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '7424'\n"
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.tools.recall_lessons@1\n'
            '[mcp_servers.daecore.tools.recall_lessons]\n'
            'approval_mode = "approve"\n'
            '\n'
            '[mcp_servers.daecore.tools.user_added]\n'
            'approval_mode = "auto"\n'
            '\n'
            "[mcp_servers.other]\n"
            "command = 'keep-me'\n"
        )
        plan = TomlBlockEngine().plan(
            existing, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='NEWHASH1',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        # Sentinel-marked retired tool block pruned...
        assert 'tools.recall_lessons]' not in plan.payload
        # ...but the sentinel-LESS user-authored approval table is PRESERVED...
        assert 'tools.user_added]' in plan.payload
        assert 'approval_mode = "auto"' in plan.payload
        # ...template blocks retained, unrelated user table untouched.
        assert '[mcp_servers.daecore]' in plan.payload
        assert '[mcp_servers.daecore.env]' in plan.payload
        assert "command = 'keep-me'" in plan.payload

    def test_prune_of_retired_block_above_a_shipped_one_does_not_corrupt(self):
        """Regression guard: a retired sentinel-marked tool table ORDERED ABOVE
        a still-shipped one must prune cleanly — the sentinel-marked prune's
        block boundaries stop at the next sentinel or table header, so it can
        never eat the following block's `# _daecore_owned:` comment and produce
        a duplicate table that fails TOML validation."""
        template = (
            '# _daecore_owned: codex.mcp_servers.daecore@1\n'
            '[mcp_servers.daecore]\n'
            "command = 'py'\n"
            "args = ['relay.py']\n"
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.tools.recall_risks@1\n'
            '[mcp_servers.daecore.tools.recall_risks]\n'
            'approval_mode = "approve"\n'
        )
        existing = (
            '# _daecore_owned: codex.mcp_servers.daecore@1\n'
            '[mcp_servers.daecore]\n'
            "command = 'py'\n"
            "args = ['relay.py']\n"
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.tools.recall_lessons@1\n'
            '[mcp_servers.daecore.tools.recall_lessons]\n'
            'approval_mode = "approve"\n'
            '\n'
            '# _daecore_owned: codex.mcp_servers.daecore.tools.recall_risks@1\n'
            '[mcp_servers.daecore.tools.recall_risks]\n'
            'approval_mode = "approve"\n'
        )
        # Must NOT raise SetupError (duplicate table) and must converge cleanly.
        plan = TomlBlockEngine().plan(existing, template, '1.0.0', template_hash='NEWHASH1')
        assert plan.action == MergeAction.STALE_REFRESH
        assert plan.payload.count('[mcp_servers.daecore.tools.recall_risks]') == 1
        assert 'tools.recall_lessons]' not in plan.payload

    def test_heal_preserves_user_edited_sibling_block(self):
        """Minimal heal: when the base transport table is missing (damage) but a
        SURVIVING owned block carries a user edit, healing restores the missing
        transport WITHOUT reverting the edited sibling — the fix must not fight
        the user to repair the damage."""
        broken = (
            '# _daecore_owned: codex.mcp_servers.daecore.env@1\n'
            '[mcp_servers.daecore.env]\n'
            "DAECORE_DAEMON_PORT = '9999'\n"  # user-edited (template ships 7424)
        )
        plan = TomlBlockEngine().plan(
            broken, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        # Transport restored...
        assert '[mcp_servers.daecore]' in plan.payload
        assert "command = 'py'" in plan.payload
        # ...and the user's edit to the surviving sibling is PRESERVED.
        assert "DAECORE_DAEMON_PORT = '9999'" in plan.payload
        assert "DAECORE_DAEMON_PORT = '7424'" not in plan.payload

    def test_remove_strips_whole_owned_subtree_never_stranding_transport(self):
        """Uninstall passes only the BASE sentinel, but the base table carries
        the transport while `.env` / `.tools.*` are SEPARATE owned blocks.
        Removing only the base would orphan them transport-less and brick Codex.
        `remove` must strip the whole `mcp_servers.daecore` subtree so nothing
        dangles — and leave unrelated user tables intact."""
        existing = "model = 'gpt'\n\n" + TOML_TEMPLATE_MULTI + '\n[user.keep]\nvalue = 1\n'
        result, removed = TomlBlockEngine().remove(existing, ['codex.mcp_servers.daecore@1'])
        assert removed is True
        doc = tomllib.loads(result)  # valid TOML, never an "invalid transport" brick
        assert 'daecore' not in doc.get('mcp_servers', {})  # whole subtree gone
        assert doc['user']['keep']['value'] == 1  # unrelated user table preserved

    def test_remove_sweeps_non_sentinel_orphan_subtable(self):
        """A user hand-added `[mcp_servers.daecore.tools.custom]` (no sentinel)
        must not survive the server's removal transport-less — the structural
        sweep drops any residual `mcp_servers.daecore*` table."""
        existing = (
            TOML_TEMPLATE_MULTI
            + '\n[mcp_servers.daecore.tools.custom]\napproval_mode = "auto"\n'
        )
        result, _ = TomlBlockEngine().remove(existing, ['codex.mcp_servers.daecore@1'])
        doc = tomllib.loads(result)
        assert 'daecore' not in doc.get('mcp_servers', {})

    def test_heals_present_but_transportless_base_table(self):
        """A base table PRESENT but transport-less (its `command` rendered to '')
        cannot be healed by appending — it must be REPLACED. `plan` must return a
        STALE_REFRESH whose payload restores the transport, never raise."""
        broken = TOML_TEMPLATE_MULTI.replace("command = 'py'", "command = ''")
        plan = TomlBlockEngine().plan(
            broken, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22',
        )
        assert plan.action == MergeAction.STALE_REFRESH
        doc = tomllib.loads(plan.payload)
        assert doc['mcp_servers']['daecore']['command'] == 'py'  # transport restored


JS_TEMPLATE = (
    '#!/usr/bin/env node\n'
    '// _daecore_owned: claude.hooks.stop-write-nudge@1\n'
    "'use strict';\n"
    'console.log("hello");\n'
)


class WholeFileSentinelJsTests:
    """Whole-file engine for `.js` hook scripts — sentinel via `//` line comments.

    Closes the JS-corruption path that `MarkdownSectionEngine.MERGE_SECTION`
    would otherwise hit when a sentinel-missing file occupies the install
    target (the failure that exposed stale nested-key matching).
    """

    def test_create_when_file_absent(self):
        eng = WholeFileSentinelEngine('.js')
        plan = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.CREATE
        assert '_daecore_owned: claude.hooks.stop-write-nudge@1' in plan.payload
        assert plan.payload.startswith('#!/usr/bin/env node\n')
        # Marker stamped on line 2 (after shebang).
        lines = plan.payload.splitlines()
        assert 'daecore-setup-template: v1.0.0 sha:aa11bb22' in lines[1]

    def test_noop_round_trip(self, tmp_path):
        eng = WholeFileSentinelEngine('.js')
        plan = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'stop-daecore-write-nudge.js'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(
            target.read_text(encoding='utf-8'),
            JS_TEMPLATE, '1.0.0', template_hash='aa11bb22',
        )
        assert plan2.action == MergeAction.NOOP
        assert plan2.payload is None  # NOOP never writes

    def test_STALE_REFRESH_on_template_hash_change(self, tmp_path):
        eng = WholeFileSentinelEngine('.js')
        plan = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'stop-daecore-write-nudge.js'
        eng.apply(target, plan, preimage=on_disk(target))
        plan2 = eng.plan(
            target.read_text(encoding='utf-8'),
            JS_TEMPLATE, '1.0.1', template_hash='NEWHASH1',
        )
        assert plan2.action == MergeAction.STALE_REFRESH
        assert plan2.payload is not None
        assert 'daecore-setup-template: v1.0.1 sha:NEWHASH1' in plan2.payload

    def test_an_edited_body_is_restored(self, tmp_path):
        eng = WholeFileSentinelEngine('.js')
        plan = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        target = tmp_path / 'stop-daecore-write-nudge.js'
        eng.apply(target, plan, preimage=on_disk(target))
        edited = target.read_text(encoding='utf-8').replace(
            "'use strict';\n", "'use strict';\n// USER EDIT INJECTED\n",
        )
        plan2 = eng.plan(edited, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan2.action == MergeAction.STALE_REFRESH and plan2.is_writable
        assert 'USER EDIT INJECTED' not in plan2.payload

    @pytest.mark.parametrize('marks', ['\ufeff', '\ufeff\ufeff'], ids=['one-mark', 'two-marks'])
    @pytest.mark.parametrize('edited', [False, True], ids=['pristine', 'edited'])
    def test_a_byte_order_mark_changes_neither_ownership_nor_edit_detection(self, edited, marks):
        eng = WholeFileSentinelEngine('.js')
        rendered = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22').payload
        if edited:
            rendered = rendered.replace("'use strict';\n", "'use strict';\n// USER EDIT\n")
        saved = marks + rendered

        same = eng.plan(saved, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        later = eng.plan(saved, JS_TEMPLATE, '1.0.1', template_hash='NEWHASH1')

        assert same.action == (MergeAction.STALE_REFRESH if edited else MergeAction.NOOP)
        assert later.action == MergeAction.STALE_REFRESH
        assert ('edited' in later.rationale) is edited

    @pytest.mark.parametrize('separator', ['\u2028', '\u2029'], ids=['line-separator', 'paragraph-separator'])
    def test_code_after_a_marker_shaped_line_is_an_edit(self, separator):
        eng = WholeFileSentinelEngine('.js')
        rendered = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22').payload
        edited = rendered + f'// daecore-setup-template: note{separator}throw new Error("edit");' + '\n'

        same = eng.plan(edited, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        later = eng.plan(edited, JS_TEMPLATE, '1.0.1', template_hash='NEWHASH1')

        assert same.action == later.action == MergeAction.STALE_REFRESH
        assert 'edited' in same.rationale and 'edited' in later.rationale
        assert 'throw new Error' not in same.payload

    @pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'edited'])
    def test_an_owned_file_without_a_header_marker_is_restored(self, edited):
        eng = WholeFileSentinelEngine('.js')
        rendered = eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22').payload
        lines = rendered.splitlines(keepends=True)
        [marker] = [line for line in lines if 'daecore-setup-template:' in line]
        moved = ''.join(line for line in lines if line != marker) + marker
        if edited:
            moved = moved.replace("'use strict';\n", "'use strict';\n// USER EDIT\n")

        for version, template_hash in (('1.0.0', 'aa11bb22'), ('1.0.1', 'NEWHASH1')):
            plan = eng.plan(moved, JS_TEMPLATE, version, template_hash=template_hash)
            assert plan.action == MergeAction.STALE_REFRESH and plan.is_writable

    def test_a_template_saved_with_a_byte_order_mark_stamps_and_reads_back_unchanged(self):
        eng = WholeFileSentinelEngine('.js')
        rendered = eng.plan(None, '\ufeff' + JS_TEMPLATE, '1.0.0', template_hash='aa11bb22').payload

        assert rendered.startswith('#!/usr/bin/env node\n// daecore-setup-template: v1.0.0 sha:aa11bb22')
        assert eng.plan(rendered, '\ufeff' + JS_TEMPLATE, '1.0.0', template_hash='aa11bb22').action == MergeAction.NOOP

    def test_orphan_file_no_marker_refuses_overwrite(self, tmp_path):
        """The load-bearing test: pre-marker installs must NOT be auto-overwritten.

        This closes the stale nested-key silent-fail class:
        sentinel-missing `.js` files at the install target path would
        otherwise be corrupted by `MarkdownSectionEngine.MERGE_SECTION`
        appending HTML markers into JS syntax.
        """
        eng = WholeFileSentinelEngine('.js')
        existing = (
            '#!/usr/bin/env node\n'
            "'use strict';\n"
            'console.log("pre-daecore hand-rolled hook");\n'
        )
        plan = eng.plan(existing, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.ORPHAN_FILE_NO_MARKER
        assert plan.payload is None
        assert plan.is_writable is False
        # Apply must be a no-op even if called.
        target = tmp_path / 'stop-daecore-write-nudge.js'
        target.write_text(existing, encoding='utf-8')
        eng.apply(target, plan, preimage=on_disk(target))
        assert target.read_text(encoding='utf-8') == existing  # untouched

    @pytest.mark.parametrize('existing', [
        'const marker = `\n// _daecore_owned: claude.hooks.stop-write-nudge@1\n`;\nconsole.log(marker);\n',
        '/*\n// _daecore_owned: claude.hooks.stop-write-nudge@1\n*/\nconsole.log("example");\n',
        "'use strict';\n// _daecore_owned: claude.hooks.stop-write-nudge@1\n",
        '// note\u2028const marker = `\n// _daecore_owned: claude.hooks.stop-write-nudge@1\n`;\nconsole.log(marker);\n',
    ], ids=['template-literal', 'block-comment', 'after-code', 'js-line-separator'])
    def test_a_marker_outside_the_header_comments_is_not_ownership(self, existing):
        plan = WholeFileSentinelEngine('.js').plan(existing, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.ORPHAN_FILE_NO_MARKER
        assert plan.payload is None

    def test_malformed_ownership_key_is_treated_as_orphan(self):
        eng = WholeFileSentinelEngine('.js')
        existing = (
            '#!/usr/bin/env node\n'
            '// daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:12345678\n'
            '// _daecore_owned: bad@key@1\n'
            "'use strict';\n"
        )
        plan = eng.plan(existing, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.ORPHAN_FILE_NO_MARKER
        assert plan.payload is None

    def test_foreign_ownership_key_refuses_overwrite(self):
        eng = WholeFileSentinelEngine('.js')
        existing = (
            '#!/usr/bin/env node\n'
            '// daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:12345678\n'
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "'use strict';\n"
        )
        plan = eng.plan(existing, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.ORPHAN_FILE_NO_MARKER
        assert plan.payload is None
        assert plan.metadata['observed_key'] == 'claude.hooks.session-start-banner'
        assert plan.metadata['expected_key'] == 'claude.hooks.stop-write-nudge'
        assert 'refusing to overwrite' in plan.rationale

    def test_template_without_ownership_line_raises(self):
        eng = WholeFileSentinelEngine('.js')
        with pytest.raises(SetupError, match='_daecore_owned'):
            eng.plan(None, "console.log('missing sentinel');\n",
                     '1.0.0', template_hash='aa11bb22')

    def test_unsupported_suffix_raises_on_construction(self):
        with pytest.raises(SetupError):
            WholeFileSentinelEngine('.xyz')

    def test_python_suffix_uses_hash_comment_style(self):
        """Cross-suffix smoke test: `.py` files get `#` markers, not `//`."""
        py_template = (
            '# _daecore_owned: claude.hooks.lib.helper@1\n'
            'def hello():\n'
            '    return "hi"\n'
        )
        eng = WholeFileSentinelEngine('.py')
        plan = eng.plan(None, py_template, '1.0.0', template_hash='aa11bb22')
        assert plan.action == MergeAction.CREATE
        assert '# daecore-setup-template: v1.0.0 sha:aa11bb22' in plan.payload
        # And the `//` form must NOT appear in a `.py` file.
        assert '// daecore-setup-template' not in plan.payload


class EngineRemoveTests:
    """Symmetric remove() paths used by `daecore uninstall`."""

    def test_markdown_remove_strips_section_and_marker(self, tmp_path):
        eng = MarkdownSectionEngine()
        plan = eng.plan(
            '# Project\n\nUser content above.\n',
            MD_TEMPLATE, '1.0.0', template_hash='aa11bb22',
        )
        # MERGE_SECTION attaches the Daecore block after existing prose.
        new_text = plan.payload
        assert '<!-- daecore-setup:begin' in new_text
        assert '# Project' in new_text
        # Now remove the block — surrounding prose must survive untouched.
        stripped, removed = eng.remove(new_text)
        assert removed is True
        assert '<!-- daecore-setup:begin' not in stripped
        assert '<!-- daecore-setup-template:' not in stripped
        assert '# Project' in stripped
        assert 'User content above.' in stripped

    def test_markdown_remove_is_idempotent_when_absent(self):
        eng = MarkdownSectionEngine()
        text = '# Project\n\nNothing daecore here.\n'
        stripped, removed = eng.remove(text)
        assert removed is False
        assert stripped == text

    def test_toml_remove_strips_every_owned_block_and_keeps_user_tables(self, tmp_path):
        """Every owned block in the file belongs to the artifact being removed,
        whatever its namespace; tables Daecore does not own survive."""
        eng = TomlBlockEngine()
        # Install two Daecore-owned blocks plus a sibling user table.
        two_block_template = (
            '# _daecore_owned: codex.mcp_servers.daecore@1\n'
            '[mcp_servers.daecore]\n'
            "command = 'py'\n"
            '\n'
            '# _daecore_owned: codex.lifecycle.daecore@1\n'
            '[lifecycle.daecore]\n'
            'enabled = true\n'
        )
        existing = "[mcp_servers.user_tool]\ncommand = 'user'\n"
        plan = eng.plan(existing, two_block_template, '1.0.0', template_hash='aa11bb22')
        installed_text = plan.payload
        assert 'mcp_servers.daecore' in installed_text
        assert 'lifecycle.daecore' in installed_text
        assert 'mcp_servers.user_tool' in installed_text

        stripped, removed = eng.remove(
            installed_text,
            sentinels=['codex.mcp_servers.daecore@1'],
        )
        assert removed is True
        assert 'mcp_servers.daecore' not in stripped
        assert 'lifecycle.daecore' not in stripped
        assert '_daecore_owned' not in stripped
        # User table survives.
        assert 'mcp_servers.user_tool' in stripped
        # No owned block remains, so the template marker goes too.
        assert 'daecore-setup-template:' not in stripped

    def test_toml_remove_drops_template_marker_when_last_block_gone(self):
        eng = TomlBlockEngine()
        plan = eng.plan(None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22')
        installed = plan.payload
        stripped, removed = eng.remove(
            installed,
            sentinels=['codex.mcp_servers.daecore@1'],
        )
        assert removed is True
        # No Daecore blocks left → template marker is meaningless and should
        # be stripped too.
        assert 'daecore-setup-template:' not in stripped

    def test_toml_remove_is_idempotent(self):
        eng = TomlBlockEngine()
        installed = '[user.keep]\nvalue = 1\n\n' + eng.plan(
            None, TOML_TEMPLATE, '1.0.0', template_hash='aa11bb22').payload
        stripped, removed = eng.remove(installed, sentinels=['codex.mcp_servers.daecore@1'])
        assert removed is True
        again, removed_again = eng.remove(stripped, sentinels=['codex.mcp_servers.daecore@1'])
        assert removed_again is False
        assert again == stripped


TOML_TEMPLATE_RENAMED = (
    '# _daecore_owned: codex.mcp_servers.daecore@1\n'
    '[mcp_servers.daecore]\n'
    "command = 'py'\n"
    "args = ['relay.py']\n"
    '\n'
    '# _daecore_owned: codex.mcp_servers.daecore.settings@1\n'
    '[mcp_servers.daecore.settings]\n'
    "DAECORE_DAEMON_PORT = '7424'\n"
)


@pytest.mark.parametrize('template, renamed_table', [
    (TOML_TEMPLATE_RENAMED, '[mcp_servers.daecore.settings]'),
    (TOML_TEMPLATE, None),
], ids=['renamed', 'removed'])
def test_toml_block_changed_by_a_newer_template_refreshes_an_untouched_file(template, renamed_table):
    """A file the installing template wrote in full is refreshed when the current
    template renames or removes a block, and an edited block is restored as well."""
    engine = TomlBlockEngine()
    installed = engine.plan(None, TOML_TEMPLATE_MULTI, '1.0.0', template_hash='aa11bb22').payload

    renamed = engine.plan(installed, template, '1.0.0', template_hash='cc33dd44')
    assert renamed.action == MergeAction.STALE_REFRESH
    if renamed_table:
        assert renamed_table in renamed.payload
    assert '[mcp_servers.daecore.env]' not in renamed.payload

    edited = installed.replace("DAECORE_DAEMON_PORT = '7424'", "DAECORE_DAEMON_PORT = '9999'")
    assert engine.plan(edited, template, '1.0.0', template_hash='cc33dd44').action == MergeAction.STALE_REFRESH
