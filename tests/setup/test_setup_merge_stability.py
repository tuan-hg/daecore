"""Merge stability when hosts strip markers or rendered paths move."""
import copy
import json

import pytest

from daecore.setup.merge.json_patch import (
    SETUP_HASH_BASIS,
    SETUP_HASH_BASIS_KEY,
    JsonPatchEngine,
    mcp_json_patches,
)
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.types import MergeAction
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from tests._helpers.setup_targets import on_disk
from tests.setup.test_setup_merge import (
    JS_TEMPLATE,
    JSON_ORDERED_PATCH,
    JSON_PATCH,
    _render_test_json,
)

pytestmark = pytest.mark.usefixtures('host_configuration_authority')


def _markdown_template(body: str) -> str:
    return (
        '<!-- daecore-setup:begin section=daecore-continuity -->\n'
        f'{body}\n'
        '<!-- daecore-setup:end section=daecore-continuity -->\n'
    )


def test_markdown_render_change_is_not_hidden_by_an_old_matching_marker():
    engine = MarkdownSectionEngine()
    template_hash = 'a' * 64
    installed = engine.plan(
        None,
        _markdown_template('old rendered policy'),
        '0.1.0',
        template_hash=template_hash,
    ).payload

    plan = engine.plan(
        installed,
        _markdown_template('new rendered policy'),
        '0.2.0',
        template_hash=template_hash,
    )

    assert plan.action == MergeAction.STALE_REFRESH
    assert 'new rendered policy' in plan.payload


def _strip_markers(node):
    """Simulate a host's typed re-serialization: drop every in-band marker."""
    if isinstance(node, dict):
        return {
            key: _strip_markers(value)
            for key, value in node.items()
            if key != '_daecore_owned'
        }
    if isinstance(node, list):
        return [_strip_markers(value) for value in node]
    return node


class JsonPatchHostStrippedSentinelTests:
    """Claude Code rewrites `settings.json` through a typed schema that drops
    the in-band `_daecore_owned` markers from hook entries while keeping the
    top-level `_daecore_setup_*` stamps. Ownership judgements must therefore
    survive marker loss: a stripped-but-unmodified install is current, not
    CUSTOMIZED, and must not trigger a rewrite the host would strip again."""

    def _stripped_install(self, tmp_path, template=JSON_PATCH):
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, template, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        doc = _strip_markers(json.loads(target.read_text(encoding='utf-8')))
        return eng, doc

    def test_stripped_but_unmodified_install_is_noop(self, tmp_path):
        eng, doc = self._stripped_install(tmp_path)

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.NOOP
        assert plan.payload is None

    def test_stripped_install_with_stale_content_stamp_self_heals(self, tmp_path):
        # A pre-redesign install recorded its content hash over the marked
        # payload. That reads as metadata staleness — one restamp — never as
        # a user customisation.
        eng, doc = self._stripped_install(tmp_path)
        doc['_daecore_setup_content_hash'] = 'legacy-marked-basis'
        doc.pop(SETUP_HASH_BASIS_KEY)
        target = tmp_path / 'settings.json'

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.STALE_REFRESH
        eng.apply(target, plan, preimage=on_disk(target))
        written = json.loads(target.read_text(encoding='utf-8'))
        assert written[SETUP_HASH_BASIS_KEY] == SETUP_HASH_BASIS
        healed = _strip_markers(written)
        assert eng.plan(
            _render_test_json(healed), JSON_PATCH, '1.0.0', template_hash='h1',
        ).action == MergeAction.NOOP

    def test_stripped_entry_with_edited_content_is_still_customized(self, tmp_path):
        # Marker loss must not grant edit amnesty: the entry is located by
        # structural identity (script path), and its changed matcher is a
        # real user customisation.
        eng, doc = self._stripped_install(tmp_path)
        doc['hooks']['SessionStart'][0]['matcher'] = 'Task'

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.CUSTOMIZED

    def test_legacy_hash_basis_never_grants_edit_amnesty(self, tmp_path):
        eng, doc = self._stripped_install(tmp_path)
        doc.pop(SETUP_HASH_BASIS_KEY)
        doc['hooks']['SessionStart'][0]['matcher'] = 'Task'

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.CUSTOMIZED
        assert 'cannot safely infer' in plan.rationale

    def test_stripped_duplicate_entry_is_one_time_stale(self, tmp_path):
        eng, doc = self._stripped_install(tmp_path)
        doc['hooks']['SessionStart'].append(
            copy.deepcopy(doc['hooks']['SessionStart'][0]),
        )
        target = tmp_path / 'settings.json'

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.STALE_REFRESH
        eng.apply(target, plan, preimage=on_disk(target))
        assert eng.plan(
            target.read_text(encoding='utf-8'),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        ).action == MergeAction.NOOP

    def test_explicit_null_owned_array_is_repairable_stale(self, tmp_path):
        eng, doc = self._stripped_install(tmp_path)
        doc['hooks']['SessionStart'] = None
        target = tmp_path / 'settings.json'

        plan = eng.plan(_render_test_json(doc), JSON_PATCH, '1.0.0', template_hash='h1')

        assert plan.action == MergeAction.STALE_REFRESH
        eng.apply(target, plan, preimage=on_disk(target))
        repaired = json.loads(target.read_text(encoding='utf-8'))
        assert len(repaired['hooks']['SessionStart']) == 1
        assert eng.plan(
            target.read_text(encoding='utf-8'),
            JSON_PATCH,
            '1.0.0',
            template_hash='h1',
        ).action == MergeAction.NOOP

    def test_stripped_owned_order_swap_is_still_customized(self, tmp_path):
        eng, doc = self._stripped_install(tmp_path, template=JSON_ORDERED_PATCH)
        entries = doc['hooks']['SessionStart']
        entries[0], entries[1] = entries[1], entries[0]

        plan = eng.plan(
            _render_test_json(doc), JSON_ORDERED_PATCH, '1.0.0', template_hash='h1',
        )

        assert plan.action == MergeAction.CUSTOMIZED

    def test_marker_stripping_never_causes_a_rewrite_loop(self, tmp_path):
        # apply → host strips → plan must settle at NOOP; a STALE_REFRESH
        # here would rewrite the markers, the host would strip them again,
        # and every doctor run would report drift forever.
        eng = JsonPatchEngine()
        target = tmp_path / 'settings.json'
        eng.apply(target, eng.plan(None, JSON_PATCH, '1.0.0', template_hash='h1'), preimage=on_disk(target))
        for _round in range(3):
            stripped = _strip_markers(json.loads(target.read_text(encoding='utf-8')))
            target.write_text(_render_test_json(stripped), encoding='utf-8')
            plan = eng.plan(
                target.read_text(encoding='utf-8'),
                JSON_PATCH, '1.0.0', template_hash='h1',
            )
            assert plan.action == MergeAction.NOOP
            assert plan.payload is None


def test_mcp_patch_declarations_fail_loudly_when_template_is_missing(
    monkeypatch, tmp_path,
):
    import daecore.setup
    from daecore.setup.merge.types import SetupError

    monkeypatch.setattr(daecore.setup, 'template_root', lambda: tmp_path)

    with pytest.raises(SetupError, match='Could not read bundled'):
        mcp_json_patches()


class WholeFileRenderedPathTests:
    def test_refreshes_when_the_render_moved_under_an_unedited_file(self, tmp_path):
        """A runtime promotion changes paths baked into these scripts.

        The template file is unchanged and the body is unedited, so neither
        the template hash nor the installed-body hash notices — the engine
        called that NOOP and the installed copy kept invoking the old
        runtime, with no re-run able to correct it. The JSON and TOML engines
        already refreshed on this; this one did not.
        """
        eng = WholeFileSentinelEngine('.js')
        target = tmp_path / 'stop-daecore-write-nudge.js'
        eng.apply(
            target,
            eng.plan(None, JS_TEMPLATE, '1.0.0', template_hash='aa11bb22'),
            preimage=on_disk(target),
        )
        # A baked environment fact moves; the OWNERSHIP key does not. Changing
        # the key would be a different file's template, which the engine
        # rightly refuses instead of refreshing.
        moved = JS_TEMPLATE.replace('console.log("hello")', 'console.log("C:/rt-2")')
        assert moved != JS_TEMPLATE
        assert '_daecore_owned: claude.hooks.stop-write-nudge@1' in moved

        # Same template_hash: the TEMPLATE did not change, only the render.
        plan = eng.plan(
            target.read_text(encoding='utf-8'),
            moved, '1.0.0', template_hash='aa11bb22',
        )
        assert plan.action == MergeAction.STALE_REFRESH

        # ...and it must SETTLE. A refresh that re-fires forever would be a
        # worse failure than the staleness it replaced.
        eng.apply(target, plan, preimage=on_disk(target))
        settled = eng.plan(
            target.read_text(encoding='utf-8'),
            moved, '1.0.0', template_hash='aa11bb22',
        )
        assert settled.action == MergeAction.NOOP
