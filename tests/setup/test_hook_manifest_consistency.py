"""Setup deploy-manifest consistency.

Every hook script that ``settings.json.patch`` registers in the host must have a
matching target in ``plan.py``'s deploy manifest (``hook_files``) AND a real
template source on disk. A target may intentionally render from a shared source;
otherwise ``daecore setup`` patches the host to invoke a file it never copies,
and the hook fails at runtime with a Node ``MODULE_NOT_FOUND`` on every matched
event. This is the regression guard for the
``post-tooluse-salience-relay`` gap (2026-06-26): the patch registered the
PostToolUse salience relay but ``hook_files`` omitted it, so the script was
never deployed.

The patch and the manifest are read as data (the patch as JSON; the manifest via
its ``'hooks/...'`` string literals), so the guard does not depend on building a
full host plan.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from daecore.setup.uninstall import build_uninstall_plan

_SRC = Path(__file__).resolve().parents[2] / 'src'
_TEMPLATE_ROOT = _SRC / 'daecore' / 'setup' / 'templates'
_TEMPLATES = _TEMPLATE_ROOT / 'claude-code'
_PATCH = _TEMPLATES / 'settings.json.patch'
_PLAN_PY = _SRC / 'daecore' / 'setup' / 'plan.py'
_DETECTION_PY = _SRC / 'daecore' / 'setup' / 'detection.py'

# A hook script a patch command invokes: node "{{claude_hooks_root}}/<rel>".
_PATCH_REF = re.compile(r'\{\{claude_hooks_root\}\}/([^"\s]+\.(?:js|mjs|py|sh))')
# A deploy-manifest target literal in plan.py: ('hooks/<rel>', 'hooks/<rel>').
# Keyed on the 'hooks/...' string, so it survives a rename of the list variable.
_MANIFEST = re.compile(r"'(hooks/[\w./-]+\.(?:js|mjs|py|sh))'")
# A detection candidate literal: ... / 'hooks' / '<subdir>' / '<name>.js'.
_DETECTION_REF = re.compile(
    r"'hooks'\s*/\s*'([\w-]+)'\s*/\s*'([\w.-]+\.(?:js|mjs|py|sh))'"
)
_SHARED_TARGET_SOURCES = {
    'hooks/session/session-daecore-first-banner.js': (
        _TEMPLATE_ROOT / 'shared' / 'host-context-bind.js'
    ),
}


def _referenced_hook_files() -> set[str]:
    """Every ``{{claude_hooks_root}}/X`` script the settings patch registers, as
    a manifest-relative ``hooks/X`` path."""
    patch = json.loads(_PATCH.read_text(encoding='utf-8'))
    refs: set[str] = set()
    for entry in patch.get('patches', []):
        for hook in (entry.get('value') or {}).get('hooks', []):
            for rel in _PATCH_REF.findall(hook.get('command', '')):
                refs.add('hooks/' + rel)
    return refs


def _deployed_hook_files() -> set[str]:
    """Every ``hooks/...`` script path the plan.py deploy manifest copies. Libs
    are captured too; harmless — the check is referenced ⊆ deployed."""
    return set(_MANIFEST.findall(_PLAN_PY.read_text(encoding='utf-8')))


def _patch_upsert_sentinels() -> set[str]:
    """Sentinels of every hook the patch UPSERTS (registers). A remove-by-sentinel
    retirement entry is not a live registration, so it is excluded."""
    patch = json.loads(_PATCH.read_text(encoding='utf-8'))
    return {
        entry['sentinel']
        for entry in patch.get('patches', [])
        if entry.get('op') == 'upsert-by-sentinel' and entry.get('sentinel')
    }


def _uninstall_hook_files(scope: str) -> set[str]:
    """Every ``hooks/<subdir>/<name>`` a scope's uninstall plan deletes."""
    plan = build_uninstall_plan(Path('proj'), scope=scope)
    out: set[str] = set()
    for item in plan:
        if item.kind != 'delete-file':
            continue
        parts = item.target_path.parts
        if 'hooks' in parts:
            i = parts.index('hooks')
            out.add('/'.join(parts[i:]))
    return out


def _uninstall_json_sentinels() -> set[str]:
    """Every sentinel any uninstall json-remove-by-sentinel item targets."""
    plan = build_uninstall_plan(Path('proj'), scope='all')
    out: set[str] = set()
    for item in plan:
        if item.kind == 'json-remove-by-sentinel':
            out.update(item.sentinels)
    return out


def _detection_candidate_hooks() -> set[str]:
    """Every ``hooks/<subdir>/<name>`` the project-scope double-fire detector lists."""
    src = _DETECTION_PY.read_text(encoding='utf-8')
    return {f'hooks/{sub}/{name}' for sub, name in _DETECTION_REF.findall(src)}


class HookManifestConsistencyTests(unittest.TestCase):
    def test_every_patched_hook_has_a_deploy_manifest_entry(self):
        referenced = _referenced_hook_files()
        # Anti-vacuity: a parser that silently extracts nothing would pass the
        # subset check trivially. The real patch registers several relays.
        self.assertGreaterEqual(
            len(referenced), 5,
            f'too few hook scripts parsed from the patch ({referenced}); parser drift',
        )
        missing = sorted(referenced - _deployed_hook_files())
        self.assertEqual(
            missing, [],
            'settings.json.patch registers hook scripts with no plan.py deploy-'
            f'manifest entry (setup would invoke a file it never copies): {missing}',
        )

    def test_referenced_hook_templates_exist_on_disk(self):
        missing = sorted(
            rel for rel in _referenced_hook_files()
            if not _SHARED_TARGET_SOURCES.get(rel, _TEMPLATES / rel).is_file()
        )
        self.assertEqual(
            missing, [],
            f'settings.json.patch references hook templates absent from the bundle: {missing}',
        )

    def test_every_deployed_hook_has_a_uninstall_target(self):
        # The teardown-symmetry guard: a hook that setup deploys but uninstall
        # omits is orphaned on `daecore uninstall`. Checked PER SCOPE so a gap in
        # either the user- or project-scope list fails (a union would mask one).
        deployed = _deployed_hook_files()
        self.assertGreaterEqual(len(deployed), 5, 'too few deployed hooks parsed; parser drift')
        for scope in ('user', 'project'):
            orphaned = sorted(deployed - _uninstall_hook_files(scope))
            self.assertEqual(
                orphaned, [],
                f'hooks deployed by plan.py but never removed by {scope}-scope '
                f'uninstall (orphaned on teardown): {orphaned}',
            )

    def test_every_deployed_hook_is_a_detection_candidate(self):
        # The double-fire detector must list every deployed hook; a missing one
        # leaves a project-scope copy firing twice per event after the user-scope
        # default install.
        orphaned = sorted(_deployed_hook_files() - _detection_candidate_hooks())
        self.assertEqual(
            orphaned, [],
            'hooks deployed by plan.py but absent from the project-scope '
            f'double-fire detector (detection.py): {orphaned}',
        )

    def test_every_registered_sentinel_has_a_uninstall_teardown(self):
        # The settings.json teardown-symmetry guard (the original PostToolUse gap):
        # a hook the patch UPSERTS must have a matching uninstall json-remove
        # sentinel, else its settings.json entry survives uninstall.
        registered = _patch_upsert_sentinels()
        self.assertGreaterEqual(len(registered), 5, 'too few patch sentinels parsed; parser drift')
        orphaned = sorted(registered - _uninstall_json_sentinels())
        self.assertEqual(
            orphaned, [],
            'hooks registered in settings.json.patch with no uninstall json-remove '
            f'sentinel (entry survives teardown): {orphaned}',
        )


if __name__ == '__main__':
    unittest.main()
