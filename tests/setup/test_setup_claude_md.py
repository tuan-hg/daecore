"""Coverage for the CLAUDE.md scoped-instructions install + uninstall path.

Covers `iter_claude_md_paths`, `_detect_claude_md`, `_plan_claude_md`, and the
matching uninstall enumeration. Mirrors the patterns from
`test_setup_merge.py` (MarkdownSectionEngine action paths) and
`test_uninstall.py` (build + apply round-trip).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.detection import (  # noqa: E402
    _detect_claude_md,
    iter_claude_md_paths,
)
from daecore.setup.merge import MergeAction  # noqa: E402
from daecore.setup.plan import _plan_claude_md  # noqa: E402
from daecore.setup.render import build_render_params  # noqa: E402
from daecore.setup.uninstall import (  # noqa: E402
    apply_uninstall,
    build_uninstall_plan,
)

SECTION_MARKER = 'daecore-setup:begin section=daecore-memory-layer'


@pytest.fixture
def project_with_claude_md(tmp_path: Path) -> Path:
    """Workspace with root CLAUDE.md + 3 scoped + 2 inside skip-dirs.

    The two skip-dir CLAUDE.md files (`node_modules/...`, `.venv/...`) must
    never appear in the walk output. The four authored files mirror a
    monorepo layout (root + api + apps/web + risk-ml).
    """
    (tmp_path / 'CLAUDE.md').write_text(
        '# Root project\n\nProject-level rules.\n', encoding='utf-8',
    )
    api = tmp_path / 'api'
    api.mkdir()
    (api / 'CLAUDE.md').write_text(
        '# API\n\nNestJS scoped.\n', encoding='utf-8',
    )
    web = tmp_path / 'apps' / 'web'
    web.mkdir(parents=True)
    (web / 'CLAUDE.md').write_text(
        '# Web\n\nNext.js scoped.\n', encoding='utf-8',
    )
    ml = tmp_path / 'risk-ml'
    ml.mkdir()
    (ml / 'CLAUDE.md').write_text(
        '# Risk ML\n\nPython scoped.\n', encoding='utf-8',
    )
    # Vendor + venv + test-fixture + example CLAUDE.md that must be filtered out.
    node = tmp_path / 'node_modules' / 'some-pkg'
    node.mkdir(parents=True)
    (node / 'CLAUDE.md').write_text(
        '# Vendor CLAUDE.md — must NOT be detected.\n', encoding='utf-8',
    )
    venv = tmp_path / '.venv' / 'lib'
    venv.mkdir(parents=True)
    (venv / 'CLAUDE.md').write_text(
        '# Venv CLAUDE.md — must NOT be detected.\n', encoding='utf-8',
    )
    fixtures = tmp_path / 'tests' / 'fixtures' / 'sample-project'
    fixtures.mkdir(parents=True)
    (fixtures / 'CLAUDE.md').write_text(
        '# Fixture CLAUDE.md — must NOT be detected.\n', encoding='utf-8',
    )
    examples = tmp_path / 'docs' / 'examples' / 'bad-prompt'
    examples.mkdir(parents=True)
    (examples / 'CLAUDE.md').write_text(
        '# Example CLAUDE.md — must NOT be detected.\n', encoding='utf-8',
    )
    return tmp_path


class WalkTests:
    """`iter_claude_md_paths` finds every authored CLAUDE.md and only those."""

    def test_walk_finds_root_and_subdirs(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        names = {
            str(p.relative_to(project_with_claude_md)).replace('\\', '/')
            for p in paths
        }
        assert 'CLAUDE.md' in names
        assert 'api/CLAUDE.md' in names
        assert 'apps/web/CLAUDE.md' in names
        assert 'risk-ml/CLAUDE.md' in names

    def test_walk_skips_node_modules(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        for p in paths:
            assert 'node_modules' not in p.parts, f'node_modules leaked: {p}'

    def test_walk_skips_venv(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        for p in paths:
            assert '.venv' not in p.parts, f'.venv leaked: {p}'

    def test_walk_skips_fixtures(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        for p in paths:
            assert 'fixtures' not in p.parts, f'fixtures leaked: {p}'

    def test_walk_skips_examples(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        for p in paths:
            assert 'examples' not in p.parts, f'examples leaked: {p}'

    def test_walk_returns_sorted(self, project_with_claude_md: Path):
        paths = iter_claude_md_paths(project_with_claude_md)
        assert paths == sorted(paths)

    def test_empty_root_returns_empty(self, tmp_path: Path):
        assert iter_claude_md_paths(tmp_path) == []

    def test_missing_root_returns_empty(self, tmp_path: Path):
        assert iter_claude_md_paths(tmp_path / 'does-not-exist') == []

    def test_git_workspace_skips_ignored_generated_trees(self, tmp_path: Path):
        subprocess.run(
            ['git', 'init', '--quiet', str(tmp_path)],
            check=True,
            capture_output=True,
        )
        (tmp_path / '.gitignore').write_text('generated/\n', encoding='utf-8')
        visible = tmp_path / 'services' / 'api'
        visible.mkdir(parents=True)
        (visible / 'CLAUDE.md').write_text('# Authored\n', encoding='utf-8')
        ignored = tmp_path / 'generated' / 'deep' / 'fixture'
        ignored.mkdir(parents=True)
        (ignored / 'CLAUDE.md').write_text('# Generated copy\n', encoding='utf-8')

        paths = iter_claude_md_paths(tmp_path)

        assert paths == [visible / 'CLAUDE.md']

    def test_git_workspace_keeps_ignored_authored_claude_md(self, tmp_path: Path):
        subprocess.run(
            ['git', 'init', '--quiet', str(tmp_path)],
            check=True,
            capture_output=True,
        )
        (tmp_path / '.gitignore').write_text('.operator/\n', encoding='utf-8')
        ignored_authored = tmp_path / '.operator' / 'CLAUDE.md'
        ignored_authored.parent.mkdir()
        ignored_authored.write_text('# Private operator rules\n', encoding='utf-8')

        paths = iter_claude_md_paths(tmp_path)

        assert paths == [ignored_authored]


class DetectClaudeMdTests:
    """`_detect_claude_md` exposes a HostSignal in line with the other hosts."""

    def test_detected_when_files_present(self, project_with_claude_md: Path):
        sig = _detect_claude_md(project_with_claude_md)
        assert sig.host == 'claude_md'
        assert sig.detected is True
        # 4 authored files; vendor and venv copies must be excluded.
        assert len(sig.project_paths) == 4

    def test_not_detected_when_absent(self, tmp_path: Path):
        sig = _detect_claude_md(tmp_path)
        assert sig.host == 'claude_md'
        assert sig.detected is False
        assert sig.project_paths == ()


class PlanClaudeMdTests:
    """Install plan exercises every MergeAction path the engine ships."""

    def _params(self):
        return build_render_params(daecore_version='1.0.0')

    def test_plan_merge_section_for_each_file(self, project_with_claude_md: Path):
        sig = _detect_claude_md(project_with_claude_md)
        host_plan = _plan_claude_md(sig, self._params(), project_with_claude_md)
        assert host_plan.host == 'claude_md'
        assert host_plan.enabled is True
        assert len(host_plan.items) == 4
        for item in host_plan.items:
            # File exists, section absent → MERGE_SECTION.
            assert item.merge_plan.action == MergeAction.MERGE_SECTION

    def test_plan_noop_after_apply(self, project_with_claude_md: Path):
        sig = _detect_claude_md(project_with_claude_md)
        host_plan = _plan_claude_md(sig, self._params(), project_with_claude_md)
        for item in host_plan.items:
            item.engine.apply(item.target_path, item.merge_plan)

        sig2 = _detect_claude_md(project_with_claude_md)
        host_plan2 = _plan_claude_md(sig2, self._params(), project_with_claude_md)
        for item in host_plan2.items:
            assert item.merge_plan.action == MergeAction.NOOP, (
                f'expected NOOP after apply, got {item.merge_plan.action} '
                f'on {item.target_path}: {item.merge_plan.rationale}'
            )

    def test_plan_customized_on_section_edit(self, project_with_claude_md: Path):
        sig = _detect_claude_md(project_with_claude_md)
        host_plan = _plan_claude_md(sig, self._params(), project_with_claude_md)
        for item in host_plan.items:
            item.engine.apply(item.target_path, item.merge_plan)

        from daecore.agent_use.policy import POLICY_VERSION

        target = project_with_claude_md / 'api' / 'CLAUDE.md'
        original = target.read_text(encoding='utf-8')
        edited = original.replace(
            f'Daecore agent-use policy ({POLICY_VERSION})', 'USER EDIT IN PLACE',
        )
        # The edit has to actually land, or the test would assert CUSTOMIZED
        # against an untouched file and pass for the wrong reason.
        assert edited != original
        target.write_text(edited, encoding='utf-8')

        sig2 = _detect_claude_md(project_with_claude_md)
        host_plan2 = _plan_claude_md(sig2, self._params(), project_with_claude_md)
        edited_items = [i for i in host_plan2.items if i.target_path == target]
        assert len(edited_items) == 1
        assert edited_items[0].merge_plan.action == MergeAction.CUSTOMIZED

    def test_plan_preserves_surrounding_prose(self, project_with_claude_md: Path):
        sig = _detect_claude_md(project_with_claude_md)
        host_plan = _plan_claude_md(sig, self._params(), project_with_claude_md)
        for item in host_plan.items:
            item.engine.apply(item.target_path, item.merge_plan)

        api_text = (project_with_claude_md / 'api' / 'CLAUDE.md').read_text(
            encoding='utf-8'
        )
        assert '# API' in api_text
        assert 'NestJS scoped.' in api_text
        assert SECTION_MARKER in api_text

    def test_plan_empty_signal_returns_empty_items(self, tmp_path: Path):
        sig = _detect_claude_md(tmp_path)
        host_plan = _plan_claude_md(sig, self._params(), tmp_path)
        assert host_plan.host == 'claude_md'
        assert host_plan.enabled is True
        assert host_plan.items == []


class UninstallClaudeMdTests:
    """Uninstall walks the same set as install; remove is idempotent."""

    def _params(self):
        return build_render_params(daecore_version='1.0.0')

    def _install(self, project_root: Path) -> None:
        sig = _detect_claude_md(project_root)
        host_plan = _plan_claude_md(sig, self._params(), project_root)
        for item in host_plan.items:
            item.engine.apply(item.target_path, item.merge_plan)

    def test_uninstall_removes_section_from_each_file(
        self, project_with_claude_md: Path,
    ):
        self._install(project_with_claude_md)

        items = build_uninstall_plan(project_with_claude_md, scope='project')
        md_items = [
            i for i in items
            if i.kind == 'markdown-remove-section'
            and i.target_path.name == 'CLAUDE.md'
        ]
        assert len(md_items) == 4

        reports = apply_uninstall(items)
        removed = [
            r for r in reports
            if r.status == 'removed' and r.item.target_path.name == 'CLAUDE.md'
        ]
        assert len(removed) == 4
        for r in removed:
            text = r.item.target_path.read_text(encoding='utf-8')
            assert SECTION_MARKER not in text

    def test_uninstall_idempotent(self, project_with_claude_md: Path):
        self._install(project_with_claude_md)

        first = apply_uninstall(
            build_uninstall_plan(project_with_claude_md, scope='project')
        )
        assert any(
            r.status == 'removed' and r.item.target_path.name == 'CLAUDE.md'
            for r in first
        )

        second = apply_uninstall(
            build_uninstall_plan(project_with_claude_md, scope='project')
        )
        for r in second:
            if r.item.target_path.name == 'CLAUDE.md':
                assert r.status == 'noop', (
                    f'expected noop, got {r.status} on {r.item.target_path}: '
                    f'{r.detail}'
                )

    def test_uninstall_preserves_surrounding_prose(
        self, project_with_claude_md: Path,
    ):
        self._install(project_with_claude_md)
        apply_uninstall(
            build_uninstall_plan(project_with_claude_md, scope='project')
        )
        api_text = (project_with_claude_md / 'api' / 'CLAUDE.md').read_text(
            encoding='utf-8'
        )
        assert '# API' in api_text
        assert 'NestJS scoped.' in api_text
        assert SECTION_MARKER not in api_text

    def test_round_trip_install_uninstall_install(
        self, project_with_claude_md: Path,
    ):
        self._install(project_with_claude_md)
        for p in iter_claude_md_paths(project_with_claude_md):
            assert SECTION_MARKER in p.read_text(encoding='utf-8'), p

        apply_uninstall(
            build_uninstall_plan(project_with_claude_md, scope='project')
        )
        for p in iter_claude_md_paths(project_with_claude_md):
            assert SECTION_MARKER not in p.read_text(encoding='utf-8'), p

        self._install(project_with_claude_md)
        for p in iter_claude_md_paths(project_with_claude_md):
            assert SECTION_MARKER in p.read_text(encoding='utf-8'), p
