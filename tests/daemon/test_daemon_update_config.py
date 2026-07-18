"""Auto-update config writer regression coverage.

Round-trip: disable writes auto=false, enable rewrites auto=true, and the
sequence preserves any untouched tables and comments in daecore.toml.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.update_config import get_auto_update, set_auto_update  # noqa: E402


class SetAutoUpdateTests:
    # Config writes are guarded mutations; run under the registered
    # configuration authority like every production caller.
    def test_disable_writes_auto_false_into_new_file(
        self, tmp_path, configuration_authority,
    ):
        path = set_auto_update(project_root=tmp_path, enabled=False)
        assert path == tmp_path / 'daecore.toml'
        assert get_auto_update(project_root=tmp_path) is False

    def test_enable_writes_auto_true(self, tmp_path, configuration_authority):
        set_auto_update(project_root=tmp_path, enabled=True)
        assert get_auto_update(project_root=tmp_path) is True

    def test_round_trip_disable_then_enable_then_disable(
        self, tmp_path, configuration_authority,
    ):
        set_auto_update(project_root=tmp_path, enabled=False)
        assert get_auto_update(project_root=tmp_path) is False
        set_auto_update(project_root=tmp_path, enabled=True)
        assert get_auto_update(project_root=tmp_path) is True
        set_auto_update(project_root=tmp_path, enabled=False)
        assert get_auto_update(project_root=tmp_path) is False

    def test_preserves_unrelated_tables_and_comments(
        self, tmp_path, configuration_authority,
    ):
        config_path = tmp_path / 'daecore.toml'
        config_path.write_text(
            '# Top comment\n'
            '[sources]\n'
            'doc_glob = "docs/**/*.md"  # inline comment\n'
            '\n'
            '[recall.cross_workspace]\n'
            'default = "all"\n',
            encoding='utf-8',
        )
        set_auto_update(project_root=tmp_path, enabled=False)
        text = config_path.read_text(encoding='utf-8')
        assert '# Top comment' in text
        assert '[sources]' in text
        assert 'doc_glob' in text
        assert '# inline comment' in text
        assert '[recall.cross_workspace]' in text
        assert 'default = "all"' in text
        assert '[update]' in text
        assert 'auto = false' in text


class GetAutoUpdateTests:
    def test_missing_file_returns_none(self, tmp_path):
        assert get_auto_update(project_root=tmp_path) is None

    def test_file_without_update_section_returns_none(self, tmp_path):
        (tmp_path / 'daecore.toml').write_text(
            '[sources]\nfoo = "bar"\n', encoding='utf-8',
        )
        assert get_auto_update(project_root=tmp_path) is None

    def test_update_section_without_auto_key_returns_none(self, tmp_path):
        (tmp_path / 'daecore.toml').write_text(
            '[update]\nother = "value"\n', encoding='utf-8',
        )
        assert get_auto_update(project_root=tmp_path) is None

    def test_corrupt_toml_returns_none(self, tmp_path):
        (tmp_path / 'daecore.toml').write_text(
            '[this is not = valid toml',
            encoding='utf-8',
        )
        assert get_auto_update(project_root=tmp_path) is None
