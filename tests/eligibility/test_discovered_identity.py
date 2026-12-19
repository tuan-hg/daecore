"""A discovered file keeps its identity as neighboring files arrive or vanish."""
from __future__ import annotations

from daecore.config import SourceConfig
from daecore.eligibility.survey_walk import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore


def test_a_discovered_file_keeps_its_lane_and_spelling_when_a_sibling_disappears(tmp_path):
    declared = tmp_path / 'declared.md'
    declared.write_bytes(b'declared')
    guide = tmp_path / 'Guide.MD'
    guide.write_bytes(b'guide')
    sibling = tmp_path / 'another.md'
    sibling.write_bytes(b'another')

    def members():
        look = survey_workspace(tmp_path, declarations=(SourceConfig(name='docs', path='declared.md'),),
                                discovers=True, ignore_rules=WorkspaceIgnore(tmp_path))
        assert look.complete
        return {key: (file.lane, file.source_name) for key, file in look.files.items()}

    before = members()
    assert before == {'Guide.MD': ('discovered', None), 'another.md': ('discovered', None),
                      'declared.md': ('declared', 'docs')}
    sibling.unlink()
    assert members() == {key: owner for key, owner in before.items() if key != 'another.md'}
