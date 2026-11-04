"""PEP 610 provenance for the running distribution."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import release_notices  # noqa: E402


class DirectArtifactOriginTests:
    """PEP 610 provenance is what separates a registry runtime from a local one.

    An installer writes ``direct_url.json`` for a distribution it took from a
    path, archive, or URL, and writes nothing for one an index resolved. Only
    that absence licenses replacing the runtime from a registry, so every other
    reading — including no metadata at all — has to name a direct artifact.
    """

    @staticmethod
    def _with_metadata(monkeypatch, recorded, *, metadata_dir=None):
        # `_path` is the distribution's own metadata directory, which is the
        # only way to tell a record that is not there from one that could not
        # be opened -- `read_text` answers None for both.
        def distribution(_name):
            return SimpleNamespace(
                read_text=lambda _file: recorded,
                _path=metadata_dir,
            )

        monkeypatch.setattr(
            'importlib.metadata.distribution', distribution, raising=True,
        )

    def test_absent_record_reports_an_index_install(self, monkeypatch, tmp_path):
        self._with_metadata(monkeypatch, None, metadata_dir=tmp_path)

        assert release_notices.direct_artifact_origin() is None

    def test_an_unreadable_record_is_not_read_as_an_index_install(
        self, monkeypatch, tmp_path,
    ):
        # A record that exists but will not open -- permissions, a directory in
        # its place, a broken RECORD -- reaches this code as the same None an
        # index install produces. Trusting that would replace the exact artifact
        # under verification with whatever a registry serves.
        (tmp_path / 'direct_url.json').write_text('{}', encoding='utf-8')
        self._with_metadata(monkeypatch, None, metadata_dir=tmp_path)

        assert release_notices.direct_artifact_origin() == (
            'a local artifact whose recorded origin will not open'
        )

    def test_an_unlistable_metadata_directory_refuses(
        self, monkeypatch, tmp_path,
    ):
        # `.exists()` answers False for a directory it cannot traverse,
        # which would read a locked-down local install as an index one.
        # A listing that fails proves nothing about absence.
        self._with_metadata(
            monkeypatch, None, metadata_dir=tmp_path / 'not-there',
        )

        assert release_notices.direct_artifact_origin() == (
            'a source whose provenance cannot be read'
        )

    def test_a_file_standing_where_the_metadata_directory_should_be_refuses(
        self, monkeypatch, tmp_path,
    ):
        blocker = tmp_path / 'dist-info'
        blocker.write_text('', encoding='utf-8')
        self._with_metadata(monkeypatch, None, metadata_dir=blocker)

        assert release_notices.direct_artifact_origin() == (
            'a source whose provenance cannot be read'
        )

    def test_a_distribution_with_no_metadata_directory_refuses(self, monkeypatch):
        # Absence cannot be established at all, so it is not assumed.
        self._with_metadata(monkeypatch, None, metadata_dir=None)

        assert release_notices.direct_artifact_origin() == (
            'a source whose provenance cannot be read'
        )

    def test_recorded_url_is_reported_verbatim(self, monkeypatch):
        self._with_metadata(
            monkeypatch,
            json.dumps({'url': 'file:///C:/dist/daecore-0.2.0-py3-none-any.whl'}),
        )

        assert release_notices.direct_artifact_origin() == (
            'file:///C:/dist/daecore-0.2.0-py3-none-any.whl'
        )

    @pytest.mark.parametrize(
        'recorded',
        # The last three are valid JSON that is not an object: they parse
        # cleanly and have no `url`, so reading one as a mapping would raise
        # an AttributeError straight out of a refusal path.
        ['{not json', '{}', '{"url": 5}', 'null', '[]', '"file:///x"'],
    )
    def test_unusable_record_still_reports_a_direct_artifact(
        self, monkeypatch, recorded,
    ):
        self._with_metadata(monkeypatch, recorded)

        assert release_notices.direct_artifact_origin() == 'an unnamed local artifact'

    def test_missing_distribution_is_not_read_as_an_index_install(
        self, monkeypatch,
    ):
        from importlib.metadata import PackageNotFoundError

        def absent(_name):
            raise PackageNotFoundError('daecore')

        monkeypatch.setattr('importlib.metadata.distribution', absent)

        assert release_notices.direct_artifact_origin() == (
            'a source with no installed distribution metadata'
        )


def test_the_real_distribution_metadata_layout_still_holds() -> None:
    """The absence check reads a private attribute; pin it to the real API.

    ``Distribution.read_text`` cannot distinguish an absent record from an
    unreadable one, so the check falls back to the distribution's own metadata
    directory. That directory is exposed as ``_path``, which is not public --
    if a CPython release moves it, every caller silently starts reading
    "unreadable" as "an index installed this".
    """
    from importlib.metadata import distribution
    from pathlib import Path

    # pytest is installed in the interpreter running this test.
    metadata_dir = getattr(distribution('pytest'), '_path', None)

    assert metadata_dir is not None
    assert Path(metadata_dir).is_dir()
    assert Path(metadata_dir).name.endswith('.dist-info')
