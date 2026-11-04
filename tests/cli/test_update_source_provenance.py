"""Which runtimes a bare `daecore update` may replace from a registry.

A registry replacement is only like-for-like when an index resolved the
installation in the first place. A runtime installed from an exact local
artifact — a custody-verified wheel under verification, an editable
checkout — has no recorded source tree either, and resolving it to the
published name would swap out the very bytes under test.
"""
from unittest import mock

import pytest

from daecore.cli import update_currency
from daecore.daemon import (
    release_notices,
    update_state,
)

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


class ResolveSourceProvenanceTests:
    def test_an_index_installed_runtime_resolves_to_the_published_name(self):
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(release_notices, "direct_artifact_origin", return_value=None):
            assert update_currency.resolve_source(None) == "daecore"

    def test_a_local_artifact_runtime_refuses_a_registry_replacement(self):
        """The exact artifact under verification is not silently swapped out."""
        wheel = "file:///C:/dist/daecore-0.2.0-py3-none-any.whl"
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(
                    release_notices, "direct_artifact_origin", return_value=wheel,
                ):
            with pytest.raises(ValueError) as raised:
                update_currency.resolve_source(None)
        message = str(raised.value)
        assert wheel in message
        assert "--source <local-tree>" in message

    def test_unprovable_provenance_refuses_rather_than_assuming_the_index(self):
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(
                    release_notices,
                    "direct_artifact_origin",
                    return_value="an installation whose distribution metadata is unavailable",
                ):
            with pytest.raises(ValueError, match="not from a package index"):
                update_currency.resolve_source(None)

    def test_a_recorded_local_tree_outranks_the_provenance_probe(self, tmp_path):
        """A tree the operator already named is the answer; do not re-derive it."""
        (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        state = update_state.UpdateState(
            source_kind="local",
            installed_version="1.0.0",
            runtime_target="C:/runtime",
            source_path=str(tmp_path),
            source_hash="a" * 64,
        )
        with mock.patch.object(update_state, "read_update_state", return_value=state), \
                mock.patch.object(
                    release_notices, "direct_artifact_origin",
                ) as probe:
            assert update_currency.resolve_source(None) == str(tmp_path.resolve())
        probe.assert_not_called()
