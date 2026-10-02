"""Which runtimes a bare `daecore update` may replace from a registry.

A registry replacement is only like-for-like when an index resolved the
installation in the first place. A runtime installed from an exact local
artifact — a custody-verified wheel under verification, an editable
checkout — has no recorded source tree either, and resolving it to the
published name would swap out the very bytes under test.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import update_commands as up
from daecore.daemon import update, update_state

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


class ResolveSourceProvenanceTests(unittest.TestCase):
    def test_an_index_installed_runtime_resolves_to_the_published_name(self):
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(update, "direct_artifact_origin", return_value=None):
            self.assertEqual(up.resolve_source(None), "daecore")

    def test_a_local_artifact_runtime_refuses_a_registry_replacement(self):
        """The exact artifact under verification is not silently swapped out."""
        wheel = "file:///C:/dist/daecore-0.2.0-py3-none-any.whl"
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(
                    update, "direct_artifact_origin", return_value=wheel,
                ):
            with self.assertRaises(ValueError) as raised:
                up.resolve_source(None)
        message = str(raised.exception)
        self.assertIn(wheel, message)
        self.assertIn("--source <local-tree>", message)

    def test_unprovable_provenance_refuses_rather_than_assuming_the_index(self):
        with mock.patch.object(update_state, "read_update_state", return_value=None), \
                mock.patch.object(
                    update,
                    "direct_artifact_origin",
                    return_value="an installation whose distribution metadata is unavailable",
                ):
            with self.assertRaisesRegex(ValueError, "not from a package index"):
                up.resolve_source(None)

    def test_a_recorded_local_tree_outranks_the_provenance_probe(self):
        """A tree the operator already named is the answer; do not re-derive it."""
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            state = update_state.UpdateState(
                source_kind="local",
                installed_version="1.0.0",
                runtime_target="C:/runtime",
                source_path=tmp,
                source_hash="a" * 64,
            )
            with mock.patch.object(update_state, "read_update_state", return_value=state), \
                    mock.patch.object(
                        update, "direct_artifact_origin",
                    ) as probe:
                self.assertEqual(up.resolve_source(None), str(Path(tmp).resolve()))
            probe.assert_not_called()
