"""The Stage-2 admission gate is surfaced with a `detecting relevant files`
loader on the user-facing build path, and stays silent everywhere else.
Background: a toml-less workspace's knowledge-vs-junk gate can cold-load the
embedder (slow, GPU). On the global-index BUILD it runs inside the per-workspace
collection loop, BEFORE the `ingesting` bar exists, so without a loader it reads
as a blank GPU hang. The non-build callers (signature fold, recall, watcher)
pass embed_for_admission=False, load no model, and must print nothing.

These tests mock the admission cascade itself (its correctness is covered in
tests/admission) and pin only the loader wiring: shown iff embed_for_admission,
and the embed_fn is threaded only on that path.
"""
from __future__ import annotations

import dataclasses
import io
import tempfile
import types
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from daecore.admission import prototypes
from daecore.retrieval import workspace_resolution
from daecore.retrieval.workspace_admission import AdmissionPass, WorkspaceAdmission


@dataclasses.dataclass
class _FakeCfg:
    """Minimal stand-in for the Config that load_config returns."""
    is_global: bool = True
    repo_root: Path = Path('.')
    sources: tuple = ()
    discovery_inventory: object | None = None
    admission_report: object | None = None
    discovery_snapshot_required: bool = False
    discovery_content_snapshot_store: object | None = None


def _report():
    """Minimal admission report carrying the build-snapshot seam."""
    return types.SimpleNamespace(
        content_snapshot_store=None,
        discovery_inventory=None,
    )


class AdmissionLoaderTuiTests:
    def _run(self, *, embed_for_admission: bool):
        """Resolve a toml-less workspace with the admission cascade mocked;
        return (returned_cfg, captured_stderr, classify_mock). The fake embedder `m` is
        qualified with the GTE bands: the resolver refuses a model without Stage-3 bands."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.dict(prototypes.ADMISSION_BANDS, {'m': prototypes.RELEASE_BANDS}), \
                 mock.patch('daecore.admission.cascade.classify_workspace') as classify, \
                 mock.patch('daecore.admission.source_naming.build_config_data', return_value={}), \
                 mock.patch(
                     'daecore.config.load_config',
                     return_value=_FakeCfg(repo_root=root),
                 ):
                classify.return_value = _report()
                buf = io.StringIO()
                with redirect_stderr(buf):
                    cfg = workspace_resolution.autodetect_workspace_config(
                        WorkspaceAdmission(root, 'm'),
                        admission_pass=AdmissionPass(embed=embed_for_admission),
                    )
                return cfg, buf.getvalue(), classify

    def test_build_path_shows_loader_and_threads_embed_fn(self):
        cfg, out, classify = self._run(embed_for_admission=True)
        assert isinstance(cfg, _FakeCfg)
        assert 'detecting relevant files' in out
        # the build path actually arms the Stage-3 embedder (lazy inside the fn)
        assert classify.call_args.kwargs['embed_fn'] is not None

    def test_non_build_path_is_silent_and_loads_no_model(self):
        cfg, out, classify = self._run(embed_for_admission=False)
        assert isinstance(cfg, _FakeCfg)
        assert 'detecting relevant files' not in out
        assert classify.call_args.kwargs['embed_fn'] is None

    def test_loader_names_the_workspace(self):
        # disambiguates which workspace is being scanned during a multi-workspace
        # global build (the per-workspace chunk line uses the same name).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with mock.patch.dict(prototypes.ADMISSION_BANDS, {'m': prototypes.RELEASE_BANDS}), \
                 mock.patch('daecore.admission.cascade.classify_workspace', return_value=_report()), \
                 mock.patch('daecore.admission.source_naming.build_config_data', return_value={}), \
                 mock.patch(
                     'daecore.config.load_config',
                     return_value=_FakeCfg(repo_root=root),
                 ):
                buf = io.StringIO()
                with redirect_stderr(buf):
                    workspace_resolution.autodetect_workspace_config(
                        WorkspaceAdmission(root, 'm'), admission_pass=AdmissionPass(embed=True),
                    )
                assert root.name in buf.getvalue()
