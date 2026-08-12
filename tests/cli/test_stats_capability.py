"""`reports stats` — the merged capability report and its envelope shape.
The retired `report info` payload now lives under `reports stats --json`.
Index/exit parity and classifier identity have focused sibling suites."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import exit_codes, retrieval_commands
from daecore.cli.retrieval_commands import reports
from daecore.storage.schema import SCHEMA_VERSION


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


class ResolveModesTests(unittest.TestCase):
    """Feature flags must report EFFECTIVE behavior, normalised as the searcher
    normalises them — not raw env strings."""

    def _modes(self, env):
        import daecore.envconf as ec
        with mock.patch.object(ec, 'get', side_effect=lambda k: env.get(k)):
            return reports._resolve_modes()

    def test_unset_defaults(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': '',
            'DAECORE_RERANK_MODE': '',
            'DAECORE_PARAPHRASE_ROUTE': True,
        })
        self.assertEqual(m['oci_rank'], 'on')          # '' -> on
        self.assertEqual(m['rerank'], 'off')           # '' -> off (fused order)
        self.assertTrue(m['paraphrase_route'])
        self.assertEqual(m['facet_weight'], 0.15)      # the OCI facet axis weight

    def test_explicit_overrides(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': 'shadow',
            'DAECORE_RERANK_MODE': 'replace',
            'DAECORE_PARAPHRASE_ROUTE': False,
        })
        self.assertEqual(m['oci_rank'], 'shadow')
        self.assertEqual(m['rerank'], 'replace')
        self.assertFalse(m['paraphrase_route'])

    def test_invalid_oci_mode_falls_back_to_on(self):
        m = self._modes({
            'DAECORE_OCI_RANK_MODE': 'bogus',
            'DAECORE_RERANK_MODE': 'bogus',
            'DAECORE_PARAPHRASE_ROUTE': True,
        })
        self.assertEqual(m['oci_rank'], 'on')   # unknown mode -> safe default
        self.assertEqual(m['rerank'], 'off')    # unknown rerank -> fused order


def _args(**kw):
    base = {'config': None, 'json': True, 'verbose': False}
    base.update(kw)
    return argparse.Namespace(**base)


def _config_stub(index_path):
    cfg = mock.Mock()
    cfg.embedder_model = 'BAAI/bge-base-en-v1.5'
    cfg.reranker_model = 'jinaai/jina-reranker-v1-turbo-en'
    cfg.index_path = index_path
    return cfg


def _run_json(args):
    """Run cmd_stats in --json mode; return (exit_code, parsed_envelope)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = reports.cmd_stats(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def test_full_success_envelope_and_exit_zero(tmp_path):
    idx = {
        'schema': str(SCHEMA_VERSION),
        'chunks': 5,
        'embedder_dim': '768',
        'indexed_at': None,
    }
    profile = SimpleNamespace(
        exists=True,
        schema_version=idx['schema'],
        chunk_count=idx['chunks'],
        embedder_dim=idx['embedder_dim'],
        indexed_at=idx['indexed_at'],
    )
    with mock.patch('daecore.cli.common._load_config', return_value=_config_stub(tmp_path / 'index.db')), \
         mock.patch('daecore.storage.read_index_profile', return_value=profile), \
         mock.patch('daecore.inference.comprehension_classifier.available', return_value=True):
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    # every capability field survives the wrap unchanged (additive-only).
    assert obj['embedder'] == 'BAAI/bge-base-en-v1.5'
    assert obj['reranker'] == 'jinaai/jina-reranker-v1-turbo-en'
    assert obj['index'] == idx
    assert obj['classifier_available'] is True
    assert 'modes' in obj
    assert 'version' in obj
    assert 'home' in obj
    # a clean run carries neither degraded-state marker.
    assert 'config_error' not in obj
    assert 'index_error' not in obj


def test_unexpected_gather_fault_emits_error_envelope_not_prose():
    # Machine contract: --json must emit ONE parseable envelope even when an
    # UNEXPECTED leg faults — not the config/index legs the gather already
    # turns into fields, but e.g. classifier discovery.
    with mock.patch(
        'daecore.inference.comprehension_classifier.available',
        side_effect=PermissionError('cannot read classifier dir'),
    ):
        code, obj = _run_json(_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'cannot read classifier dir' in obj['error']


def test_missing_index_still_renders_the_capability_panel(tmp_path):
    """A fresh install is exactly when the capability facts matter.

    The retired `report info` worked before anything was indexed. If the
    merged verb withheld version/home/models/modes behind the missing index,
    that view would be unreachable on the install it is most useful for. The
    refusal itself stays loud and non-zero — the absent index IS actionable.
    """
    profile = SimpleNamespace(exists=False, resolved_index_path=tmp_path / 'index.db')
    out, err = io.StringIO(), io.StringIO()
    config_loader = mock.Mock(return_value=_config_stub(tmp_path / 'index.db'))
    with mock.patch('daecore.cli.retrieval_commands._load_config', config_loader), \
         mock.patch('daecore.storage.read_index_profile', return_value=profile), \
         mock.patch('daecore.inference.comprehension_classifier.available',
                    return_value=True), \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = reports.cmd_stats(_args(json=False))

    config_loader.assert_called_once()
    assert code == exit_codes.FAILED
    rendered = out.getvalue()
    for token in ('Install', 'version', 'home', 'classifier'):
        assert token in rendered, token
    # The panel must show effective VALUES, not the mode dict's field names.
    # Iterating a mapping yields keys, which is how this panel once printed
    # `oci_rank, facet_weight, rerank, paraphrase_route` — field names an
    # operator did not ask about, and no answer to the ones they did.
    assert 'oci rank' in rendered and 'paraphrase route' in rendered
    for raw_key in ('oci_rank', 'facet_weight', 'paraphrase_route'):
        assert raw_key not in rendered, raw_key
    assert 'no index' in err.getvalue()
    assert 'daecore refresh' in err.getvalue()


def test_malformed_config_is_reported_without_crashing(capsys):
    with mock.patch(
        'daecore.cli.retrieval_commands._load_config',
        side_effect=ValueError('invalid daecore.toml'),
    ):
        code = reports.cmd_stats(_args(json=False))

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert 'Install' in captured.out
    assert 'config' in captured.out
    assert 'invalid daecore.toml' in captured.out
    assert 'Traceback' not in captured.err


def test_human_render_includes_retrieval_behavior_panel(tmp_path):
    # The human leg gains the retrieval panel the retired `report info`
    # carried: effective oci/rerank/paraphrase modes + classifier presence.
    profile = SimpleNamespace(
        exists=True,
        resolved_index_path=tmp_path / 'index.db',
        chunk_count=5,
        embedder_model='BAAI/bge-base-en-v1.5',
        embedder_dim='768',
        schema_version=str(SCHEMA_VERSION),
        index_config_hash='abc123',
        indexed_at=None,
        last_index_duration_ms=None,
        generation=7,
        source_counts={'docs': 5},
    )
    modes = {
        'oci_rank': 'on', 'facet_weight': 0.15,
        'rerank': 'off', 'paraphrase_route': False,
    }
    buf = io.StringIO()
    with mock.patch('daecore.cli.retrieval_commands._load_config',
                    return_value=_config_stub(tmp_path / 'index.db')), \
         mock.patch('daecore.storage.read_index_profile', return_value=profile), \
         mock.patch.object(reports, '_resolve_modes', return_value=modes), \
         mock.patch('daecore.inference.comprehension_classifier.available',
                    return_value=False), \
         contextlib.redirect_stdout(buf):
        code = reports.cmd_stats(_args(json=False))
    out = buf.getvalue()
    assert code == exit_codes.OK
    for token in ('Install', 'version', 'home', 'retrieval', 'oci rank', 'rerank', 'paraphrase route',
                  'classifier', 'opt-in (unset)', 'facet'):
        assert token in out, token


def test_report_stats_zero_state_is_a_precondition_with_exact_refresh_fix(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: _config_stub(tmp_path / "missing-index.db"),
    )

    code = reports.cmd_stats(_args(json=False))

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert "\u2717 no index" in captured.err
    assert "fix: daecore refresh" in captured.err
    assert "ERROR:" not in captured.err
    assert "Traceback" not in captured.err
    # Capabilities remain valid before indexing; index statistics do not.
    assert "Install" in captured.out
    assert not {'chunks', 'generation', 'schema'} & set(captured.out.lower().split())
