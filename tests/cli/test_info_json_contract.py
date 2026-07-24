"""`report info --json` machine contract.

Exercises the versioned envelope (`machine.emit_success`) around `_gather`'s
existing payload across the states `_gather` itself can produce: a fully
loaded workspace, a config that fails to load (degraded), and a loaded
workspace with no index yet (a legitimate zero state, not an error).

`info` has no "drift" state to fixture -- that concept (stored vs. package
fingerprint mismatch) belongs to `reconcile`, which `info` neither detects
nor reconciles. `_gather`'s two EXPECTED fallible legs (config load, index
read) degrade into `config_error` / `index_error` fields and still come back
`ok:true`; an UNEXPECTED fault in any other leg (e.g. a classifier-discovery
PermissionError) is wrapped into a versioned error envelope (`ok:false`,
exit FAILED) so a machine consumer parses ONE object -- never styled prose --
on any failure.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli import info_commands as info
from daecore.storage.schema import SCHEMA_VERSION


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _args(**kw):
    base = {'config': None, 'json': True}
    base.update(kw)
    return argparse.Namespace(**base)


def _config_stub(index_path):
    cfg = mock.Mock()
    cfg.embedder_model = 'BAAI/bge-base-en-v1.5'
    cfg.reranker_model = 'jinaai/jina-reranker-v1-turbo-en'
    cfg.index_path = index_path
    return cfg


def _run_json(args):
    """Run cmd_info in --json mode; return (exit_code, parsed_envelope)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = info.cmd_info(args)
    line = buf.getvalue().strip()
    return code, json.loads(line)


def test_full_success_envelope_and_exit_zero(tmp_path):
    idx = {
        'schema': str(SCHEMA_VERSION),
        'chunks': 5,
        'embedder_dim': '768',
        'indexed_at': None,
    }
    with mock.patch.object(info, '_load_config', return_value=_config_stub(tmp_path / 'index.db')), \
         mock.patch.object(info, '_index_facts', return_value=idx), \
         mock.patch('daecore.inference.comprehension_classifier.available', return_value=True):
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    # every `_gather` field survives the wrap unchanged (additive-only).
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


def test_unloadable_config_degrades_still_ok_true():
    with mock.patch.object(info, '_load_config', side_effect=RuntimeError('malformed daecore.toml')), \
         mock.patch('daecore.inference.comprehension_classifier.available', return_value=False):
        code, obj = _run_json(_args())

    # A config that fails to load (malformed toml, unreadable file, etc.)
    # still produces a valid (empty/partial) report, not a failed command --
    # `ok` tracks "produced a valid result", not a domain verdict on the
    # workspace's health. Note this is distinct from a merely ABSENT
    # daecore.toml: `_load_config` resolves that case to defaults rather
    # than raising, so it never reaches this branch (see the no-index test
    # below for the all-defaults shape).
    assert code == exit_codes.OK
    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert obj['embedder'] is None
    assert obj['reranker'] is None
    assert obj['index'] is None
    assert 'malformed daecore.toml' in obj['config_error']


def test_no_index_reports_null_not_an_error(tmp_path):
    with mock.patch.object(info, '_load_config', return_value=_config_stub(tmp_path / 'index.db')), \
         mock.patch.object(info, '_index_facts', return_value=None), \
         mock.patch('daecore.inference.comprehension_classifier.available', return_value=False):
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['ok'] is True
    assert obj['index'] is None
    assert 'index_error' not in obj  # no index yet is a state, not a failure
    assert obj['embedder'] == 'BAAI/bge-base-en-v1.5'  # config still loaded fine


def test_unexpected_gather_fault_emits_error_envelope_not_prose():
    # C5 machine contract: --json must emit ONE parseable envelope even when an
    # UNEXPECTED leg faults — not the config/index legs `_gather` already turns
    # into fields, but e.g. classifier discovery. Such a fault used to escape to
    # the styled top-level boundary, handing a machine consumer prose on stderr
    # instead of a parseable error object.
    with mock.patch(
        'daecore.inference.comprehension_classifier.available',
        side_effect=PermissionError('cannot read classifier dir'),
    ):
        code, obj = _run_json(_args())

    assert code == exit_codes.FAILED
    assert obj['schema_version'] == 1
    assert obj['ok'] is False
    assert 'cannot read classifier dir' in obj['error']
