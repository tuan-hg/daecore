"""`reports stats` — how each leg decides whether an index exists.

Split from `test_stats_capability.py`, which covers the capability panel and
the model identities. This file covers the one question the two legs answered
differently: is there an index? The machine leg asked the logical base path
while the human leg resolved the generation pointer, so a fully built
workspace reported `index: null` and exited non-zero on the machine channel
while the human channel printed the index and exited 0.

The helpers come from the sibling module deliberately. Re-declaring them here
would let the two files drift into testing subtly different commands.
"""
from __future__ import annotations

import contextlib
import io
import json
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports
from tests.cli.test_stats_capability import _args, _config_stub, _run_json


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def _publish_generation(tmp_path, generation: int = 7):
    """A generation-published index layout: pointer + gen file, NO base file.

    This is what every machine looks like after `daecore refresh`. Tests that
    stub index presence instead cannot tell the two legs apart, because the
    thing that differed between them WAS how each resolved presence.
    """
    base = tmp_path / 'index.db'
    gen = tmp_path / f'index.db.gen-{generation:04d}'
    gen.write_bytes(b'')
    (tmp_path / 'index.db.pointer.json').write_text(
        json.dumps({
            'schema': 1,
            'generation': generation,
            'filename': gen.name,
            'created_at': 1700000000.0,
        }),
        encoding='utf-8',
    )
    assert not base.exists()  # the whole point: the logical base is absent
    return base


def test_index_presence_is_resolved_through_the_generation_pointer(tmp_path):
    """The machine leg must not test the logical base path for existence.

    A published generation leaves no `index.db`; asking that path reported
    `index: null` on a fully built workspace. Proven by observing that the
    database is actually opened — the old gate returned before reaching it.
    """
    base = _publish_generation(tmp_path)
    opened: list[str] = []

    def _record(path, *a, **kw):
        opened.append(str(path))
        raise RuntimeError('opened')

    with mock.patch('daecore.cli.common._load_config', return_value=_config_stub(base)), \
         mock.patch('daecore.storage.open_db', side_effect=_record), \
         mock.patch('daecore.inference.comprehension_classifier.available', return_value=False):
        payload = reports._gather_capability(_args())

    assert opened, 'presence gate returned before opening the served generation'
    assert payload['index_error'] == 'opened'


def test_both_channels_agree_on_the_exit_code_for_one_state(tmp_path):
    """`--json` and the human leg must not disagree about the same install.

    Both legs run against ONE real directory and resolve index presence
    themselves — neither oracle is stubbed. Substituting each leg's own
    resolver, as this test previously did, wrote the agreement into the
    fixtures and could never fail, which is how a live divergence shipped.

    Scope: states `cmd_stats` itself resolves. An unreadable database raises
    past it to the CLI's global exception boundary, whose exit code is that
    boundary's contract, not this verb's.
    """
    stub = _config_stub(tmp_path / 'index.db')
    no_classifier = mock.patch(
        'daecore.inference.comprehension_classifier.available', return_value=False,
    )

    with mock.patch('daecore.cli.common._load_config', return_value=stub), \
         no_classifier:
        json_code, obj = _run_json(_args())

    out, err = io.StringIO(), io.StringIO()
    with mock.patch('daecore.cli.retrieval_commands._load_config', return_value=stub), \
         mock.patch('daecore.cli.common._load_config', return_value=stub), \
         no_classifier, \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        human_code = reports.cmd_stats(_args(json=False))

    assert json_code == human_code == exit_codes.FAILED
    # Nothing about the machine payload is sacrificed to reach that parity.
    assert obj['ok'] is True
    assert obj['index'] is None
    assert 'index_error' not in obj


def test_no_index_reports_null_not_an_error(tmp_path):
    """A fresh install is a reportable state, not a failed report."""
    profile = mock.Mock(exists=False)
    with mock.patch('daecore.cli.common._load_config',
                    return_value=_config_stub(tmp_path / 'index.db')), \
         mock.patch('daecore.storage.read_index_profile', return_value=profile), \
         mock.patch('daecore.inference.comprehension_classifier.available',
                    return_value=False):
        code, obj = _run_json(_args())

    assert code == exit_codes.FAILED
    assert obj['ok'] is True
    assert obj['index'] is None
    assert 'index_error' not in obj  # no index yet is a state, not a failure
    assert obj['embedder'] == 'BAAI/bge-base-en-v1.5'  # config still loaded fine


def test_unloadable_config_degrades_still_ok_true():
    """A malformed config is reported, and still costs a non-zero exit."""
    with mock.patch('daecore.cli.common._load_config',
                    side_effect=RuntimeError('malformed daecore.toml')), \
         mock.patch('daecore.inference.comprehension_classifier.available',
                    return_value=False):
        code, obj = _run_json(_args())

    assert obj['schema_version'] == 1
    assert obj['ok'] is True
    assert code == exit_codes.FAILED
    assert obj['embedder'] is None
    assert obj['reranker'] is None
    assert obj['index'] is None
    assert 'malformed daecore.toml' in obj['config_error']
