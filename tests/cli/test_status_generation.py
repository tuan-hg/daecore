"""``daecore status`` served-generation observability.

``status`` gains a top-level ``generation`` object in ``--json``
(``{number, last_flip}``) and a ``generation`` row in the human view naming the
served generation and how long ago its pointer was installed.

The generation is an ON-DISK property of the index, not a property of the
daemon, so ``status`` reads the pointer directly — the same shape it already
uses for the durable residency-skip marker, which is likewise read outside the
daemon snapshot. That is what makes the row answer correctly when the daemon is
not running.

Fault models pinned here:
  - the fields smuggled into ``obj['daemon']``, which is pinned by exact-dict
    equality in ``test_status_doctor_json_contract`` — an additive field there
    breaks the contract;
  - the envelope ``schema_version`` bumped for a purely additive change;
  - the generation sourced from the daemon health snapshot, which would make it
    silently unavailable whenever the daemon is down — the common case for an
    operator checking whether a refresh landed;
  - the fail-closed pointer state (generations activated, pointer unusable)
    crashing ``status`` instead of degrading, exactly when the operator is
    diagnosing why recall stopped answering.
"""
from __future__ import annotations

import contextlib
import io
import json
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import daemon_commands as dc
from daecore.cli import exit_codes
from daecore.sentinel.lifecycle import StatusReport
from daecore.storage.index_generations import (
    commit_generation,
    generation_path,
    pointer_path,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.fixture
def home(tmp_path, monkeypatch):
    """An isolated DAECORE_HOME holding the index the status row reports on."""
    root = tmp_path / 'home'
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('DAECORE_HOME', str(root))
    monkeypatch.delenv('DAECORE_INDEX', raising=False)
    return root


def _publish(base: Path, generation: int) -> Path:
    from daecore import storage

    target = generation_path(base, generation)
    conn = storage.open_db(target)
    try:
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    finally:
        conn.close()
    commit_generation(base, target)
    return target


def _recorded_flip(base: Path) -> float:
    return json.loads(pointer_path(base).read_text(encoding='utf-8'))['created_at']


def _status_report(**overrides):
    base = dict(
        user_disabled=False,
        user_sentinel=Path('/home/.daecore/disabled'),
        project_disabled=None,
        project_sentinel=None,
        daecore_home=Path('/home/.daecore'),
        memory_store_present=True,
        notes=[],
    )
    base.update(overrides)
    return StatusReport(**base)


def _args(**kw):
    base = {'json': True, 'live': False, 'project_root': None}
    base.update(kw)
    return Namespace(**base)


def _run_json(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = dc.cmd_status(args)
    return code, json.loads(buf.getvalue().strip())


def _run_text(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = dc.cmd_status(args)
    return code, buf.getvalue()


def _patches(snapshot):
    return (
        mock.patch('daecore.sentinel.lifecycle.status', return_value=_status_report()),
        mock.patch('daecore.doctor.live_status.build_snapshot', return_value=snapshot),
        mock.patch(
            'daecore.operations.resource_posture.read_daemon_residency_skip',
            return_value=None,
        ),
    )


_ALIVE = {
    'alive': True, 'host': '127.0.0.1', 'port': 7424,
    'accelerator': {'label': 'CUDA'}, 'models_warm': True, 'idle_countdown_sec': 120,
    'model_residency': {'embedder': True, 'searcher': True, 'write_classifier': False},
}
_DOWN = {
    'alive': False, 'host': None, 'port': None, 'accelerator': None,
    'models_warm': None, 'idle_countdown_sec': None, 'locked': None,
    'model_residency': None,
}


def test_json_generation_object_present_without_a_schema_bump(home):
    base = home / 'index.db'
    _publish(base, 3)
    p1, p2, p3 = _patches(_ALIVE)
    with p1, p2, p3:
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['schema_version'] == 1  # additive change must NOT bump the envelope
    assert obj['generation'] == {'number': 3, 'last_flip': _recorded_flip(base)}


def test_json_generation_is_not_smuggled_into_the_pinned_daemon_object(home):
    _publish(home / 'index.db', 1)
    p1, p2, p3 = _patches(_ALIVE)
    with p1, p2, p3:
        _code, obj = _run_json(_args())

    assert 'generation' not in obj['daemon']
    assert 'last_flip' not in obj['daemon']


def test_json_generation_is_reported_even_when_the_daemon_is_down(home):
    """The generation is an on-disk property, not a daemon property.

    Sourcing it from the health snapshot would blank this out in exactly the
    case an operator checks it: after a refresh, with no daemon running.
    """
    base = home / 'index.db'
    _publish(base, 2)
    p1, p2, p3 = _patches(_DOWN)
    with p1, p2, p3:
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['generation'] == {'number': 2, 'last_flip': _recorded_flip(base)}


def test_json_generation_is_empty_before_anything_is_published(home):
    p1, p2, p3 = _patches(_ALIVE)
    with p1, p2, p3:
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['generation'] == {'number': None, 'last_flip': None}


def test_json_generation_degrades_in_the_fail_closed_pointer_state(home):
    """Generations activated but the pointer no longer resolves.

    ``read_pointer`` RAISES here. ``status`` must still report — the doctor
    ``generation-pointer`` row owns diagnosing the state.
    """
    base = home / 'index.db'
    _publish(base, 1)
    pointer_path(base).unlink()
    p1, p2, p3 = _patches(_ALIVE)
    with p1, p2, p3:
        code, obj = _run_json(_args())

    assert code == exit_codes.OK
    assert obj['generation'] == {'number': None, 'last_flip': None}


def test_text_shows_a_generation_row_with_the_flip_age(home):
    _publish(home / 'index.db', 7)
    p1, p2, p3 = _patches(_ALIVE)
    with p1, p2, p3:
        code, out = _run_text(_args(json=False))

    assert code == exit_codes.OK
    assert 'generation' in out
    assert '7' in out
    assert 'ago' in out


def test_text_generation_row_renders_when_the_daemon_is_down(home):
    _publish(home / 'index.db', 4)
    p1, p2, p3 = _patches(_DOWN)
    with p1, p2, p3:
        code, out = _run_text(_args(json=False))

    assert code == exit_codes.OK
    assert 'generation' in out
    assert '4' in out
