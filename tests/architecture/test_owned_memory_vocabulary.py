"""Fail-closed contract for the current owned-memory vocabulary."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from daecore.cli.parser import build_parser
from daecore.memory.engine import Engine
from daecore.memory.lifecycle import LIFECYCLE_POLICY_ID, TierMode
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import mem_ref

_SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'
def test_current_tier_modes_are_exact() -> None:
    assert {mode.value for mode in TierMode} == {'auto', 'pinned_long'}
    assert LIFECYCLE_POLICY_ID == 'owned-lifecycle'


def test_creation_and_store_interfaces_expose_no_retired_writer() -> None:
    assert 'tier' not in inspect.signature(MemoryStore.remember).parameters
    assert 'tier' not in inspect.signature(Engine.remember).parameters
    assert not hasattr(MemoryStore, 'record_assessment')
    assert not hasattr(Engine, 'record_assessment')
    for owner in (MemoryStore, SqlcipherBackend):
        assert not hasattr(owner, 'append_event')
        assert not hasattr(owner, 'append_event_type')


@pytest.mark.parametrize(
    'argv',
    [
        ['remember', 'note', '--tier', 'short'],
        ['memory', 'assess', mem_ref('1')],
        ['memory', 'tier', mem_ref('1'), 'short'],
    ],
)
def test_retired_cli_spellings_are_unparseable(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.parametrize('mode', ['auto', 'long'])
def test_current_tier_actions_remain_invocable(mode: str) -> None:
    parsed = build_parser().parse_args(['memory', 'tier', mem_ref('1'), mode])
    assert parsed.mode == mode


def test_retired_training_builder_is_absent() -> None:
    import daecore.eval.memory as memory_eval
    import daecore.memory as memory_package

    assert not (_SRC / 'memory' / 'training.py').exists()
    assert not hasattr(memory_eval, 'build_memory_eval_baseline')
    assert not hasattr(memory_package, 'build_training_dataset')
    assert not hasattr(memory_package, 'build_training_examples')
