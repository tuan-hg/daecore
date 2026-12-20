"""A pre-mutation checkpoint can only cover a retry with the same retention terms."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError, format_timestamp
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from tests._helpers.checkpoints import MASTER_KEY, seed_governed_state

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_NOW = datetime(2026, 10, 22, tzinfo=UTC)
_SOON = _NOW + timedelta(days=2)
_LATER = _NOW + timedelta(days=30)


@pytest.mark.parametrize(
    'original,requested', [(_LATER, _SOON), (_SOON, _LATER), (None, _SOON), (_SOON, None)]
)
def test_conflicting_expiry_leaves_the_original_copy_intact(tmp_path, original, requested):
    home = tmp_path / 'home'
    seed_governed_state(home)
    now = _NOW
    engine = CanonicalCheckpointEngine(home, MASTER_KEY, clock=lambda: now)
    first = engine.ensure_pre_mutation(expires_at=original)
    manifest = first.path / 'manifest.json'
    signed = manifest.read_bytes()
    assert engine.ensure_pre_mutation(expires_at=original) == first

    with pytest.raises(CheckpointError, match='expiry'):
        engine.ensure_pre_mutation(expires_at=requested)
    assert manifest.read_bytes() == signed

    now += timedelta(microseconds=1)
    next_copy = engine.ensure_pre_mutation(expires_at=requested)
    assert next_copy.path != first.path
    stored = json.loads((next_copy.path / 'manifest.json').read_bytes())
    assert stored['expires_at'] == (format_timestamp(requested) if requested else None)
