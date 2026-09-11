"""Coactivation has no producer, storage, transfer, or output surface."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore.config.authority import (
    AuthorityConfigError,
    parse_authority_document,
)
from daecore.config.schema import MaintenanceConfig
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

_SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'


def test_no_product_activation_surface_remains() -> None:
    assert not (_SRC / 'memory' / 'synthesis.py').exists()
    assert not (_SRC / 'memory' / 'graph.py').exists()
    assert not hasattr(MaintenanceConfig, 'synthesis_enabled')
    assert not hasattr(MaintenanceConfig, 'interval_sec')
    assert 'coactivation-synthesis' not in BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    offenders = []
    for path in _SRC.rglob('*.py'):
        text = path.read_text(encoding='utf-8')
        if any(
            token in text
            for token in (
                'synthesis_enabled',
                'synthesize_coactivations',
                'coactivation-synthesis',
                'coactivation_edges',
                'MemoryEdge',
                'RELATION_EDGE',
                'Origin.DERIVED',
            )
        ):
            offenders.append(path.relative_to(_SRC).as_posix())
    assert offenders == []


@pytest.mark.parametrize('key', ['synthesis_enabled = true', 'interval_sec = 60'])
def test_retired_configuration_key_is_refused(key: str) -> None:
    payload = b'\n'.join([
        b'schema_version = 2',
        b'[maintenance]',
        key.encode('ascii'),
        b'',
    ])

    with pytest.raises(AuthorityConfigError, match=key.split()[0]):
        parse_authority_document(payload, source=None)
