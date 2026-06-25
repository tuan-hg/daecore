"""[memory] config -- defaults, TOML parse, strict-bool + threshold validation.

The R9 near-duplicate gate is DEFAULT-ON (threshold calibrated to 0.94); these
tests pin the default and the fail-fast validation (non-boolean kill switch,
out-of-range cosine threshold).
"""
from __future__ import annotations

import pytest

from daecore.config.loader import _parse_memory
from daecore.config.schema import MemoryConfig


def test_defaults_match_dataclass():
    assert _parse_memory({}) == MemoryConfig()
    d = MemoryConfig()
    assert (d.near_dup_dedup, d.near_dup_threshold) == (True, 0.94)


def test_toml_values_parsed():
    c = _parse_memory({'near_dup_dedup': True, 'near_dup_threshold': 0.88})
    assert c.near_dup_dedup is True
    assert c.near_dup_threshold == 0.88


def test_non_boolean_dedup_rejected():
    # A quoted-string TOML value would coerce truthy under bool(...) and silently
    # arm the gate -- reject it loudly instead.
    with pytest.raises(Exception, match='near_dup_dedup'):
        _parse_memory({'near_dup_dedup': 'true'})


def test_threshold_out_of_range_rejected():
    with pytest.raises(Exception, match='near_dup_threshold'):
        _parse_memory({'near_dup_threshold': 1.5})
    with pytest.raises(Exception, match='near_dup_threshold'):
        _parse_memory({'near_dup_threshold': -0.1})
