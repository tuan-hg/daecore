"""[memory] config -- defaults, TOML parse, strict-bool + threshold validation.

Similarity hints default on. Invalid switches and thresholds are refused;
neither setting changes whether distinct text is saved.
"""
from __future__ import annotations

import pytest

from daecore.config import (
    MemoryConfig,
)
from tests._config_factory import config_section


def test_defaults_match_dataclass():
    assert config_section('memory', {}) == MemoryConfig()
    d = MemoryConfig()
    assert (d.similar_memory_hints, d.similar_memory_threshold) == (True, 0.94)


def test_toml_values_parsed():
    c = config_section('memory', {'similar_memory_hints': True, 'similar_memory_threshold': 0.88})
    assert c.similar_memory_hints is True
    assert c.similar_memory_threshold == 0.88


def test_non_boolean_hints_rejected():
    # A quoted-string TOML value would coerce truthy under bool(...) and silently
    # enable inference -- reject it loudly instead.
    with pytest.raises(Exception, match='similar_memory_hints'):
        config_section('memory', {'similar_memory_hints': 'true'})


def test_threshold_out_of_range_rejected():
    with pytest.raises(Exception, match='similar_memory_threshold'):
        config_section('memory', {'similar_memory_threshold': 1.5})
    with pytest.raises(Exception, match='similar_memory_threshold'):
        config_section('memory', {'similar_memory_threshold': -0.1})
