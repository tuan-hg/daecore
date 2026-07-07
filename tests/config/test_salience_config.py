"""[salience] config — defaults, TOML parse, env override precedence, validation.

Env isolation (incl. DAECORE_SALIENCE_ENABLED / DAECORE_ADVISORY_TOKEN_BUDGET)
comes from the autouse fixture in this package's conftest.
"""
from __future__ import annotations

import dataclasses

import pytest

from daecore.config.loader import _parse_salience
from daecore.config.schema import Config, SalienceConfig


def test_defaults_match_dataclass():
    assert _parse_salience({}) == SalienceConfig()
    d = SalienceConfig()
    assert (d.enabled, d.fire_unverified, d.relevance_threshold, d.advisory_token_budget,
            d.nudge_cooldown_seconds) == (
        True, False, 0.30, 15000, 0,
    )
    assert (d.budget_drip_floor_tokens, d.budget_drip_rate_tokens_per_eval) == (2000, 100)


def test_toml_values_parsed():
    c = _parse_salience({
        'enabled': False, 'fire_unverified': True,
        'relevance_threshold': 0.5, 'advisory_token_budget': 800,
        'nudge_cooldown_seconds': 7200,
    })
    assert (c.enabled, c.fire_unverified, c.relevance_threshold, c.advisory_token_budget,
            c.nudge_cooldown_seconds) == (
        False, True, 0.5, 800, 7200,
    )


def test_drip_fields_parsed_from_toml():
    c = _parse_salience({
        'budget_drip_floor_tokens': 500, 'budget_drip_rate_tokens_per_eval': 25,
    })
    assert c.budget_drip_floor_tokens == 500
    assert c.budget_drip_rate_tokens_per_eval == 25


def test_negative_drip_floor_rejected():
    with pytest.raises(Exception, match='budget_drip_floor_tokens'):
        _parse_salience({'budget_drip_floor_tokens': -1})


def test_negative_drip_rate_rejected():
    with pytest.raises(Exception, match='budget_drip_rate_tokens_per_eval'):
        _parse_salience({'budget_drip_rate_tokens_per_eval': -1})


def test_env_overrides_toml(monkeypatch):
    monkeypatch.setenv('DAECORE_SALIENCE_ENABLED', 'false')
    monkeypatch.setenv('DAECORE_ADVISORY_TOKEN_BUDGET', '777')
    monkeypatch.setenv('DAECORE_NUDGE_COOLDOWN_SECONDS', '900')
    c = _parse_salience({'enabled': True, 'advisory_token_budget': 100,
                         'nudge_cooldown_seconds': 10})
    assert c.enabled is False and c.advisory_token_budget == 777
    assert c.nudge_cooldown_seconds == 900


def test_negative_nudge_cooldown_rejected():
    with pytest.raises(Exception, match='nudge_cooldown_seconds'):
        _parse_salience({'nudge_cooldown_seconds': -1})


def test_unset_or_empty_env_does_not_clobber_toml(monkeypatch):
    # The registry defaults for these vars are non-None, so the `env or toml or
    # default` idiom would let an unset/empty var read back as the default and
    # silently overwrite an explicit TOML value. Presence is checked first.
    monkeypatch.delenv('DAECORE_SALIENCE_ENABLED', raising=False)
    monkeypatch.setenv('DAECORE_ADVISORY_TOKEN_BUDGET', '')  # present but empty
    c = _parse_salience({'enabled': False, 'advisory_token_budget': 250})
    assert c.enabled is False and c.advisory_token_budget == 250


def test_relevance_threshold_out_of_range_rejected():
    with pytest.raises(Exception, match='relevance_threshold'):
        _parse_salience({'relevance_threshold': 1.5})
    with pytest.raises(Exception, match='relevance_threshold'):
        _parse_salience({'relevance_threshold': -0.1})


def test_negative_budget_rejected():
    with pytest.raises(Exception, match='advisory_token_budget'):
        _parse_salience({'advisory_token_budget': -1})


def test_string_bool_rejected_not_coerced():
    # A quoted-string TOML value must NOT coerce truthy under bool(...) and
    # silently loosen the fail-closed pedigree floor — it must raise.
    for bad in ('false', 'true', '0', 'no'):
        with pytest.raises(Exception, match='fire_unverified must be a boolean'):
            _parse_salience({'fire_unverified': bad})
        with pytest.raises(Exception, match='enabled must be a boolean'):
            _parse_salience({'enabled': bad})


def test_real_toml_bools_accepted():
    c = _parse_salience({'enabled': False, 'fire_unverified': True})
    assert c.enabled is False and c.fire_unverified is True


def test_config_has_salience_field():
    assert 'salience' in {f.name for f in dataclasses.fields(Config)}
