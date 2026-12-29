"""The catalogue drives the public configuration parser and resolved defaults."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from daecore.config import (
    SETTINGS_APPLIES,
    SETTINGS_CATALOGUE,
    AuthorityConfigError,
    ConfigError,
    DaemonConfig,
    PostureConfig,
    QueryLogConfig,
    ResourcesConfig,
    SearchConfig,
    Setting,
    SetupConfig,
    UpdatesConfig,
    config_from_source_payload,
    parse_authority_document,
    resolve_authority_values,
    resolve_setting,
    runtime_config_stamp_payload,
)
from daecore.workspace.registry import Registry


def _document(key: str, value: object):
    table, _, leaf = key.rpartition('.')
    payload = f'schema_version = 2\n[{table}]\n{leaf} = {json.dumps(value)}\n'
    return parse_authority_document(payload.encode('utf-8'), source=Path('settings.toml'))


@pytest.mark.parametrize('setting', SETTINGS_CATALOGUE, ids=lambda setting: setting.key)
def test_each_catalogue_default_validates_and_resolves_to_itself(setting: Setting) -> None:
    assert setting.problem(setting.default) is None
    assert setting.applies in SETTINGS_APPLIES
    document = _document(setting.key, setting.default)
    assert resolve_setting(document.raw, setting.key) == setting.default
    assert resolve_setting({}, setting.key) == setting.default
    resolve_authority_values(document, Registry())


def test_empty_settings_use_catalogue_and_dataclass_defaults() -> None:
    # The format's schema token is still required; all settings may be absent.
    document = parse_authority_document(b'schema_version = 2\n', source=None)
    config, setup = resolve_authority_values(document, Registry())
    defaults = {setting.key: setting.default for setting in SETTINGS_CATALOGUE}
    assert config.daemon == DaemonConfig()
    assert config.posture == PostureConfig()
    assert config.query_log == QueryLogConfig()
    assert config.search == SearchConfig()
    assert config.updates == UpdatesConfig()
    assert config.resources == ResourcesConfig()
    assert asdict(config.query_log) == {'enabled': defaults['query_log.enabled']}
    assert asdict(config.search) == {'results': defaults['search.results']}
    assert asdict(config.updates) == {'check': defaults['updates.check']}
    assert asdict(config.resources) == {'gpu_reserve_mb': defaults['resources.gpu_reserve_mb'],
                                        'model_idle_minutes': defaults['resources.model_idle_minutes']}
    assert setup == SetupConfig()
    assert asdict(config.daemon) == {'keep_running': defaults['daemon.keep_running']}
    assert asdict(config.posture) == {'trusted_principals': tuple(defaults['posture.trusted_principals'])}
    assert asdict(setup) == {
        'daemon_port': defaults['setup.daemon.port'],
        'codex_approval_mode': defaults['setup.codex.approval_mode'],
    }


def test_resolving_an_array_default_does_not_share_mutable_state() -> None:
    resolved = resolve_setting({}, 'posture.trusted_principals')
    resolved.append('TemporaryAccount')
    assert resolve_setting({}, 'posture.trusted_principals') == []
    assert next(setting.default for setting in SETTINGS_CATALOGUE if setting.type is list) == []


def test_boot_stamp_uses_the_extended_process_projection():
    document = parse_authority_document(b'schema_version = 2\n', source=None)
    config, _ = resolve_authority_values(document, Registry())
    previous = hashlib.sha256(json.dumps(
        {'daemon': asdict(config.daemon), 'posture': asdict(config.posture)},
        sort_keys=True, separators=(',', ':'),
    ).encode()).hexdigest()

    stamp = runtime_config_stamp_payload(document)

    assert stamp['process_stable_hash'] != previous
    assert stamp['geometry_hash'] == config.authority_geometry_hash
    assert 'setup_hash' in stamp


@pytest.mark.parametrize(('key', 'value', 'rule'), [
    ('daemon.keep_running', 'yes', 'must be a boolean'),
    ('query_log.enabled', 'false', 'must be a boolean'),
    ('query_log.enabled', 0, 'must be a boolean'),
    ('search.results', '8', 'must be auto or an integer'),
    ('search.results', 'all', 'must be auto or an integer'),
    ('search.results', True, 'must be auto or an integer'),
    ('search.results', 8.0, 'must be auto or an integer'),
    ('search.results', 2, 'must be from 3 to 20'),
    ('search.results', 21, 'must be from 3 to 20'),
    ('updates.check', 'true', 'must be a boolean'),
    ('updates.check', 1, 'must be a boolean'),
    ('resources.gpu_reserve_mb', True, 'must be an integer'),
    ('resources.gpu_reserve_mb', '256', 'must be an integer'),
    ('resources.gpu_reserve_mb', 1.5, 'must be an integer'),
    ('resources.gpu_reserve_mb', -1, 'must be at least 0'),
    ('posture.trusted_principals', 'Everyone', 'must be a list'),
    ('setup.daemon.port', True, 'must be an integer'),
    ('setup.daemon.port', '7424', 'must be an integer'),
    ('setup.daemon.port', 0, 'must be from 1 to 65535'),
    ('setup.daemon.port', 65536, 'must be from 1 to 65535'),
    ('setup.codex.approval_mode', 1, 'must be a string'),
    ('setup.codex.approval_mode', '', 'must not be empty'),
    ('setup.codex.approval_mode', 'sometimes', 'must be approve or auto'),
])
def test_catalogue_errors_name_the_rule_and_put_the_value_last(key, value, rule) -> None:
    with pytest.raises(AuthorityConfigError) as caught:
        _document(key, value)
    assert str(caught.value) == f'settings.toml: {key} {rule} (got {value!r})'


@pytest.mark.parametrize(('key', 'value'), [
    ('setup.daemon.port', 1), ('setup.daemon.port', 65535),
    ('setup.codex.approval_mode', 'approve'), ('setup.codex.approval_mode', 'auto'),
    ('daemon.keep_running', True), ('daemon.keep_running', False),
    ('query_log.enabled', True), ('query_log.enabled', False),
    ('search.results', 'auto'), ('search.results', 3), ('search.results', 20),
    ('updates.check', True), ('updates.check', False),
    ('resources.gpu_reserve_mb', 0), ('resources.gpu_reserve_mb', 768),
])
def test_allowed_values_and_range_boundaries_resolve_unchanged(key, value) -> None:
    document = _document(key, value)
    assert resolve_setting(document.raw, key) == value


@pytest.mark.parametrize(('value', 'fixed'), [('auto', None), (8, 8)])
def test_the_result_count_is_the_selectors_unless_a_number_fixes_it(value, fixed) -> None:
    config, _ = resolve_authority_values(_document('search.results', value), Registry())
    assert config.search.results == value
    assert config.search.fixed_results == fixed


@pytest.mark.parametrize(('limits', 'accepted', 'rejected', 'rule'), [
    ({'minimum': 0}, 0, -1, 'must be at least 0'),
    ({'maximum': 10}, 10, 11, 'must be at most 10'),
])
def test_a_single_sided_range_checks_only_its_declared_bound(limits, accepted, rejected, rule) -> None:
    setting = Setting('example.amount', int, accepted, 'restart', 'Example amount.', **limits)
    assert setting.problem(accepted) is None
    assert setting.problem(rejected) == rule


@pytest.mark.parametrize(('settings', 'rule'), [
    ({'daemon': {'keep_running': 'false'}}, "daemon.keep_running must be a boolean (got 'false')"),
    ({'daemon': {'keep_running': None}}, 'daemon.keep_running must be a boolean (got None)'),
    ({'daemon': False}, 'daemon must be a table (got False)'),
    ({'posture': {'trusted_principals': [1]}}, 'posture.trusted_principals must be a list of strings'),
    ({'posture': {'trusted_principals': [' ']}}, 'posture.trusted_principals must not contain an empty name'),
])
def test_unparsed_source_payloads_still_refuse_invalid_settings(tmp_path, settings, rule) -> None:
    payload = {'schema_version': 1, 'sources': [{'name': 'docs', 'path': 'docs'}], **settings}
    with pytest.raises(ConfigError) as caught:
        config_from_source_payload(payload, repo_root=tmp_path)
    assert str(caught.value) == rule
