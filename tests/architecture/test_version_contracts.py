"""Repository-wide guard for versioned data, protocols, and identities."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from tests.architecture import _census
from tests.architecture._version_contracts import (
    ALLOWED_DISPOSITIONS,
    ANONYMOUS_IDENTITY_DISPOSITIONS,
    ANONYMOUS_IDENTITY_TEST_OWNERS,
    NAMED_CONTRACTS,
    NON_CONTRACT_LITERAL_SITES,
    NON_CONTRACT_NAMED_VALUES,
    VERSION_LITERAL_CONTRACTS,
)


def _assert_test_owner(owner: str, relative_path: str) -> None:
    path = _census.REPO / relative_path
    assert path.is_file(), f'{owner} names missing test owner {relative_path}'
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    tests = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith('test_')
    ]
    assert tests, f'{owner} names a file with no tests: {relative_path}'


def test_every_named_version_candidate_has_one_disposition() -> None:
    candidates = set(_census.top_level_version_candidates())
    classified = set(NAMED_CONTRACTS)
    excluded = set(NON_CONTRACT_NAMED_VALUES)

    assert not classified & excluded
    assert candidates == classified | excluded, (
        'classify every new or removed version-shaped name in '
        'tests/architecture/_version_contracts.py; missing='
        f'{sorted(candidates - classified - excluded)}, stale='
        f'{sorted((classified | excluded) - candidates)}'
    )


def test_contract_registry_has_valid_dispositions_and_live_test_owners() -> None:
    for owner, spec in NAMED_CONTRACTS.items():
        assert spec.contract_id
        assert spec.kind
        assert spec.disposition in ALLOWED_DISPOSITIONS, owner
        if spec.disposition == 'current':
            assert spec.compatibility, f'{owner} has no current compatibility policy'
            assert spec.test_owner, f'{owner} has no current test owner'
        if spec.test_owner:
            _assert_test_owner(owner, spec.test_owner)


def test_mirrored_contracts_share_one_value_and_explicit_policy() -> None:
    values = _census.top_level_version_candidates()
    by_id: dict[str, list[str]] = defaultdict(list)
    for owner, spec in NAMED_CONTRACTS.items():
        by_id[spec.contract_id].append(owner)

    for contract_id, owners in by_id.items():
        if len(owners) == 1:
            continue
        specs = {NAMED_CONTRACTS[owner] for owner in owners}
        assert {spec.compatibility for spec in specs} == {'mirrored-exact'}, (
            f'{contract_id} has multiple owners without mirrored-exact policy: {owners}'
        )
        mirrored_values = {values[owner] for owner in owners}
        assert None not in mirrored_values
        assert len(mirrored_values) == 1, (
            f'{contract_id} mirrors disagree: '
            f'{dict((owner, values[owner]) for owner in owners)}'
        )


def test_every_versioned_identity_is_owned_or_explicitly_delegated() -> None:
    named_values = {
        value
        for owner, value in _census.top_level_version_candidates().items()
        if owner in NAMED_CONTRACTS and isinstance(value, str)
    }
    literals = set(_census.version_identity_literals())
    anonymous = set(ANONYMOUS_IDENTITY_DISPOSITIONS)

    assert literals - named_values == anonymous, (
        'versioned identity strings require a named owner or an explicit '
        'disposition; missing='
        f'{sorted(literals - named_values - anonymous)}, stale='
        f'{sorted(anonymous - (literals - named_values))}'
    )
    assert set(ANONYMOUS_IDENTITY_DISPOSITIONS.values()) <= ALLOWED_DISPOSITIONS
    current = {
        token
        for token, disposition in ANONYMOUS_IDENTITY_DISPOSITIONS.items()
        if disposition == 'current'
    }
    assert current == set(ANONYMOUS_IDENTITY_TEST_OWNERS)
    for token, test_owner in ANONYMOUS_IDENTITY_TEST_OWNERS.items():
        _assert_test_owner(token, test_owner)


def test_one_module_owns_each_literal_identity_token() -> None:
    duplicates = {
        token: paths
        for token, paths in _census.version_identity_literals().items()
        if len(paths) > 1
    }
    assert not duplicates, (
        'a versioned identity literal has multiple source owners; export one '
        f'authority or register a true mirror instead: {duplicates}'
    )


def test_bare_serialized_versions_match_the_domain_ledger() -> None:
    current = _census.version_literal_counts()
    registered = {
        site: spec.count for site, spec in VERSION_LITERAL_CONTRACTS.items()
    }
    excluded = {
        site: spec.count for site, spec in NON_CONTRACT_LITERAL_SITES.items()
    }

    assert not registered.keys() & excluded.keys()
    assert current == registered | excluded, (
        'use a named owner for a current contract; remaining local literals '
        'must be recorded under their product domain; missing='
        f'{sorted(current.keys() - registered.keys() - excluded.keys())}, stale='
        f'{sorted((registered.keys() | excluded.keys()) - current.keys())}, '
        'count_changes='
        f'{sorted((registered | excluded).items() ^ current.items())}'
    )
    assert all(spec.reason for spec in NON_CONTRACT_LITERAL_SITES.values())
    for site, spec in VERSION_LITERAL_CONTRACTS.items():
        assert spec.count > 0, site
        assert spec.disposition in ALLOWED_DISPOSITIONS, site
        if spec.disposition == 'current-digest-input':
            assert spec.test_owner, f'{site} has no digest-identity test owner'
        if spec.test_owner:
            _assert_test_owner(site, spec.test_owner)


def test_guard_sees_version_constant_inside_module_level_try(tmp_path: Path) -> None:
    module = tmp_path / 'guarded.py'
    module.write_text(
        'try:\n'
        '    OPTIONAL_SCHEMA_VERSION = 7\n'
        'except ImportError:\n'
        '    OPTIONAL_SCHEMA_VERSION = 7\n',
        encoding='utf-8',
    )

    assert _census.version_candidates_in_file(module) == {
        'OPTIONAL_SCHEMA_VERSION': 7,
    }


def test_literal_census_preserves_duplicates_without_function_names(
    tmp_path: Path,
) -> None:
    module = tmp_path / 'literal_probe.py'
    module.write_text(
        'def alpha():\n'
        '    return {"schema_version": 1}\n'
        'def beta():\n'
        '    return {"schema_version": 1}\n',
        encoding='utf-8',
    )
    before = _census.version_literal_counts_in_file(module)
    module.write_text(
        'def renamed_one():\n'
        '    return {"schema_version": 1}\n'
        'def renamed_two():\n'
        '    return {"schema_version": 1}\n',
        encoding='utf-8',
    )

    assert before == _census.version_literal_counts_in_file(module)
    assert before == {'literal_probe.py:writer:schema_version=1': 2}
