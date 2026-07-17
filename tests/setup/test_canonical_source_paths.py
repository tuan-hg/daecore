"""Package-data contract for the canonical source-path allowlist."""
from __future__ import annotations

import importlib.resources as resources

from daecore.setup.canonical_paths import load_canonical_source_paths


def test_canonical_source_paths_resource_ships_with_package() -> None:
    root = resources.files('daecore.setup')
    data_file = root.joinpath('canonical_source_paths.json')

    assert data_file.is_file()
    assert data_file.name == 'canonical_source_paths.json'


def test_canonical_source_paths_match_packaging_contract() -> None:
    policy = load_canonical_source_paths()

    assert policy.version == 1
    assert policy.include == (
        'docs/ai/',
        'docs/agents/',
        'docs/decisions/',
        'docs/adrs/',
        'docs/handoffs/',
        'docs/runbooks/',
        '.agent/',
        '.claude/handoffs/',
        'CHANGELOG.md',
    )
    assert '.claude/hooks/' in policy.exclude_within_canonical
    assert '**/.env*' in policy.hard_never_index
    assert policy.extension_allowlist == ('.md', '.mdx', '.markdown')
    assert policy.single_file_allowlist == ('CHANGELOG.md',)


def test_canonical_source_paths_classifies_allowed_and_forbidden_paths() -> None:
    policy = load_canonical_source_paths()

    assert policy.allows('docs/agents/logs/lessons.md')
    assert policy.allows('docs/adrs/0001-records.mdx')
    assert policy.allows('CHANGELOG.md')
    assert not policy.allows('README.md')
    assert not policy.allows('docs/random/readme.md')
    assert not policy.allows('.claude/hooks/session/banner.md')
    assert not policy.allows('docs/agents/.env.md')
    assert not policy.allows('docs/agents/secrets.json')
