"""Behavioural tests for derive_zone in daecore.memory.zone."""
from __future__ import annotations

from daecore.memory.coordinates import CodeAnchor
from daecore.memory.zone import derive_zone


def test_empty_anchors_yields_unanchored() -> None:
    assert derive_zone([]) == 'unanchored'


def test_single_anchor_strips_src_and_extension() -> None:
    a = CodeAnchor(file_path_pattern='api/src/transactions/transaction.service.ts', symbol_name='svc')
    assert derive_zone([a]) == 'api.transactions.transaction.service'


def test_multiple_anchors_use_common_root() -> None:
    a1 = CodeAnchor(file_path_pattern='api/src/transactions/x.ts', symbol_name='a')
    a2 = CodeAnchor(file_path_pattern='api/src/transactions/y.ts', symbol_name='b')
    assert derive_zone([a1, a2]) == 'api.transactions'


def test_no_common_root_falls_back_to_first() -> None:
    a1 = CodeAnchor(file_path_pattern='api/src/a/x.ts', symbol_name='a')
    a2 = CodeAnchor(file_path_pattern='apps/web/src/b/y.ts', symbol_name='b')
    # Defined behaviour: first anchor's full dotted zone wins
    assert derive_zone([a1, a2]) == 'api.a.x'


def test_strips_lib_app_pkg_prefixes() -> None:
    a = CodeAnchor(file_path_pattern='packages/contracts/src/lib/foo.ts', symbol_name='x')
    # 'src' + 'lib' both stripped; 'packages' kept (not in stripped set)
    zone = derive_zone([a])
    assert 'src' not in zone.split('.')
    assert 'lib' not in zone.split('.')


def test_backslash_paths_normalised() -> None:
    a = CodeAnchor(file_path_pattern='api\\src\\transactions\\x.ts', symbol_name='a')
    assert derive_zone([a]) == 'api.transactions.x'


def test_leading_double_dots_not_eaten() -> None:
    # Defensive: lstrip('./') would over-strip leading dots — verify removeprefix semantics
    a = CodeAnchor(file_path_pattern='..hidden/foo.ts', symbol_name='x')
    assert derive_zone([a]) == '..hidden.foo'


def test_dot_slash_prefix_stripped() -> None:
    a = CodeAnchor(file_path_pattern='./api/src/foo.ts', symbol_name='x')
    assert derive_zone([a]) == 'api.foo'


def test_deterministic() -> None:
    a = CodeAnchor(file_path_pattern='api/src/foo/bar.ts', symbol_name='x')
    assert derive_zone([a]) == derive_zone([a])


def test_markdown_anchor_yields_zone() -> None:
    a = CodeAnchor(file_path_pattern='docs/agents/RULES.md', symbol_name='section-rules')
    # No 'src' here — keep all path segments minus extension
    assert derive_zone([a]) == 'docs.agents.RULES'
