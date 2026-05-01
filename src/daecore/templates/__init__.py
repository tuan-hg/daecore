"""Built-in daecore.toml templates.

Each `*.toml` sibling is a named starting-point shipped with Daecore and
selectable via `daecore init --template <name>`. The default template is
also the package-data fallback loaded by `config.load_config()` when no
user `daecore.toml` exists.

Adding a template: drop a `<name>.toml` in this directory and append the
name to `TEMPLATE_NAMES` in declaration order. The package-data glob
`daecore.templates = ["*.toml"]` in pyproject.toml ships them in the wheel.
"""
from __future__ import annotations

from importlib import resources as _resources
from pathlib import Path as _Path

# Declared in display order. `default` MUST be first — it's the canonical
# zero-config baseline AND the fallback `config.load_config()` returns
# when no user daecore.toml exists.
TEMPLATE_NAMES: tuple[str, ...] = (
    'default',
    'python-package',
    'js-monorepo',
    'engineering-kb',
    'ml-research',
    'obsidian-vault',
)

# Scaffold-mode starter content (empty/sparse workspace).
# `daecore init --auto` lets the user multi-select from these categories;
# selected ones are copied into `docs/<name>.md` and a matching
# `[[sources]]` entry is written into `daecore.toml`.
STARTER_CATEGORIES: tuple[str, ...] = (
    'lessons',
    'decisions',
    'how-to',
    'glossary',
    'runbooks',
    'changelog',
)

# Per-category source config used by `daecore init --auto` scaffold mode.
# Every generated source defaults to `parser = "auto"`; parser_options are
# optional hints consumed only when the detected shape needs them.
STARTER_SOURCE_CONFIG: dict[str, dict] = {
    'lessons': {
        'parser': 'auto',
        'parser_options': {'labels': ['TRAP', 'PATTERN', 'REVIEW_PATTERN']},
    },
    'decisions': {'parser': 'auto'},
    'how-to': {'parser': 'auto'},
    'glossary': {'parser': 'auto'},
    'runbooks': {'parser': 'auto'},
    'changelog': {'parser': 'auto'},
}


def list_templates() -> list[str]:
    return list(TEMPLATE_NAMES)


def read_template(name: str) -> str:
    """Return the raw TOML source of a named template."""
    if name not in TEMPLATE_NAMES:
        raise KeyError(
            f"unknown template {name!r}; choose from {list(TEMPLATE_NAMES)}"
        )
    return _resources.files('daecore.templates').joinpath(
        f'{name}.toml'
    ).read_text(encoding='utf-8')


def template_path(name: str) -> _Path:
    """Filesystem path of a template inside the installed package.

    Useful for `daecore init` to copy or display the template. Returns the
    on-disk path even from an installed wheel (zip-installs not supported).
    """
    if name not in TEMPLATE_NAMES:
        raise KeyError(
            f"unknown template {name!r}; choose from {list(TEMPLATE_NAMES)}"
        )
    return _Path(__file__).parent / f'{name}.toml'


def read_golden_set_example(name: str) -> str:
    """Return the matching `<name>.example.jsonl` golden-set seed.

    `daecore init` copies this into the user's repo at
    `eval/golden_set.example.jsonl` so they have a starting point for
    `daecore bootstrap-golden-set --interactive`.
    """
    if name not in TEMPLATE_NAMES:
        raise KeyError(
            f"unknown template {name!r}; choose from {list(TEMPLATE_NAMES)}"
        )
    return _resources.files('daecore.templates.golden_sets').joinpath(
        f'{name}.example.jsonl'
    ).read_text(encoding='utf-8')


def golden_set_example_path(name: str) -> _Path:
    """Filesystem path of the matching golden-set example."""
    if name not in TEMPLATE_NAMES:
        raise KeyError(
            f"unknown template {name!r}; choose from {list(TEMPLATE_NAMES)}"
        )
    return _Path(__file__).parent / 'golden_sets' / f'{name}.example.jsonl'


def list_starters() -> list[str]:
    return list(STARTER_CATEGORIES)


def read_starter(category: str) -> str:
    """Return the raw markdown of a starter category file."""
    if category not in STARTER_CATEGORIES:
        raise KeyError(
            f"unknown starter category {category!r}; choose from {list(STARTER_CATEGORIES)}"
        )
    return _resources.files('daecore.templates.starter').joinpath(
        f'{category}.md'
    ).read_text(encoding='utf-8')


def starter_path(category: str) -> _Path:
    """Filesystem path of a starter category markdown file."""
    if category not in STARTER_CATEGORIES:
        raise KeyError(
            f"unknown starter category {category!r}; choose from {list(STARTER_CATEGORIES)}"
        )
    return _Path(__file__).parent / 'starter' / f'{category}.md'
