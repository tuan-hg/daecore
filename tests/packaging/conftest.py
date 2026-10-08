"""Shared loaders for the release scripts these tests exercise.

`scripts/` is not a package, so each module has to be loaded from its path.
Doing that per test file gave the same two scripts four module identities: the
residue module reached directly and the one reached through
``build_release.residue`` were distinct objects, so ``except residue.ArchiveError``
did not catch the error the builder actually raised. Loading each script once,
here, under one name is what makes an identity comparison mean anything.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / 'scripts'

# conftest is imported before the test modules beside it, so this is what lets
# `installation_verifier` — a real package under `scripts/` — be imported by
# name at module scope instead of each test file arranging its own path.
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so a script importing itself by name — or a
    # sibling importing it — binds this object rather than loading a second copy.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_HERE = Path(__file__).resolve().parent


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Every packaging test runs in the per-push CI contracts job."""
    for item in items:
        if item.path.resolve().is_relative_to(_HERE):
            item.add_marker(pytest.mark.ci)


@pytest.fixture(scope='session')
def build_release():
    """The release builder, loaded once per session."""
    return _load('daecore_build_release', SCRIPTS / 'build_release.py')


@pytest.fixture(scope='session')
def residue(build_release):
    """The residue scanner the builder itself uses.

    Reached through the builder rather than loaded again, so the exception
    types a test asserts on are the ones the builder raises.
    """
    return build_release.residue


@pytest.fixture(scope='session')
def relay_bundle():
    """The generator of the standalone relay, loaded once per session."""
    return _load('daecore_relay_bundle', SCRIPTS / 'relay_bundle.py')


@pytest.fixture(scope='session')
def verify_installation():
    """The installed-system verifier, loaded once per session."""
    return _load(
        'daecore_verify_installation',
        SCRIPTS / 'verify_installation.py',
    )
