"""Registry-exhaustive pin for :mod:`daecore.doctor.checks`.

The registry pattern only earns its keep if every ``_check_*`` function in
the module is wired into :data:`CHECK_REGISTRY`. Without this contract pin
a future ``_check_foo`` would silently never run because nothing in the
module references it after the function bag was retired.

Pinned invariants:

  - Every private ``_check_*`` function appears in the registry exactly
    once (and vice versa).
  - Every registered name resolves back to its callable via
    :func:`find_check`.
  - Registry order is stable so the doctor report ordering stays
    deterministic across releases.
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor import checks  # noqa: E402


def _check_function_names() -> set[str]:
    """Return the set of all ``_check_*`` functions defined in ``checks``.

    The ``memory-store`` slot in the registry uses
    ``_check_memory_store_from_stats`` directly because the orchestrator
    feeds it the precomputed stats dict; ``_check_memory_store`` (the
    config-fed wrapper that re-reads the store) is intentionally NOT
    registered, so this helper excludes both ``_from_stats`` AND the
    plain ``_check_memory_store`` wrapper.
    """
    out: set[str] = set()
    for name, obj in inspect.getmembers(checks, inspect.isfunction):
        if obj.__module__ != checks.__name__:
            continue
        if not name.startswith('_check_'):
            continue
        if name.endswith('_from_stats'):
            continue
        if name == '_check_memory_store':
            continue
        out.add(name)
    return out


def test_every_check_function_appears_in_registry():
    """Every ``_check_*`` function must be registered exactly once."""
    fn_names = _check_function_names()
    registered_fns = {fn.__name__ for _, fn, _arg_kind in checks.CHECK_REGISTRY}
    # The memory-store slot uses _check_memory_store_from_stats — that's
    # registered but isn't surfaced by _check_function_names. Allow it.
    registered_for_compare = registered_fns - {'_check_memory_store_from_stats'}
    missing = fn_names - registered_for_compare
    extra = registered_for_compare - fn_names
    assert not missing, f'check functions missing from registry: {missing}'
    assert not extra, f'registry references non-existent check functions: {extra}'


def test_registry_names_are_unique():
    """Each registered ``name`` is unique — duplicate names would mask checks."""
    names = [n for n, _, _ in checks.CHECK_REGISTRY]
    assert len(names) == len(set(names)), (
        f'duplicate registry names: {[n for n in names if names.count(n) > 1]}'
    )
    assert 'setup-ledger-writer' not in names
    assert 'setup-context-binding' in names


def test_every_submodule_check_is_reexported_and_stamped():
    """A ``_check_*`` moved into a submodule must be re-exported AND stamped.

    The facade stamps re-exported check functions to its own ``__name__``;
    the registry pins above only see functions carrying that stamp. A check
    left off the facade's hand-maintained stamp tuple is therefore invisible
    to them — re-exported or not — and an unregistered check would ship
    silently. This sweep walks the real submodules and requires both halves
    for every check function defined in the package family.
    """
    import importlib
    import pkgutil

    package_prefix = checks.__name__ + '.'
    for mod_info in pkgutil.iter_modules(checks.__path__):
        sub = importlib.import_module(package_prefix + mod_info.name)
        for name, obj in inspect.getmembers(sub, inspect.isfunction):
            if not name.startswith('_check_'):
                continue
            # Skip functions imported into the submodule from outside the
            # checks package (their __module__ is neither the facade nor a
            # checks submodule).
            if obj.__module__ != checks.__name__ and not obj.__module__.startswith(
                package_prefix
            ):
                continue
            assert getattr(checks, name, None) is obj, (
                f'{mod_info.name}.{name} is not re-exported by the facade'
            )
            assert obj.__module__ == checks.__name__, (
                f'{mod_info.name}.{name} is missing from the facade '
                f'__module__ stamp tuple'
            )


def test_find_check_resolves_every_registered_name():
    """Every registered name must resolve through :func:`find_check`."""
    for name, fn, _arg_kind in checks.CHECK_REGISTRY:
        resolved = checks.find_check(name)
        assert resolved is fn, f'find_check({name!r}) returned {resolved!r}, expected {fn!r}'


def test_find_check_returns_none_for_unknown_name():
    assert checks.find_check('not-a-real-check') is None


def test_registry_order_is_stable():
    """First and last entries pin the ordering contract.

    Bootstrap checks (``python``, ``runtime-install``, ``sqlite-vec``)
    must come first so a fundamentally broken install fails fast;
    observability checks
    (``read-audit-rate``) come last so a healthy install still surfaces
    log anomalies after the structural checks pass.
    """
    names = [n for n, _, _ in checks.CHECK_REGISTRY]
    assert names[0] == 'python'
    assert names[1] == 'runtime-install'
    assert names[2] == 'sqlite-vec'
    assert names[-1] == 'read-audit-rate'


def test_every_arg_kind_is_recognised():
    """Each registry entry's arg_kind must be one of the documented constants.

    A typo in the third slot would otherwise raise at runtime inside
    ``run_all_checks`` — this pin surfaces the mistake at test time.
    """
    valid = {
        checks.ARG_NONE, checks.ARG_CONFIG, checks.ARG_PROJECT_ROOT,
        checks.ARG_MEMORY_STATS, checks.ARG_CONFIG_PROJECT_ROOT,
    }
    for name, _fn, arg_kind in checks.CHECK_REGISTRY:
        assert arg_kind in valid, (
            f'check {name!r} has unknown arg_kind {arg_kind!r}; expected one of {sorted(valid)}'
        )
