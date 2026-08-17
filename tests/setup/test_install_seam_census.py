"""Routed-seam census for the setup/install package.

Fault model (2026-07-31 R6.2 review, banked to R9.0): a submodule body that
should resolve a collaborator through ``daecore.setup.install`` at call time
can be silently de-routed to a local import — behavior is identical, every
behavioral test stays green, and facade patches quietly stop intercepting.

The census pins the exact routing table: every ``_install.<name>`` reference
per submodule, the rule that ``_install`` may bind only the package itself,
and that every routed name resolves on the facade. Removing a route (the
de-routing mutation) or adding one without updating the table fails here.
One behavioral tooth proves end-to-end patch interception on a live chain.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import daecore.setup.install as install_facade

_PACKAGE_DIR = Path(install_facade.__file__).resolve().parent

# module stem -> sorted names resolved through the package at call time.
# Regenerate deliberately when a slice adds or retires a routed seam.
EXPECTED_ROUTED_SEAMS: dict[str, tuple[str, ...]] = {
    'apply': (
        'AcceleratorApplyOutcome',
        'PlanApplyOutcome',
        'RefreshInstallPlan',
        '_CMD_DOCTOR_REQUIRED_ATTRS',
        '_CMD_REFRESH_REQUIRED_ATTRS',
        '_CMD_WARM_REQUIRED_ATTRS',
        '_INSTALL_CONFIG_FINGERPRINT_ENV',
        '_REFRESH_WORKSPACE_ID_ENV',
        '_apply_drift_audit_plan',
        '_autofix_orphans',
        '_refresh_install_plan_currentness',
        '_resolve_drift_audit_plan',
        '_run_refresh',
        '_run_step_in_fresh_runtime',
        '_validate_runtime_config_plan',
    ),
    'fs_safety': (
        'FsInstallPlan',
        '_apply_fs_install_plan',
        '_resolve_fs_install_plan',
        'probe_path_safety',
        'write_virtualization_ack',
    ),
    'native_memory': (
        'NativeMemoryPlan',
        'PlanApplyOutcome',
        '_apply_native_memory_plan',
        '_resolve_native_memory_plan',
    ),
    'planning': (
        'AcceleratorInstallPlan',
        'DriftAuditPlan',
        'RuntimeConfigPlan',
        'WorkspaceIntakePlan',
        '_INSTALL_NODE_DEPENDENCIES',
        '_resolve_setup_plan',
    ),
    'readiness': (
        'InstallReadiness',
        'McpReadinessProbe',
        '_ensure_install_daemon',
        '_pending_install_reconciliations',
        '_probe_mcp_readiness',
        '_runtime_config_after_intake',
    ),
}


def _census() -> tuple[dict[str, tuple[str, ...]], list[str]]:
    table: dict[str, tuple[str, ...]] = {}
    bad_bindings: list[str] = []
    for module in sorted(_PACKAGE_DIR.glob('*.py')):
        if module.name == '__init__.py':
            continue
        tree = ast.parse(module.read_text(encoding='utf-8'))
        names: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == '_install'
            ):
                names.add(node.attr)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.asname == '_install'
                        and alias.name != 'daecore.setup.install'
                    ):
                        bad_bindings.append(f'{module.name}: {alias.name}')
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.asname == '_install' or alias.name == '_install':
                        bad_bindings.append(
                            f'{module.name}: from {node.module} import {alias.name}'
                        )
        if names:
            table[module.stem] = tuple(sorted(names))
    return table, bad_bindings


def test_routed_seam_table_is_exact():
    table, _ = _census()
    assert table == EXPECTED_ROUTED_SEAMS, (
        'setup/install package routing changed. A missing name is a silent '
        'de-routing (facade patches stop intercepting); a new name must be '
        'added to EXPECTED_ROUTED_SEAMS deliberately.'
    )


def test_seam_alias_binds_only_the_package():
    _, bad_bindings = _census()
    assert bad_bindings == [], (
        '`_install` must always bind daecore.setup.install itself; any other '
        f'binding silently bypasses facade patches: {bad_bindings}'
    )


def test_every_routed_seam_resolves_on_the_facade():
    table, _ = _census()
    missing = sorted({
        name
        for names in table.values()
        for name in names
        if not hasattr(install_facade, name)
    })
    assert missing == [], (
        f'routed names must exist on the facade or every call raises: {missing}'
    )


def test_fs_preflight_routes_collaborators_through_the_package(monkeypatch):
    """One live chain: wrapper → resolve → probe, all intercepted via the
    facade. A de-routed body would run the real collaborators and never
    touch these sentinels."""
    from daecore.setup.install import fs_safety

    probe_calls: list[object] = []

    def _safe_probe(path):
        probe_calls.append(path)
        return SimpleNamespace(status='safe')

    monkeypatch.setattr(install_facade, 'probe_path_safety', _safe_probe)
    opts = SimpleNamespace(force_virtualized_fs=False)

    assert fs_safety._run_fs_virtualization_preflight(opts) is None
    assert len(probe_calls) == 1

    refusing_plan = install_facade.FsInstallPlan(refusal='blocked for the test')
    monkeypatch.setattr(
        install_facade,
        '_resolve_fs_install_plan',
        lambda _opts: refusing_plan,
    )
    assert fs_safety._run_fs_virtualization_preflight(opts) == 1
    # The probe was not consulted again: the patched resolve intercepted
    # the chain before it, proving the wrapper routes through the facade.
    assert len(probe_calls) == 1
