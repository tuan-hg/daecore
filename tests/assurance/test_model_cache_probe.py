"""Doctor's model-cache probe: staging and collection-blocker evidence."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from daecore.assurance.repair.probes.inference import _check_model_cache


def _inventory(**overrides):
    base = {
        'managed_bundles': 3,
        'unique_bundle_bytes': 300,
        'hardlink_savings_bytes': 100,
        'staging_bytes': 0,
        'eligible_bundle_bytes': 0,
        'blockers': (),
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_blockers_surface_as_info_evidence_not_a_repair_trigger():
    # A constrained collection is a documented safe steady state (an old
    # runtime's lease pins its bundles until replaced). INFO keeps the
    # evidence in `doctor --verbose` without failing Doctor on a healthy
    # install or routing `--fix` into a model download that cannot release
    # someone else's lease.
    blocked = _inventory(
        blockers=('model lease is invalid: C:/models/leases/bad.json',),
    )
    with patch(
        'daecore.inference.model.cache.inspect_model_cache',
        return_value=blocked,
    ):
        finding = _check_model_cache()
    assert finding.status == 'INFO'
    assert 'collection constrained' in finding.message
    assert 'bad.json' in finding.message


def test_blocker_overflow_is_counted_not_dropped():
    blocked = _inventory(blockers=tuple(f'blocker-{i}' for i in range(5)))
    with patch(
        'daecore.inference.model.cache.inspect_model_cache',
        return_value=blocked,
    ):
        finding = _check_model_cache()
    assert finding.status == 'INFO'
    assert 'blocker-0' in finding.message
    assert '(+2 more)' in finding.message


def test_healthy_cache_reports_accounting_as_ok():
    healthy = _inventory(staging_bytes=42)
    with patch(
        'daecore.inference.model.cache.inspect_model_cache',
        return_value=healthy,
    ):
        finding = _check_model_cache()
    assert finding.status == 'OK'
    assert '3 bundle(s)' in finding.message
    assert '42 resumable staging byte(s)' in finding.message


def test_unreadable_cache_degrades_to_warn_not_a_crash():
    with patch(
        'daecore.inference.model.cache.inspect_model_cache',
        side_effect=OSError('ledger unreadable'),
    ):
        finding = _check_model_cache()
    assert finding.status == 'WARN'
    assert 'could not be inspected' in finding.message
