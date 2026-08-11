"""Merged doctor rows must not report healthier than their worst arm.

The check surface consolidated many probes into single rows, each picking a
status from a hand-written severity map. Every constituent arm kept its own
tests, but the COMPOSING functions had none — so a severity map that swallows
a status, or an arm quietly dropped from a composite, passed the whole suite.

Sibling of the per-arm files (`test_doctor_mcp_wiring.py`,
`test_encstore_signals.py`, `test_generations_checks.py`, `test_read_audit.py`),
which sit at their recorded size baselines.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.doctor.checks import daemon_health, encryption, event_log, generations, runtime
from daecore.doctor.signals import DoctorFinding, EncStoreFailure
from tests.doctor.test_residency_checks import (
    _cfg as _residency_cfg,
)
from tests.doctor.test_residency_checks import (
    _index_with_metas as _residency_index,
)


def _f(name: str, status: str, message: str, **kw) -> DoctorFinding:
    return DoctorFinding(name, status, message, **kw)


def test_status_summary_rejects_an_unknown_status():
    from daecore.doctor.checks import status_summary

    with pytest.raises(ValueError, match='unknown doctor status'):
        status_summary([DoctorFinding('x', 'MYSTERY', 'not a real status')])


# === build residency: deferral + served-index decision =======================


def test_build_residency_joins_both_warns(monkeypatch, tmp_path):
    """A pressured build AND a deferred rebuild surface in one WARN row."""
    from daecore.doctor import checks

    note = 'an automatic index rebuild was deferred'
    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: {'note': note},
    )
    payload = json.dumps({
        'mode': 'sequential',
        'mid_build': {'pressure': True},
    })
    db = _residency_index(tmp_path, {'residency_decision': payload})
    f = checks._check_build_residency(_residency_cfg(db))
    assert f.status == 'WARN'
    assert 'memory-pressure' in f.message
    assert note in f.message


def test_build_residency_healthy_reports_the_recorded_mode(monkeypatch, tmp_path):
    from daecore.doctor import checks

    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: None,
    )
    payload = json.dumps({'mode': 'coresident'})
    db = _residency_index(tmp_path, {'residency_decision': payload})
    f = checks._check_build_residency(_residency_cfg(db))
    assert f.status == 'OK'
    assert 'coresident' in f.message


def test_build_residency_skip_composes_with_quiet_deferral(monkeypatch, tmp_path):
    """No index + no deferral: SKIP that still states the deferral probe ran."""
    from daecore.doctor import checks

    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: None,
    )
    f = checks._check_build_residency(_residency_cfg(tmp_path / 'missing.db'))
    assert f.status == 'SKIP'
    assert 'no index' in f.message
    assert 'no deferred index rebuild recorded' in f.message


def test_build_residency_deferral_warn_survives_decision_skip(monkeypatch, tmp_path):
    """A deferred rebuild must warn even when the served index has no record."""
    from daecore.doctor import checks

    note = 'an automatic index rebuild was deferred'
    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: {'note': note},
    )
    f = checks._check_build_residency(_residency_cfg(tmp_path / 'missing.db'))
    assert f.status == 'WARN'
    assert note in f.message


# === daemon: pidfile + /health ===============================================


def test_an_activation_arm_is_not_flattened_to_ok(monkeypatch):
    """The defect the severity map exists to prevent.

    `_check_daemon` scores arms through `severity.get(status, 0)`, so a status
    missing from the map sorts BELOW `OK`. If ACTIVATION were dropped from the
    map, `max()` would pick the healthy pidfile arm, `worst.status != 'OK'`
    would be False, and the row would return OK — doctor exiting 0 on a live
    daemon serving a stale runtime fingerprint, which is the exact silent
    failure this check was written for.
    """
    monkeypatch.setattr(
        daemon_health, '_daemon_pidfile_finding',
        lambda _snapshot: _f('daemon', 'OK', 'daemon.pid present (pid=123)'),
    )
    monkeypatch.setattr(
        daemon_health, '_daemon_http_health_finding',
        lambda _snapshot: _f('daemon', 'ACTIVATION', 'stale runtime fingerprint detected'),
    )

    finding = daemon_health._check_daemon()

    assert finding.status == 'ACTIVATION'
    assert 'stale runtime fingerprint' in finding.message


def test_activation_outranks_a_simultaneous_warn(monkeypatch):
    """The default row leads with the worst cause; detail keeps the other."""
    monkeypatch.setattr(
        daemon_health, '_daemon_pidfile_finding',
        lambda _snapshot: _f('daemon', 'WARN', 'daemon.pid is missing'),
    )
    monkeypatch.setattr(
        daemon_health, '_daemon_http_health_finding',
        lambda _snapshot: _f('daemon', 'ACTIVATION', 'stale runtime fingerprint detected'),
    )

    finding = daemon_health._check_daemon()

    assert finding.status == 'ACTIVATION'
    assert 'stale runtime fingerprint' in finding.message
    assert 'daemon.pid is missing' not in finding.message
    assert 'daemon.pid is missing' in finding.detail


def test_a_cold_daemon_reads_as_normal_not_as_two_failures(monkeypatch):
    """The reason the two rows were merged.

    Separately, a cold daemon printed two rows that each read as a failure
    ("no daemon listening; … n/a") for what is the normal launcher-started
    state.
    """
    monkeypatch.setattr(
        daemon_health, '_daemon_pidfile_finding',
        lambda _snapshot: _f('daemon', 'OK', 'no daemon listening; pidfile state n/a'),
    )
    monkeypatch.setattr(
        daemon_health, '_daemon_http_health_finding',
        lambda _snapshot: _f('daemon', 'OK', 'no daemon listening; /health n/a'),
    )

    finding = daemon_health._check_daemon()

    assert finding.status == 'OK'
    assert 'launcher starts it on demand' in finding.message
    assert 'n/a' not in finding.message


def test_a_healthy_live_daemon_reports_both_facts(monkeypatch):
    monkeypatch.setattr(
        daemon_health, '_daemon_pidfile_finding',
        lambda _snapshot: _f('daemon', 'OK', 'daemon.pid present (pid=42)'),
    )
    monkeypatch.setattr(
        daemon_health, '_daemon_http_health_finding',
        lambda _snapshot: _f('daemon', 'OK', '/health responsive (version=1.2.3)'),
    )

    finding = daemon_health._check_daemon()

    assert finding.status == 'OK'
    assert '/health responsive' in finding.message
    assert 'pid=42' in finding.message


def test_daemon_row_connects_once_and_derives_both_arms(monkeypatch, tmp_path):
    """The merged row must also share the underlying liveness snapshot."""
    import socket
    import urllib.request

    calls = 0

    class _Socket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps({
                'version': '1.2.3',
                'drain': {},
                'runtime_fingerprint': 'current',
            }).encode()

    def _connect(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return _Socket()

    (tmp_path / 'daemon.pid').write_text('42', encoding='utf-8')
    monkeypatch.setattr(socket, 'create_connection', _connect)
    monkeypatch.setattr(urllib.request, 'urlopen', lambda *_a, **_kw: _Response())
    monkeypatch.setattr(daemon_health, 'home', lambda: tmp_path, raising=False)
    monkeypatch.setattr(
        daemon_health, 'runtime_fingerprint', lambda: 'current', raising=False,
    )

    finding = daemon_health._check_daemon()

    assert finding.status == 'OK'
    assert calls == 1


# === keystore: keychain + tier + tpm =========================================


def test_the_worst_arms_structured_payload_reaches_the_json_surface(monkeypatch):
    """`--json` consumers route on `payload.failure_mode`, not on prose.

    `_serialize_finding` publishes `payload` into the doctor JSON. Dropping the
    passthrough would leave the human row correct while silently stripping the
    machine surface's failure-mode routing — a break no message assertion sees.
    """
    failure = EncStoreFailure(
        failure_mode='machine_derived_tier_refused',
        detail='current backend tier: MACHINE_DERIVED',
    )
    monkeypatch.setattr(
        encryption, '_keychain_unreachable_finding',
        lambda _snapshot: _f('keychain-unreachable-at-startup', 'OK', 'keystore reachable'),
    )
    monkeypatch.setattr(
        encryption, '_machine_derived_tier_finding',
        lambda _snapshot: _f(
            'machine-derived-tier-refused', 'FAIL', 'only the machine-derived key is available',
            payload=failure,
        ),
    )
    monkeypatch.setattr(
        encryption, '_tpm_unavailable_finding',
        lambda _snapshot: _f('tpm-unavailable-after-opt-in', 'OK', 'no TPM opt-in recorded'),
    )

    finding = encryption._check_keystore(None)

    assert finding.status == 'FAIL'
    assert finding.payload is failure
    assert finding.payload.failure_mode == 'machine_derived_tier_refused'


def test_a_warn_arm_is_reported_alongside_the_failing_one(monkeypatch):
    """A secondary warning remains in detail without muddying the repair."""
    monkeypatch.setattr(
        encryption, '_keychain_unreachable_finding',
        lambda _snapshot: _f('keychain-unreachable-at-startup', 'FAIL', 'keystore verdict: UNAVAILABLE'),
    )
    monkeypatch.setattr(
        encryption, '_machine_derived_tier_finding',
        lambda _snapshot: _f('machine-derived-tier-refused', 'OK', 'strong tier available'),
    )
    monkeypatch.setattr(
        encryption, '_tpm_unavailable_finding',
        lambda _snapshot: _f('tpm-unavailable-after-opt-in', 'WARN', 'TPM opted in but unavailable'),
    )

    finding = encryption._check_keystore(None)

    assert finding.status == 'FAIL'
    assert 'UNAVAILABLE' in finding.message
    assert 'TPM opted in but unavailable' not in finding.message
    assert 'TPM opted in but unavailable' in finding.detail


def test_a_future_fail_cannot_be_downgraded_by_build_residency(monkeypatch):
    from daecore.doctor.checks import index as index_checks

    monkeypatch.setattr(
        index_checks,
        '_residency_decision_finding',
        lambda _config: _f('build-residency', 'FAIL', 'served build is corrupt'),
    )
    monkeypatch.setattr(
        index_checks,
        '_residency_skip_finding',
        lambda _config: _f('build-residency', 'OK', 'no rebuild deferred'),
    )

    finding = index_checks._check_build_residency(None)

    assert finding.status == 'FAIL'
    assert 'served build is corrupt' in finding.message


def test_a_future_fail_cannot_be_downgraded_by_mcp_traffic(monkeypatch):
    monkeypatch.setattr(event_log, '_capture_mcp_traffic_snapshot', lambda: object())
    monkeypatch.setattr(
        event_log,
        '_mcp_rate_limit_finding',
        lambda _snapshot: _f('mcp-traffic', 'FAIL', 'event evidence is corrupt'),
    )
    monkeypatch.setattr(
        event_log,
        '_read_audit_rate_finding',
        lambda _snapshot: _f('mcp-traffic', 'OK', 'rate is normal'),
    )

    finding = event_log._check_mcp_traffic()

    assert finding.status == 'FAIL'
    assert 'event evidence is corrupt' in finding.message


def test_an_unreadable_arm_is_a_caveat_on_the_ok_row(monkeypatch):
    """A SKIP arm makes the OK narrower than it looks, and must still be said.

    Separately, "store presence could not be determined (PermissionError)" was
    a visible row. Folded into a bare OK, it turned "two of three probes
    answered" into a confident all-clear over an unreadable store directory.
    """
    monkeypatch.setattr(
        encryption, '_keychain_unreachable_finding',
        lambda _snapshot: _f(
            'keychain-unreachable-at-startup', 'SKIP',
            'store presence could not be determined (PermissionError)',
        ),
    )
    monkeypatch.setattr(
        encryption, '_machine_derived_tier_finding',
        lambda _snapshot: _f(
            'machine-derived-tier-refused', 'OK',
            'strong keystore backend resolving (os_keychain)',
        ),
    )
    monkeypatch.setattr(
        encryption, '_tpm_unavailable_finding',
        lambda _snapshot: _f('tpm-unavailable-after-opt-in', 'OK', 'no TPM opt-in recorded'),
    )

    finding = encryption._check_keystore(None)

    assert finding.status == 'OK'
    assert 'os_keychain' in finding.message
    assert 'could not be determined' in finding.message


def test_all_healthy_arms_render_one_ok_row(monkeypatch):
    monkeypatch.setattr(
        encryption, '_keychain_unreachable_finding',
        lambda _snapshot: _f('keychain-unreachable-at-startup', 'OK', 'keystore reachable'),
    )
    monkeypatch.setattr(
        encryption, '_machine_derived_tier_finding',
        lambda _snapshot: _f('machine-derived-tier-refused', 'OK', 'strong tier available'),
    )
    monkeypatch.setattr(
        encryption, '_tpm_unavailable_finding',
        lambda _snapshot: _f('tpm-unavailable-after-opt-in', 'OK', 'no TPM opt-in recorded'),
    )

    finding = encryption._check_keystore(None)

    assert finding.status == 'OK'
    assert finding.name == 'keystore'


def test_keystore_row_resolves_the_backend_once(monkeypatch, tmp_path):
    """All three verdicts describe one keychain resolution, not three moments."""
    from daecore.security import sqlcipher_keystore as keystore

    calls = 0
    monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', raising=False)

    def _resolve(**_kwargs):
        nonlocal calls
        calls += 1
        return keystore.KeystoreVerdict(
            backend=keystore.KeystoreBackend.TPM,
            key=b'x' * 32,
        )

    monkeypatch.setattr(encryption, '_encrypted_store_presence', lambda _config: ('present', None))
    monkeypatch.setattr(encryption, 'home', lambda: tmp_path)
    monkeypatch.setattr(keystore, 'resolve_key', _resolve)

    finding = encryption._check_keystore(None)

    assert finding.status == 'OK'
    assert calls == 1


# === mcp-traffic: limiter pressure + read-audit volume =======================


def test_limiter_pressure_is_not_demoted_by_audit_volume(monkeypatch):
    """The composite's own docstring promises INFO never outranks WARN.

    Limiter pressure names a runaway loop and carries a `--fix` pointer;
    read-audit volume is an INFO notice. Inverting the map would render the
    warning as a notice — dropping it out of the warning tally and out of the
    problems-first ordering — while every arm-level test still passed.
    """
    monkeypatch.setattr(
        event_log, '_mcp_rate_limit_finding',
        lambda _snapshot: _f('mcp-traffic', 'WARN', 'mcp_rate_limit_rate_anomaly: 90/100'),
    )
    monkeypatch.setattr(
        event_log, '_read_audit_rate_finding',
        lambda _snapshot: _f('mcp-traffic', 'INFO', 'read_audit_rate_anomaly: 300 calls in one minute'),
    )

    finding = event_log._check_mcp_traffic()

    assert finding.status == 'WARN'
    assert 'mcp_rate_limit_rate_anomaly' in finding.message
    # The INFO arm is still reported; it is demoted in status, not dropped.
    assert 'read_audit_rate_anomaly' in finding.message


def test_an_audit_anomaly_alone_still_surfaces(monkeypatch):
    monkeypatch.setattr(
        event_log, '_mcp_rate_limit_finding',
        lambda _snapshot: _f('mcp-traffic', 'OK', 'rate_limited events: 0/100 (0.0%)'),
    )
    monkeypatch.setattr(
        event_log, '_read_audit_rate_finding',
        lambda _snapshot: _f('mcp-traffic', 'INFO', 'read_audit_rate_anomaly: 300 calls in one minute'),
    )

    finding = event_log._check_mcp_traffic()

    assert finding.status == 'INFO'
    assert 'read_audit_rate_anomaly' in finding.message


def test_mcp_traffic_reads_and_parses_one_log_tail(monkeypatch, tmp_path):
    """Limiter and audit rates are two derivations of one event window."""
    from daecore.observability import rotate

    calls = 0
    path = tmp_path / 'mcp_events.jsonl'
    now = datetime.now(UTC).isoformat()
    rows = [
        (path, 1, json.dumps({'kind': 'read_audit', 'timestamp': now})),
        (path, 2, json.dumps({'kind': 'rate_limited', 'timestamp': now})),
    ]

    def _read(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return rows

    monkeypatch.setattr(event_log, 'home', lambda: tmp_path, raising=False)
    monkeypatch.setattr(rotate, 'rotated_log_paths', lambda _path: [path])
    monkeypatch.setattr(rotate, 'read_rotated_lines', _read)

    finding = event_log._check_mcp_traffic()

    assert finding.name == 'mcp-traffic'
    assert calls == 1


# === index-generation: pointer + integrity + publication =====================


@pytest.fixture
def served_pointer(monkeypatch):
    """A resolving pointer, so the composite reaches its downstream arms."""
    monkeypatch.setattr(
        generations,
        '_snapshot',
        lambda config: SimpleNamespace(generation=7, path=None),
    )
    monkeypatch.setattr(
        generations, '_generation_pointer_finding',
        lambda config, snapshot: _f('index-generation', 'OK', 'serving generation 7'),
    )


def test_an_incomplete_publication_reaches_the_row(monkeypatch, served_pointer):
    """Pins the third arm, which is otherwise droppable with the suite green.

    An interrupted publication (crash between the pointer flip and source
    reconciliation) leaves a generation that serves normally and verifies
    normally. This row is the only place that state is visible, so a composite
    that stopped calling the publication arm would look healthy in every other
    test.
    """
    monkeypatch.setattr(
        generations, '_generation_integrity_finding',
        lambda config, snapshot: _f('index-generation', 'OK', 'generation 7 passed integrity verification'),
    )
    monkeypatch.setattr(
        generations, '_generation_publication_finding',
        lambda config, snapshot: _f(
            'index-generation', 'FAIL',
            'generation 7 is being served but its publication did not complete',
        ),
    )

    finding = generations._check_index_generation(None)

    assert finding.status == 'FAIL'
    assert 'publication did not complete' in finding.message


def test_a_failed_integrity_verdict_reaches_the_row(monkeypatch, served_pointer):
    monkeypatch.setattr(
        generations, '_generation_integrity_finding',
        lambda config, snapshot: _f(
            'index-generation', 'FAIL', 'generation 7 failed integrity verification',
        ),
    )
    monkeypatch.setattr(
        generations, '_generation_publication_finding',
        lambda config, snapshot: _f('index-generation', 'OK', 'generation 7 completed publication'),
    )

    finding = generations._check_index_generation(None)

    assert finding.status == 'FAIL'
    assert 'failed integrity verification' in finding.message


def test_both_downstream_failures_are_reported_together(monkeypatch, served_pointer):
    monkeypatch.setattr(
        generations, '_generation_integrity_finding',
        lambda config, snapshot: _f('index-generation', 'FAIL', 'generation 7 failed integrity verification'),
    )
    monkeypatch.setattr(
        generations, '_generation_publication_finding',
        lambda config, snapshot: _f('index-generation', 'FAIL', 'publication did not complete'),
    )

    finding = generations._check_index_generation(None)

    assert finding.status == 'FAIL'
    assert 'failed integrity verification' in finding.message
    assert 'publication did not complete' in finding.message


def test_an_unusable_pointer_short_circuits_before_the_other_arms(monkeypatch):
    """Causality: nothing downstream can be verified without a served generation.

    The downstream arms must not run at all — calling them would produce a
    second diagnosis of the same root cause.
    """
    monkeypatch.setattr(
        generations,
        '_snapshot',
        lambda config: SimpleNamespace(generation=7, path=None),
    )
    monkeypatch.setattr(
        generations, '_generation_pointer_finding',
        lambda config, snapshot: _f('index-generation', 'FAIL', 'the generation pointer is missing'),
    )

    def _must_not_run(config, snapshot):
        raise AssertionError('downstream arm ran despite an unusable pointer')

    monkeypatch.setattr(generations, '_generation_integrity_finding', _must_not_run)
    monkeypatch.setattr(generations, '_generation_publication_finding', _must_not_run)

    finding = generations._check_index_generation(None)

    assert finding.status == 'FAIL'
    assert 'pointer is missing' in finding.message


def test_an_unverifiable_artifact_is_a_caveat_not_a_failure(monkeypatch, served_pointer):
    """A SKIP arm must not be silently dropped from a healthy row."""
    monkeypatch.setattr(
        generations, '_generation_integrity_finding',
        lambda config, snapshot: _f(
            'index-generation', 'SKIP',
            'the index key is unavailable, so integrity could not be verified',
            detail='PermissionError: key file is unreadable',
        ),
    )
    monkeypatch.setattr(
        generations, '_generation_publication_finding',
        lambda config, snapshot: _f('index-generation', 'OK', 'generation 7 completed publication'),
    )

    finding = generations._check_index_generation(None)

    assert finding.status == 'OK'
    assert 'serving generation 7' in finding.message
    assert 'integrity could not be verified' in finding.message
    assert finding.detail == 'PermissionError: key file is unreadable'


def test_generation_row_uses_the_run_snapshot_for_every_arm(monkeypatch, tmp_path):
    """No arm may re-resolve a pointer after the report pins its generation."""
    from daecore.storage.index_generations import GenerationSnapshot

    base = tmp_path / 'index.db'
    served = tmp_path / 'index.db.gen-0007'
    served.touch()
    snapshot = GenerationSnapshot(
        base=base,
        path=served,
        generation=7,
        token=(7, 0.0, 0),
        pointer_created_at=0.0,
    )

    class _Cfg:
        index_path = served
        _doctor_index_base = base
        _doctor_index_snapshot = snapshot

    monkeypatch.setattr(
        generations,
        'capture_generation_snapshot',
        lambda _base: (_ for _ in ()).throw(AssertionError('snapshot recaptured')),
    )
    monkeypatch.setattr(generations, 'verify_index_file', lambda _path: None)
    monkeypatch.setattr(
        generations,
        '_generation_publication_finding',
        lambda _config, _snapshot: _f(
            'index-generation', 'OK', 'generation 7 completed publication',
        ),
    )

    finding = generations._check_index_generation(_Cfg())

    assert finding.status == 'OK'
    assert 'serving generation 7' in finding.message


# === host-templates / host-runtime: cross-row deferral =======================


def test_an_unimportable_setup_layer_does_not_swallow_a_broken_codex_config(
    monkeypatch, tmp_path,
):
    """The compound failure this row exists to surface.

    The user-scope Codex probe runs BEFORE the per-target loop, so returning
    from inside that loop on an unimportable setup layer discarded a FAIL the
    Codex CLI refuses to launch on, and reported only the SKIP. A broken
    install plus a broken host config is exactly the case where the quiet half
    must not swallow the loud one.
    """
    from daecore.doctor.checks import mcp_surface
    from daecore.doctor.checks import setup_drift as sd
    from daecore.doctor.checks._common import WorkspaceTarget

    monkeypatch.setattr(
        sd, '_template_drift_scan',
        lambda root: sd._TemplateDriftScan(unavailable='ImportError: daecore.setup'),
    )
    monkeypatch.setattr(
        mcp_surface, '_codex_config_transport_finding',
        lambda path: _f('host-templates', 'FAIL', f'Codex config at {path} is not valid TOML'),
    )

    rows = sd._check_host_templates(
        [WorkspaceTarget(root=tmp_path, label='ws', workspace_id='w1')],
    )

    assert any(r.status == 'FAIL' and 'not valid TOML' in r.message for r in rows), (
        'the broken Codex config was swallowed by the setup-layer SKIP'
    )
    # The SKIP is still reported — it is a real gap, just not the only news.
    assert any(r.status == 'SKIP' and 'not importable' in r.message for r in rows)


def test_host_template_fail_cause_is_never_hidden_behind_warn_fragments():
    from daecore.doctor.checks import setup_drift as sd

    bucket = sd._HostTemplateBucket()
    bucket.frags.extend(['template warning', 'sentinel warning', 'Codex cannot start'])
    bucket.add('WARN', 'template-drift')
    bucket.add('WARN', 'sentinel-orphans')
    bucket.add(
        'FAIL',
        'codex-config',
        _f('host-templates', 'FAIL', 'Codex cannot start'),
    )

    status, message, detail = bucket.render()

    assert status == 'FAIL'
    assert 'Codex cannot start' in message
    assert detail is not None
    assert 'template warning' in detail


def test_a_broken_project_config_does_not_suppress_the_live_codex_verdict(
    monkeypatch, tmp_path,
):
    """`host-runtime` may only defer to a root `host-templates` actually scans.

    Its project roots come from the registry; the templates row scans doctor's
    own workspace targets. Those sets diverge when the registry read fails or
    `--project-root` narrows the run, and deferring across that gap dropped the
    `codex mcp list` verdict for the CURRENT environment with nothing to
    replace it.
    """
    from daecore.doctor.checks import mcp_surface

    other_root = tmp_path / 'unscanned-workspace'
    monkeypatch.delenv('CODEX_HOME', raising=False)
    monkeypatch.setattr(mcp_surface, '_codex_config_mentions_daecore', lambda path: True)
    monkeypatch.setattr(
        mcp_surface, '_codex_config_transport_finding',
        lambda path: (
            _f('host-templates', 'FAIL', 'not valid TOML')
            if other_root in path.parents else None
        ),
    )
    monkeypatch.setattr(mcp_surface, '_run_codex_mcp_list', lambda env=None: (0, 'daecore', ''))

    finding = mcp_surface._codex_runtime_finding([other_root])

    assert finding is not None, 'the live Codex verdict was suppressed by an unscanned root'
    assert finding.status == 'OK'
    assert 'shows Daecore' in finding.message


def test_a_broken_user_config_still_suppresses_the_live_verdict(monkeypatch, tmp_path):
    """The deferral that IS correct must survive the narrowing.

    `host-templates` always probes the user-scope Codex config, so a live-probe
    WARN on top of that FAIL would be a second row for one root cause.
    """
    from daecore.doctor.checks import mcp_surface

    monkeypatch.delenv('CODEX_HOME', raising=False)
    monkeypatch.setattr(mcp_surface, '_codex_config_mentions_daecore', lambda path: True)
    monkeypatch.setattr(
        mcp_surface, '_codex_config_transport_finding',
        lambda path: _f('host-templates', 'FAIL', 'not valid TOML'),
    )

    assert mcp_surface._codex_runtime_finding([tmp_path]) is None


# === the manual-actions contract =============================================
#
# Generic on purpose: a check that discovers a state `--fix` cannot converge
# declares it on the finding, and the remediation layer refuses without
# prompting. These pin the CONTRACT, so a second unrepairable state added
# later needs no change in the remediation layer and no new test here.


def _ctx(tmp_path, **kw):
    from daecore.doctor.remediation._common import RemediationContext

    base = {'project_root': tmp_path, 'yes': True, 'dry_run': True, 'config': None}
    base.update(kw)
    return RemediationContext(**base)


def test_a_declared_manual_action_overrides_the_registered_tier(tmp_path):
    """The useless prompt, removed at its source.

    `host-templates` is registered PROMPT because most of its arms ARE
    repairable. A row whose finding declares a manual action must not inherit
    that tier: asking an operator to approve a repair that cannot run wastes
    the approval and then fails.
    """
    from daecore.doctor.remediation import SafetyTier, resolve_remediation

    plan = resolve_remediation(
        'host-templates', 'FAIL', ctx=_ctx(tmp_path),
        payload={'arms': ['codex-config'], 'manual_actions': ['Hand-fix the TOML.']},
    )

    assert plan.entry.tier is SafetyTier.UNFIXABLE
    assert plan.manual_actions == ('Hand-fix the TOML.',)


def test_the_declared_instruction_replaces_the_registry_description(tmp_path):
    """The registry description generalizes; the instruction names this state.

    Routing to UNFIXABLE alone would have printed "Re-render the owned host
    templates" for a TOML syntax error — a wrong instruction in place of a
    useless one.
    """
    from daecore.doctor.remediation import apply_resolved_remediation, resolve_remediation

    plan = resolve_remediation(
        'host-templates', 'FAIL', ctx=_ctx(tmp_path),
        payload={'arms': ['codex-config'], 'manual_actions': ['Hand-fix the TOML syntax error.']},
    )
    outcome = apply_resolved_remediation(plan, ctx=_ctx(tmp_path))

    assert outcome.status == 'skipped'
    assert 'Hand-fix the TOML syntax error.' in outcome.detail
    assert 'Re-render' not in outcome.detail
    # Still routed into the manual-actions section, which keys on this pair.
    assert 'Requires operator action' in outcome.detail


def test_the_direct_dispatch_path_honours_it_too(tmp_path):
    """One surface ignoring the convention would reintroduce the prompt."""
    from daecore.doctor.remediation import dispatch

    outcome = dispatch(
        'host-templates', 'FAIL', ctx=_ctx(tmp_path),
        payload={'manual_actions': ['Hand-fix the TOML.']},
    )

    assert outcome.status == 'skipped'
    assert 'Hand-fix the TOML.' in outcome.detail


def test_a_row_without_declared_actions_keeps_its_repair(tmp_path):
    """The mechanism must not blanket-disable repairs.

    Without this, a bug that made every payload look like it declared manual
    actions would silently turn `--fix` into a no-op across the board.
    """
    from daecore.doctor.remediation import SafetyTier, resolve_remediation

    plan = resolve_remediation(
        'host-templates', 'WARN', ctx=_ctx(tmp_path), payload={'arms': ['template-drift']},
    )

    assert plan.entry.tier is SafetyTier.PROMPT
    assert plan.manual_actions == ()
    assert plan.fn is not None


def test_an_unparseable_codex_config_declares_its_own_hand_fix(tmp_path):
    """End to end: the probe that knows the state supplies the words."""
    from daecore.doctor.checks import mcp_surface
    from daecore.doctor.remediation import manual_actions_from_payload

    config = tmp_path / 'config.toml'
    config.write_text('[mcp_servers.daecore]\ncommand = "broken\n', encoding='utf-8')

    finding = mcp_surface._codex_config_transport_finding(config)

    assert finding is not None and finding.status == 'FAIL'
    actions = manual_actions_from_payload(finding.payload)
    assert actions and 'Hand-fix the TOML syntax error' in actions[0]


def test_a_repairable_codex_problem_declares_nothing(tmp_path):
    """Only the unrepairable state opts out — a missing transport is fixable."""
    from daecore.doctor.checks import mcp_surface
    from daecore.doctor.remediation import manual_actions_from_payload

    config = tmp_path / 'config.toml'
    config.write_text('[mcp_servers.daecore]\nenv = {}\n', encoding='utf-8')

    finding = mcp_surface._codex_config_transport_finding(config)

    assert finding is not None and finding.status == 'FAIL'
    assert manual_actions_from_payload(finding.payload) == ()


# === gpu: the upgrade sentence is gated on an actual plan ====================


def _dml_status(detail: str):
    from daecore.inference.accelerator import AcceleratorStatus

    return AcceleratorStatus(
        providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
        gpu_hardware_detected=True,
        gpu_hardware_detail=detail,
        platform='win32',
    )


def test_a_non_nvidia_accelerator_is_not_told_to_switch_to_cuda(monkeypatch):
    """DirectML on AMD cannot take the CUDA switch, so it must not be offered.

    The row is OK either way — DirectML is a supported configuration, not a
    defect — but naming a switch this machine cannot perform is a dead end.
    """
    from daecore.inference import accelerator

    monkeypatch.setattr(
        accelerator, 'detect_accelerator_status',
        lambda: _dml_status('AMD Radeon RX 7900 XTX'),
    )

    finding = runtime._check_gpu()

    assert finding.status == 'OK'
    assert 'DmlExecutionProvider' in finding.message
    assert '--accelerator cuda' not in finding.message


# === environment: unknown vars + model shadows ===============================


def test_both_environment_problems_render_in_one_row(monkeypatch):
    """A typo'd variable and a forgotten model override are separate causes."""
    from daecore import envconf

    monkeypatch.setattr(envconf, 'unknown_env_vars', lambda: ['DAECORE_RERANK_MOD'])
    monkeypatch.setattr(
        envconf, 'get',
        lambda name: 'some-model' if name == 'DAECORE_EMBED_MODEL' else None,
    )

    finding = runtime._check_environment()

    assert finding.status == 'WARN'
    assert 'DAECORE_RERANK_MOD' in finding.message
    assert 'DAECORE_EMBED_MODEL=some-model' in finding.message
    assert 'env overrides toml' in finding.message


def test_a_clean_environment_reports_ok(monkeypatch):
    from daecore import envconf

    monkeypatch.setattr(envconf, 'unknown_env_vars', lambda: [])
    monkeypatch.setattr(envconf, 'get', lambda name: None)

    finding = runtime._check_environment()

    assert finding.status == 'OK'
    assert finding.name == 'environment'
