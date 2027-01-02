"""How Doctor assembles one run: its lease, its authority and its reads of the health record."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import ResourcesConfig


def test_absent_authority_is_partial_unsealed_and_non_provisioning(tmp_path) -> None:
    from daecore.doctor.session import run_doctor

    home = tmp_path / "absent-home"
    result = run_doctor(
        home_dir=home,
        config_override=SimpleNamespace(
            resources=ResourcesConfig(),
            repo_root=tmp_path,
            index_path=home / "index.db",
        ),
    )

    assert result.scan.completeness.value == "partial"
    assert result.completed is True
    assert result.evidence_persisted is False
    assert result.verdict.value == "failed"
    assert not home.exists()
    assert result.scan.providers
    records = {record.provider_id: record for record in result.scan.providers}
    assert records['monitoring.repair.provider'].reason_code == 'authority_absent'
    assert records['runtime.settings.provider'].terminal.value == 'observed'
    assert records['observability.event-schema.provider'].terminal.value == 'observed'


@pytest.mark.usefixtures("canonical_store_authority")
def test_a_whole_run_decodes_an_old_event_only_in_its_first_and_last_reads(tmp_path, monkeypatch) -> None:
    from daecore.assurance import events
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance_runtime.authority import resolve_assurance_master
    from daecore.doctor.session import run_doctor
    from daecore.storage.meta_store import open_meta_store

    home = tmp_path / "home"
    home.mkdir()
    config = SimpleNamespace(resources=ResourcesConfig(), repo_root=tmp_path, index_path=home / "index.db")
    old = {"decision_kind": "old.decision", "outcome": "accepted"}
    meta = open_meta_store(home, bytes(resolve_assurance_master(home=home, config=config).key))
    try:
        ledger = meta.assurance_ledger()
        ledger.append(AssuranceEventType.DECISION_COMMITTED, old, correlation_id="old")
        # Every append also decodes the last event, so the counted one must not be last.
        ledger.append(AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED, {"state": "applicable"}, correlation_id="latched")
    finally:
        meta.close()
    validate, decoded = events.validate_event_payload, []

    def counted(kind, payload, **kwargs):
        if payload == old:
            decoded.append(kind)
        return validate(kind, payload, **kwargs)

    monkeypatch.setattr(events, "validate_event_payload", counted)

    result = run_doctor(home_dir=home, config_override=config)

    assert result.evidence_persisted, result.blocker
    # The backup check, the second look and the signature compare the stored rows with the first
    # read. The final proof starts from the stored events again.
    assert len(decoded) == 2


def test_session_holds_and_releases_one_campaign_lease(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore import disk_capacity
    from daecore.assurance.providers import ProviderRegistry
    from daecore.doctor import session
    from tests._helpers.doctor import doctor_result

    actions = []
    scratch_root = tmp_path / 'missing' / 'scratch'
    probes = []
    monkeypatch.setattr(disk_capacity.shutil, 'disk_usage', lambda path: (
        probes.append(path) or SimpleNamespace(free=123)))
    sealed = doctor_result()

    class Lock:
        def __init__(self, name):
            self.name = name
            self.released = False

        def release(self):
            if not self.released:
                actions.append(("release", self.name))
                self.released = True

    @contextmanager
    def authority(**_kwargs):
        integrity = object()
        yield SimpleNamespace(
            master=SimpleNamespace(key=b"k" * 32, backend="test"),
            ledger=SimpleNamespace(),
            meta_store=SimpleNamespace(),
            integrity=integrity,
        )

    def acquire(path: Path):
        actions.append(("acquire", path.name))
        return Lock(path.name)

    class Runner:
        def __init__(self, *_args, **_kwargs):
            assert _kwargs['scratch_capacity']() == 123

        def run(self, **_kwargs):
            actions.append(("receipt", "sealed"))
            return sealed

    monkeypatch.setattr(session, "open_assurance_authority", authority)
    monkeypatch.setattr(
        "daecore.held_lock.acquire_held_lock",
        acquire,
    )
    monkeypatch.setattr(
        session,
        "build_assurance_provider_set",
        lambda **_kwargs: SimpleNamespace(
            observations=ProviderRegistry(),
            campaign=ProviderRegistry(),
            integrity=object(),
            unavailable={},
        ),
    )
    monkeypatch.setattr(session, "CampaignRunner", Runner)
    monkeypatch.setattr(
        session,
        "load_validated_intent_registry",
        lambda *_args: None,
    )

    result = session.run_doctor(
        home_dir=tmp_path,
        scratch_root=scratch_root,
        config_override=SimpleNamespace(
            resources=ResourcesConfig(),
            repo_root=tmp_path,
            index_path=tmp_path / "index.db",
        ),
    )

    assert result.scan is sealed.scan and result.areas is sealed.areas
    assert probes == [tmp_path.resolve()]
    assert not scratch_root.exists()
    assert result.verdict == sealed.verdict and result.evidence_persisted == sealed.evidence_persisted
    # Doctor proves operation only; memory upkeep is daecore memory health's to read.
    assert actions == [
        ("acquire", "doctor-deep.lock"),
        ("receipt", "sealed"),
        ("release", "doctor-deep.lock"),
    ]


def test_active_campaign_returns_typed_interrupted_result_without_waiting(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.doctor import session

    def acquire(_path):
        return None

    @contextmanager
    def authority(**_kwargs):
        yield SimpleNamespace(
            master=SimpleNamespace(key=b"k" * 32, backend="test"),
            ledger=SimpleNamespace(),
            meta_store=SimpleNamespace(),
        )

    monkeypatch.setattr(session, "open_assurance_authority", authority)
    monkeypatch.setattr(
        "daecore.held_lock.acquire_held_lock",
        acquire,
    )

    result = session.run_doctor(
        home_dir=tmp_path,
        config_override=SimpleNamespace(
            resources=ResourcesConfig(),
            repo_root=tmp_path,
            index_path=tmp_path / "index.db",
        ),
    )

    assert result.scan.completeness.value == "interrupted"
    assert result.completed is False
    assert result.evidence_persisted is False
    assert not (tmp_path / "daemon_events.jsonl").exists(), "a run that checked nothing has no times to log"
    assert result.blocker == {
        "reason_code": "doctor_scan_busy",
        "owner": "Doctor campaign",
        "action": (
            "Wait for the active Doctor campaign to finish."
        ),
    }
