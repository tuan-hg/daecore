from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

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
    # No classifier installation record: its Labeling check is in no part of the result.
    assert 'background.labeling.provider' not in records
    assert 'Labeling' not in {check.name for area in result.areas for check in area.checks}


def test_an_installed_classifier_keeps_its_labeling_check(tmp_path, monkeypatch) -> None:
    from daecore.doctor.session import run_doctor

    monkeypatch.setattr('daecore.classifier.installation.visible', lambda home_dir=None: True)
    home = tmp_path / "absent-home"
    result = run_doctor(
        home_dir=home,
        config_override=SimpleNamespace(
            resources=ResourcesConfig(),
            repo_root=tmp_path,
            index_path=home / "index.db",
        ),
    )

    assert 'background.labeling.provider' in {record.provider_id for record in result.scan.providers}
    assert 'Labeling' in {check.name for area in result.areas for check in area.checks}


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
    # The busy result covers the same checks a run would: no Labeling without the classifier.
    assert 'background.labeling.provider' not in {record.provider_id for record in result.scan.providers}
    assert result.blocker == {
        "reason_code": "doctor_scan_busy",
        "owner": "Doctor campaign",
        "action": (
            "Wait for the active Doctor campaign to finish."
        ),
    }
