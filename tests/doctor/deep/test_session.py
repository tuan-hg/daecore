from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def test_absent_authority_is_partial_unsealed_and_non_provisioning(tmp_path) -> None:
    from daecore.doctor.deep.session import run_deep_doctor

    home = tmp_path / "absent-home"
    result = run_deep_doctor(
        home_dir=home,
        config_override=SimpleNamespace(
            repo_root=tmp_path,
            index_path=home / "index.db",
        ),
        show_progress=False,
    )

    assert result.scan.completeness.value == "partial"
    assert result.completed is True
    assert result.evidence_persisted is False
    assert result.verdict.value == "failed"
    assert not home.exists()
    assert all(
        record.reason_code in {
            "authority_absent",
            "membrane_proof_not_implemented",
        }
        for record in result.scan.providers
    )


def test_session_releases_both_observation_leases_at_runner_boundary(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.assurance.providers import ProviderRegistry
    from daecore.doctor.deep import session

    actions = []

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
        yield SimpleNamespace(
            key_verdict=SimpleNamespace(key=b"k" * 32, backend="test"),
            ledger=SimpleNamespace(),
            meta_store=SimpleNamespace(),
        )

    def acquire(path: Path):
        actions.append(("acquire", path.name))
        return Lock(path.name)

    class Runner:
        def __init__(self, *_args, before_repair, **_kwargs):
            self.before_repair = before_repair

        def run(self, **_kwargs):
            actions.append(("receipt", "sealed"))
            self.before_repair()
            actions.append(("repair", "considered"))
            return "deep-result"

    monkeypatch.setattr(session, "open_assurance_authority", authority)
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        acquire,
    )
    monkeypatch.setattr(
        session,
        "build_assurance_provider_set",
        lambda **_kwargs: SimpleNamespace(
            observations=ProviderRegistry(),
            deep=ProviderRegistry(),
        ),
    )
    monkeypatch.setattr(session, "DeepCampaignRunner", Runner)
    monkeypatch.setattr(
        session,
        "load_validated_intent_registry",
        lambda *_args: None,
    )

    result = session.run_deep_doctor(
        home_dir=tmp_path,
        config_override=SimpleNamespace(
            repo_root=tmp_path,
            index_path=tmp_path / "index.db",
        ),
        show_progress=False,
    )

    assert result == "deep-result"
    assert actions == [
        ("acquire", "doctor-deep.lock"),
        ("acquire", "assurance-repair-worker.lock"),
        ("receipt", "sealed"),
        ("release", "assurance-repair-worker.lock"),
        ("release", "doctor-deep.lock"),
        ("repair", "considered"),
    ]


def test_active_repair_returns_interrupted_and_releases_scan_lease(
    tmp_path,
    monkeypatch,
) -> None:
    from daecore.doctor.deep import session

    released = []

    class Lock:
        def release(self):
            released.append("scan")

    calls = 0

    def acquire(_path):
        nonlocal calls
        calls += 1
        return Lock() if calls == 1 else None

    @contextmanager
    def authority(**_kwargs):
        yield SimpleNamespace(
            key_verdict=SimpleNamespace(key=b"k" * 32, backend="test"),
            ledger=SimpleNamespace(),
            meta_store=SimpleNamespace(),
        )

    monkeypatch.setattr(session, "open_assurance_authority", authority)
    monkeypatch.setattr(
        "daecore.daemon.filelock.acquire_held_lock",
        acquire,
    )

    result = session.run_deep_doctor(
        home_dir=tmp_path,
        config_override=SimpleNamespace(
            repo_root=tmp_path,
            index_path=tmp_path / "index.db",
        ),
        show_progress=False,
    )

    assert result.scan.completeness.value == "interrupted"
    assert result.completed is False
    assert result.evidence_persisted is False
    assert released == ["scan"]
