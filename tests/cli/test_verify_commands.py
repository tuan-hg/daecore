"""CLI verification over the encrypted assurance ledger."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _args(home, **overrides):
    values = {
        "home": str(home),
        "format": "json",
        "against": None,
        "event_id": None,
        "output": None,
        "to": "file",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _patch_authority(monkeypatch, master_key: bytes) -> None:
    from daecore.assurance.access import open_assurance_authority
    from daecore.cli import verify_commands

    def opener(*, home_dir):
        return open_assurance_authority(
            home_dir=home_dir,
            key_resolver=lambda **_kwargs: SimpleNamespace(key=master_key),
        )

    monkeypatch.setattr(verify_commands, "open_assurance_authority", opener)


def _seed_ledger(home, master_key: bytes, *, checkpoint: bool = True):
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(home, master_key)
    try:
        ledger = store.assurance_ledger()
        events = tuple(
            ledger.append(
                AssuranceEventType.DECISION_COMMITTED,
                {"decision_kind": f"verify_{index}", "outcome": "accepted"},
                event_id=f"AE-verify-{index}",
                correlation_id="verify-suite",
            )
            for index in range(3)
        )
        signed = None
        if checkpoint:
            signed = write_signed_checkpoint(
                meta_store=store,
                ledger=ledger,
                signing_seed=derive_signing_seed(master_key),
                checkpoint_id="ckpt-verify-1",
            )
        return events, signed
    finally:
        store.close()


@pytest.mark.parametrize("command,field", [("chain", "events_checked"), ("checkpoint", "checkpoints_checked")])
def test_uninitialized_home_is_a_valid_zero_state(
    tmp_path,
    capsys,
    command: str,
    field: str,
) -> None:
    from daecore.cli import verify_commands

    handler = {
        "chain": verify_commands.cmd_verify_chain,
        "checkpoint": verify_commands.cmd_verify_checkpoint,
    }[command]
    assert handler(_args(tmp_path)) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload[field] == 0
    assert not (tmp_path / "meta.enc").exists()


def test_chain_verifies_ledger_projections_and_checkpoints(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.cli import verify_commands

    master_key = b"v" * 32
    events, _checkpoint = _seed_ledger(tmp_path, master_key)
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_chain(_args(tmp_path)) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["events_checked"] == len(events)
    assert payload["chain_checkpoints_verified"] is True
    assert payload["breach_active"] is False
    assert len(payload["ledger_head"]) == 64
    assert len(payload["projection_digest"]) == 64


def test_chain_tamper_fails_and_persists_the_recall_gate(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.breach import BreachKind, BreachWatcher
    from daecore.cli import verify_commands
    from daecore.storage.meta_store import open_meta_store

    master_key = b"w" * 32
    _seed_ledger(tmp_path, master_key)
    store = open_meta_store(tmp_path, master_key)
    try:
        connection = store._connection()
        connection.execute(
            "UPDATE assurance_ledger SET payload=? WHERE sequence=2",
            ('{"decision_kind":"tampered","outcome":"accepted"}',),
        )
        connection.commit()
    finally:
        store.close()
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_chain(_args(tmp_path)) == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "ok": False,
        "events_checked": 0,
        "detail": "assurance ledger integrity verification failed",
        "breach_active": True,
    }
    breach = BreachWatcher(tmp_path).current_state()
    assert breach.active is True
    assert breach.kind == BreachKind.LEDGER_INTEGRITY


@pytest.mark.parametrize("command", ["inclusion", "checkpoint"])
def test_other_ledger_verifiers_persist_the_same_recall_gate(
    tmp_path,
    monkeypatch,
    capsys,
    command: str,
) -> None:
    from daecore.assurance.integrity.breach import BreachKind, BreachWatcher
    from daecore.cli import verify_commands
    from daecore.storage.meta_store import open_meta_store

    master_key = b"g" * 32
    events, _checkpoint = _seed_ledger(tmp_path, master_key)
    store = open_meta_store(tmp_path, master_key)
    try:
        connection = store._connection()
        connection.execute(
            "UPDATE assurance_ledger SET payload=? WHERE sequence=2",
            ('{"decision_kind":"tampered","outcome":"accepted"}',),
        )
        connection.commit()
    finally:
        store.close()
    _patch_authority(monkeypatch, master_key)

    if command == "inclusion":
        code = verify_commands.cmd_verify_inclusion(
            _args(tmp_path, event_id=events[0].event_id)
        )
    else:
        code = verify_commands.cmd_verify_checkpoint(_args(tmp_path))

    assert code == exit_codes.FAILED
    capsys.readouterr()
    breach = BreachWatcher(tmp_path).current_state()
    assert breach.active is True
    assert breach.kind == BreachKind.LEDGER_INTEGRITY


def test_active_breach_makes_an_otherwise_valid_chain_fail(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.breach import BreachWatcher
    from daecore.cli import verify_commands

    master_key = b"x" * 32
    _seed_ledger(tmp_path, master_key)
    BreachWatcher(tmp_path).record_integrity_failure("operator_review_required")
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_chain(_args(tmp_path)) == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().out)
    assert payload["breach_active"] is True


def test_inclusion_requires_an_event_id(tmp_path, capsys) -> None:
    from daecore.cli import verify_commands

    assert verify_commands.cmd_verify_inclusion(_args(tmp_path)) == exit_codes.USAGE
    assert "--event-id is required" in json.loads(capsys.readouterr().out)["error"]


def test_inclusion_proves_a_covered_event(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.cli import verify_commands

    master_key = b"i" * 32
    events, checkpoint = _seed_ledger(tmp_path, master_key)
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_inclusion(
        _args(tmp_path, event_id=events[1].event_id)
    ) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["event_id"] == events[1].event_id
    assert payload["event_sequence"] == events[1].sequence
    assert payload["checkpoint_id"] == checkpoint["checkpoint_id"]
    assert payload["proof_self_consistent"] is True
    assert payload["stored_root_match"] is True
    assert payload["signed_root_match"] is True
    assert payload["checkpoint_signature_ok"] is True


def test_inclusion_refuses_an_event_added_after_the_checkpoint(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.cli import verify_commands
    from daecore.storage.meta_store import open_meta_store

    master_key = b"j" * 32
    _seed_ledger(tmp_path, master_key)
    store = open_meta_store(tmp_path, master_key)
    try:
        event = store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "after_checkpoint", "outcome": "accepted"},
            event_id="AE-after-checkpoint",
            correlation_id="verify-suite",
        )
    finally:
        store.close()
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_inclusion(
        _args(tmp_path, event_id=event.event_id)
    ) == exit_codes.FAILED
    assert "not covered" in json.loads(capsys.readouterr().out)["error"]


def test_inclusion_checks_an_offline_anchor_with_its_exported_public_key(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        export_anchor_to_file,
        public_key_hex_for_seed,
    )
    from daecore.cli import verify_commands

    master_key = b"a" * 32
    events, checkpoint = _seed_ledger(tmp_path, master_key)
    seed = derive_signing_seed(master_key)
    anchor = tmp_path / "offline-anchor.json"
    export_anchor_to_file(
        checkpoint=checkpoint,
        public_key_hex=public_key_hex_for_seed(seed),
        destination=anchor,
    )
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_inclusion(
        _args(tmp_path, event_id=events[0].event_id, against=str(anchor))
    ) == exit_codes.OK
    assert json.loads(capsys.readouterr().out)["offline_anchor_ok"] is True


def test_checkpoint_verifies_signatures_and_hash_links(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.transparency import (
        canonical_checkpoint_digest,
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.cli import verify_commands
    from daecore.storage.meta_store import open_meta_store

    master_key = b"p" * 32
    _events, first = _seed_ledger(tmp_path, master_key)
    store = open_meta_store(tmp_path, master_key)
    try:
        second = write_signed_checkpoint(
            meta_store=store,
            ledger=store.assurance_ledger(),
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-verify-2",
            previous_checkpoint_hash=canonical_checkpoint_digest(first),
        )
    finally:
        store.close()
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_checkpoint(_args(tmp_path)) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["checkpoints_checked"] == 2
    assert all(item["signature_ok"] for item in payload["checkpoints"])
    assert all(item["link_ok"] for item in payload["checkpoints"])
    assert payload["checkpoints"][-1]["checkpoint_id"] == second["checkpoint_id"]


def test_checkpoint_rejects_a_validly_signed_but_mislinked_sequence(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.cli import verify_commands
    from daecore.storage.meta_store import open_meta_store

    master_key = b"q" * 32
    _seed_ledger(tmp_path, master_key)
    store = open_meta_store(tmp_path, master_key)
    try:
        write_signed_checkpoint(
            meta_store=store,
            ledger=store.assurance_ledger(),
            signing_seed=derive_signing_seed(master_key),
            checkpoint_id="ckpt-mislinked",
            previous_checkpoint_hash="f" * 64,
        )
    finally:
        store.close()
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_checkpoint(_args(tmp_path)) == exit_codes.FAILED
    payload = json.loads(capsys.readouterr().out)
    assert payload["checkpoints"][-1]["signature_ok"] is True
    assert payload["checkpoints"][-1]["link_ok"] is False


def test_checkpoint_against_offline_anchor_requires_exact_canonical_body(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        export_anchor_to_file,
        public_key_hex_for_seed,
    )
    from daecore.cli import verify_commands

    master_key = b"r" * 32
    _events, checkpoint = _seed_ledger(tmp_path, master_key)
    anchor = tmp_path / "anchor.json"
    seed = derive_signing_seed(master_key)
    export_anchor_to_file(
        checkpoint=checkpoint,
        public_key_hex=public_key_hex_for_seed(seed),
        destination=anchor,
    )
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_checkpoint(
        _args(tmp_path, against=str(anchor))
    ) == exit_codes.OK
    assert json.loads(capsys.readouterr().out)["against"] == {
        "checkpoint_id": checkpoint["checkpoint_id"],
        "signature_ok": True,
        "present_in_live_log": True,
        "canonical_body_match": True,
    }


@pytest.mark.parametrize(
    "payload",
    [[], {}, {"checkpoint": []}, {"checkpoint": {}, "public_key_hex": 4}],
)
def test_malformed_offline_anchor_is_a_designed_failure(
    tmp_path,
    monkeypatch,
    capsys,
    payload,
) -> None:
    from daecore.cli import verify_commands

    master_key = b"z" * 32
    _seed_ledger(tmp_path, master_key)
    anchor = tmp_path / "malformed.json"
    anchor.write_text(json.dumps(payload), encoding="utf-8")
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_verify_checkpoint(
        _args(tmp_path, against=str(anchor))
    ) == exit_codes.FAILED
    assert "anchor" in json.loads(capsys.readouterr().out)["error"].lower()


def test_anchor_export_writes_the_latest_signed_checkpoint(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    from daecore.cli import verify_commands

    master_key = b"e" * 32
    _events, checkpoint = _seed_ledger(tmp_path, master_key)
    destination = tmp_path / "export" / "anchor.json"
    _patch_authority(monkeypatch, master_key)

    assert verify_commands.cmd_anchor_export(
        _args(tmp_path, output=str(destination))
    ) == exit_codes.OK
    emitted = json.loads(capsys.readouterr().out)
    bundle = json.loads(destination.read_text(encoding="utf-8"))
    assert emitted["checkpoint_id"] == checkpoint["checkpoint_id"]
    assert bundle["checkpoint"]["checkpoint_id"] == checkpoint["checkpoint_id"]
    assert len(bundle["public_key_hex"]) == 64


def test_anchor_export_validates_required_arguments(tmp_path, capsys) -> None:
    from daecore.cli import verify_commands

    assert verify_commands.cmd_anchor_export(_args(tmp_path)) == exit_codes.USAGE
    assert "--output is required" in json.loads(capsys.readouterr().out)["error"]

    assert verify_commands.cmd_anchor_export(
        _args(tmp_path, output="anchor.json", to="cloud")
    ) == exit_codes.USAGE
    assert "unsupported anchor medium" in json.loads(capsys.readouterr().out)["error"]
