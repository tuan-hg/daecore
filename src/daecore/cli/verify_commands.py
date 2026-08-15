"""Operator verification over the encrypted assurance ledger."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from daecore import term
from daecore.assurance.access import (
    AssuranceAuthorityError,
    open_assurance_authority,
)
from daecore.assurance.integrity.breach import BreachWatcher
from daecore.assurance.integrity.transparency import (
    LEDGER_SEGMENT_ID,
    build_inclusion_proof,
    canonical_checkpoint_digest,
    derive_signing_seed,
    export_anchor_to_file,
    load_anchor_from_file,
    public_key_hex_for_seed,
    verify_checkpoint_signature,
    verify_checkpoint_signature_with_public_key,
    verify_inclusion_proof,
)
from daecore.assurance.ledger import LedgerIntegrityError
from daecore.cli import data, exit_codes


def _resolve_home(args) -> Path:
    if getattr(args, "home", None):
        return Path(args.home).expanduser()
    from daecore.paths import home

    return home()


def _persist_integrity_breach(home: Path) -> None:
    BreachWatcher(home).record_integrity_failure("assurance_integrity_failed")


def cmd_verify_chain(args) -> int:
    """Verify the ledger chain, projections, checkpoints, and breach state."""
    home = _resolve_home(args)
    if not (home / "meta.enc").is_file():
        _emit(
            args,
            {
                "ok": True,
                "events_checked": 0,
                "detail": "no assurance ledger is present",
            },
        )
        return exit_codes.OK
    try:
        with open_assurance_authority(home_dir=home) as authority:
            head = authority.ledger.verify_integrity()
            projection_digest = authority.ledger.verify_projection_consistency()
            authority.ledger.verify_chain_checkpoints()
            breach = BreachWatcher(home).current_state()
            payload = {
                "ok": not breach.active,
                "events_checked": head.sequence,
                "ledger_head": head.event_hash,
                "projection_digest": projection_digest,
                "chain_checkpoints_verified": True,
                "breach_active": breach.active,
            }
    except LedgerIntegrityError:
        _persist_integrity_breach(home)
        payload = {
            "ok": False,
            "events_checked": 0,
            "detail": "assurance ledger integrity verification failed",
            "breach_active": True,
        }
    except AssuranceAuthorityError as exc:
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    _emit(args, payload)
    return exit_codes.OK if payload["ok"] else exit_codes.FAILED


def cmd_verify_inclusion(args) -> int:
    """Prove that one assurance event is covered by a signed checkpoint."""
    event_id = getattr(args, "event_id", None)
    if not event_id:
        _emit_error(args, "--event-id is required for verify inclusion")
        return exit_codes.USAGE
    home = _resolve_home(args)
    try:
        with open_assurance_authority(home_dir=home) as authority:
            authority.ledger.verify_integrity()
            events = authority.ledger.events()
            merkle_row = authority.meta_store.read_merkle_root(LEDGER_SEGMENT_ID)
            checkpoint = authority.meta_store.latest_checkpoint()
            if merkle_row is None or checkpoint is None:
                _emit_error(args, "no signed assurance checkpoint is available")
                return exit_codes.FAILED

            row_count = int(merkle_row["row_count"])
            if row_count <= 0 or row_count > len(events):
                _emit_error(args, "the stored checkpoint has an invalid event boundary")
                return exit_codes.FAILED
            covered = events[:row_count]
            target_index = next(
                (index for index, event in enumerate(covered) if event.event_id == event_id),
                None,
            )
            if target_index is None:
                _emit_error(args, "the event is not covered by the latest signed checkpoint")
                return exit_codes.FAILED

            proof = build_inclusion_proof(
                [event.event_hash for event in covered],
                target_index,
            )
            proof_ok = verify_inclusion_proof(proof)
            stored_root_ok = proof.expected_root == merkle_row["merkle_root"]
            checkpoint_root_ok = (
                checkpoint.get("segment_hashes", {}).get(LEDGER_SEGMENT_ID)
                == proof.expected_root
            )
            seed = derive_signing_seed(bytes(authority.key_verdict.key))
            signature_ok = verify_checkpoint_signature(
                signing_seed=seed,
                checkpoint=checkpoint,
            )
            offline_anchor_ok: bool | None = None
            if getattr(args, "against", None):
                anchored_checkpoint, public_key = _load_offline_anchor(args.against)
                offline_anchor_ok = bool(
                    verify_checkpoint_signature_with_public_key(
                        public_key_hex=public_key,
                        checkpoint=anchored_checkpoint,
                    )
                    and anchored_checkpoint.get("segment_hashes", {}).get(
                        LEDGER_SEGMENT_ID
                    )
                    == proof.expected_root
                )
            ok = all((proof_ok, stored_root_ok, checkpoint_root_ok, signature_ok))
            if offline_anchor_ok is not None:
                ok = ok and offline_anchor_ok
            payload = {
                "ok": ok,
                "event_id": event_id,
                "event_sequence": covered[target_index].sequence,
                "checkpoint_id": checkpoint["checkpoint_id"],
                "events_covered": row_count,
                "proof_self_consistent": proof_ok,
                "stored_root_match": stored_root_ok,
                "signed_root_match": checkpoint_root_ok,
                "checkpoint_signature_ok": signature_ok,
                "offline_anchor_ok": offline_anchor_ok,
                "merkle_root": proof.expected_root,
                "audit_path": [
                    {"sibling_hash": sibling, "sibling_on_right": on_right}
                    for sibling, on_right in proof.audit_path
                ],
            }
    except LedgerIntegrityError as exc:
        _persist_integrity_breach(home)
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    except (AssuranceAuthorityError, OSError, ValueError) as exc:
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    _emit(args, payload)
    return exit_codes.OK if payload["ok"] else exit_codes.FAILED


def cmd_verify_checkpoint(args) -> int:
    """Verify every signed assurance checkpoint and an optional offline copy."""
    home = _resolve_home(args)
    if not (home / "meta.enc").is_file():
        _emit(
            args,
            {
                "ok": True,
                "checkpoints_checked": 0,
                "detail": "no assurance ledger is present",
            },
        )
        return exit_codes.OK
    try:
        with open_assurance_authority(home_dir=home) as authority:
            authority.ledger.verify_integrity()
            seed = derive_signing_seed(bytes(authority.key_verdict.key))
            checkpoints = authority.meta_store.read_checkpoints()
            results: list[dict[str, Any]] = []
            expected_previous: str | None = None
            for checkpoint in checkpoints:
                signature_ok = verify_checkpoint_signature(
                    signing_seed=seed,
                    checkpoint=checkpoint,
                )
                link_ok = checkpoint.get("previous_checkpoint_hash") == expected_previous
                results.append({
                    "checkpoint_id": checkpoint["checkpoint_id"],
                    "timestamp": checkpoint["timestamp"],
                    "signature_ok": signature_ok,
                    "link_ok": link_ok,
                })
                expected_previous = canonical_checkpoint_digest(checkpoint)
            ok = all(
                item["signature_ok"] and item["link_ok"]
                for item in results
            )
            against_result: dict[str, Any] | None = None
            if getattr(args, "against", None):
                anchored, public_key = _load_offline_anchor(args.against)
                live = next(
                    (
                        checkpoint
                        for checkpoint in checkpoints
                        if checkpoint.get("checkpoint_id")
                        == anchored.get("checkpoint_id")
                    ),
                    None,
                )
                signature_ok = bool(
                    verify_checkpoint_signature_with_public_key(
                        public_key_hex=public_key,
                        checkpoint=anchored,
                    )
                )
                body_match = bool(
                    live is not None
                    and canonical_checkpoint_digest(live)
                    == canonical_checkpoint_digest(anchored)
                )
                against_result = {
                    "checkpoint_id": anchored.get("checkpoint_id"),
                    "signature_ok": signature_ok,
                    "present_in_live_log": live is not None,
                    "canonical_body_match": body_match,
                }
                ok = ok and signature_ok and body_match
            payload = {
                "ok": ok,
                "checkpoints_checked": len(checkpoints),
                "checkpoints": results,
                "against": against_result,
            }
    except LedgerIntegrityError as exc:
        _persist_integrity_breach(home)
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    except (AssuranceAuthorityError, OSError, ValueError) as exc:
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    _emit(args, payload)
    return exit_codes.OK if payload["ok"] else exit_codes.FAILED


def cmd_anchor_export(args) -> int:
    """Export the latest signed assurance checkpoint to operator media."""
    output = getattr(args, "output", None)
    if not output:
        _emit_error(args, "--output is required for verify anchor")
        return exit_codes.USAGE
    media = getattr(args, "to", None) or "file"
    if media not in {"file", "usb", "gpg"}:
        _emit_error(args, f"unsupported anchor medium: {media!r}")
        return exit_codes.USAGE
    try:
        with open_assurance_authority(home_dir=_resolve_home(args)) as authority:
            checkpoint = authority.meta_store.latest_checkpoint()
            if checkpoint is None:
                _emit_error(args, "no signed assurance checkpoint is available")
                return exit_codes.FAILED
            seed = derive_signing_seed(bytes(authority.key_verdict.key))
            public_key = public_key_hex_for_seed(seed)
            exported = export_anchor_to_file(
                checkpoint=checkpoint,
                public_key_hex=public_key,
                destination=output,
                media=media,
            )
            payload = {
                "ok": True,
                "checkpoint_id": checkpoint["checkpoint_id"],
                "media": exported.media,
                "destination": exported.destination,
                "exported_at": exported.exported_at,
                "public_key_hex": public_key,
            }
    except (AssuranceAuthorityError, OSError, ValueError) as exc:
        _emit_error(args, str(exc))
        return exit_codes.FAILED
    _emit(args, payload)
    return exit_codes.OK


def _emit(args, payload: dict[str, Any]) -> None:
    if (getattr(args, "format", None) or "markdown") == "json":
        data.emit_json(payload)
    else:
        data.emit(_render_markdown(payload))


def _load_offline_anchor(path: Path | str) -> tuple[dict[str, Any], str]:
    """Load the typed subset required to trust an offline anchor."""
    bundle = load_anchor_from_file(path)
    checkpoint = bundle.get("checkpoint")
    public_key = bundle.get("public_key_hex")
    if not isinstance(checkpoint, dict) or not isinstance(public_key, str):
        raise ValueError("offline anchor is malformed")
    required = {
        "checkpoint_id": str,
        "timestamp": str,
        "segment_hashes": dict,
        "signature": str,
    }
    if any(not isinstance(checkpoint.get(key), expected) for key, expected in required.items()):
        raise ValueError("offline anchor is malformed")
    previous = checkpoint.get("previous_checkpoint_hash")
    if previous is not None and not isinstance(previous, str):
        raise ValueError("offline anchor is malformed")
    if not public_key:
        raise ValueError("offline anchor is malformed")
    return checkpoint, public_key


def _emit_error(args, message: str) -> None:
    if (getattr(args, "format", None) or "markdown") == "json":
        data.emit_json({"ok": False, "error": message})
    else:
        term.step(
            "fail",
            "verification command refused",
            detail=message,
            stream=sys.stderr,
        )
        term.fix_hint("daecore verify --help", stream=sys.stderr)


def _human_title(payload: dict[str, Any]) -> str:
    if "media" in payload or "destination" in payload:
        return "Anchor export"
    if "event_id" in payload or "proof_self_consistent" in payload:
        return "Inclusion verification"
    if "checkpoints_checked" in payload:
        return "Checkpoint verification"
    return "Chain verification"


def _human_value(value: Any) -> str:
    if value is None:
        return "not set"
    if value is True:
        return "yes"
    if value is False:
        return "no"
    if value == [] or value == {}:
        return "none"
    if isinstance(value, list | dict):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _render_markdown(payload: dict[str, Any]) -> str:
    status = "passed" if payload.get("ok") else "attention required"
    lines = [f"# {_human_title(payload)}", "", f"- status: {status}"]
    for key, value in payload.items():
        if key != "ok":
            lines.append(f"- {key.replace('_', ' ')}: {_human_value(value)}")
    return "\n".join(lines)


__all__ = [
    "cmd_anchor_export",
    "cmd_verify_chain",
    "cmd_verify_checkpoint",
    "cmd_verify_inclusion",
]
