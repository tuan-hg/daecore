"""The immutable update request contract and its canonical evidence encoding."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from daecore import _atomic_file, paths
from daecore.runtime_contracts import SUPPORTED_ACCELERATOR_MODES

PROTOCOL_VERSION = 1

#: The operation an update runs as and the kind of its maintenance journal; recovery finds an update by both.
OPERATION = "daecore.internal.runtime.update"
JOURNAL_KIND = "runtime-update-v1"
REQUEST_KEYS = frozenset(
    {
        "schema",
        "id",
        "home",
        "home_id",
        "candidate",
        "candidate_sha256",
        "candidate_fingerprint",
        "candidate_version",
        "old_runtime",
        "predecessor_exe",
        "requested_mode",
        "requested_source",
        "explicit_accelerator",
        "restart_daemon",
        "new_update_state",
        "cwd",
    }
)


def encode(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def write_record(path: Path, value) -> None:
    if path.name == "state.json":
        value = {**value, "state_sha256": digest(value)}
    if not _atomic_file.atomic_write_bytes(path, encode(value)):
        raise RuntimeError(f"update evidence could not be published: {path.name}")


def _validate_shape(request) -> None:
    from daecore.relay_support.protocol import is_lower_hex

    if (
        not isinstance(request, dict)
        or set(request) != REQUEST_KEYS
        or type(request["schema"]) is not int
        or request["schema"] != PROTOCOL_VERSION
    ):
        raise RuntimeError("update request identity is invalid")
    if not is_lower_hex(request["id"], 32):
        raise RuntimeError("update journal identity is invalid")


def _validate_paths(request) -> None:
    from daecore.security.key_material import home_identity

    for name in ("home", "candidate", "old_runtime", "predecessor_exe", "cwd"):
        value = request[name]
        if value is None and name in {"old_runtime", "predecessor_exe"}:
            continue
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            raise RuntimeError(f"update path {name} is invalid")
    if request["old_runtime"] is None and request["predecessor_exe"] is None:
        raise RuntimeError("update predecessor runtime is missing")
    if Path(request["home"]).resolve() != paths.home().resolve():
        raise RuntimeError("update request belongs to another installation")
    if request["home_id"] is not None and request["home_id"] != home_identity():
        raise RuntimeError("update request home identity changed")


def _validate_candidate(request, *, executing: bool) -> Path:
    from daecore.daemon.identity import installed_payload_sha256, runtime_fingerprint_for_install
    from daecore.relay_support.protocol import is_lower_hex

    candidate = Path(request["candidate"]).resolve()
    if candidate.parent != (paths.home() / "runtime").resolve() or not candidate.name.startswith(
        "daecore-"
    ):
        raise RuntimeError("update candidate escapes the managed runtime directory")
    if executing and Path(sys.prefix).resolve() != candidate:
        raise RuntimeError("update continuation must execute in its exact candidate runtime")
    if (
        not is_lower_hex(request["candidate_sha256"], 64)
        or not is_lower_hex(request["candidate_fingerprint"], 32)
        or installed_payload_sha256(candidate) != request["candidate_sha256"]
        or runtime_fingerprint_for_install(candidate) != request["candidate_fingerprint"]
    ):
        raise RuntimeError("update candidate bytes changed; recovery remains fenced")
    return candidate


def _validate_options(request) -> None:
    for name in ("restart_daemon", "explicit_accelerator"):
        if type(request[name]) is not bool:
            raise RuntimeError(f"update option {name} is invalid")
    if request["requested_mode"] not in SUPPORTED_ACCELERATOR_MODES:
        raise RuntimeError("update accelerator mode is invalid")
    if request["requested_source"] not in ("auto", "explicit"):
        raise RuntimeError("update accelerator source is invalid")


def _validate_provenance(request, candidate: Path) -> None:
    from daecore.daemon.update import state as update_state
    from daecore.daemon.version_policy import same_public_version

    receipt = update_state.update_state_from_payload(request["new_update_state"])
    if (
        Path(receipt.runtime_target).resolve() != candidate
        or not isinstance(request["candidate_version"], str)
        or not same_public_version(receipt.installed_version, request["candidate_version"])
    ):
        raise RuntimeError("update provenance does not match the candidate")


def validate_request(request, *, executing: bool = False) -> None:
    """Apply one ordered contract at publication and every active-request read."""
    _validate_shape(request)
    _validate_paths(request)
    candidate = _validate_candidate(request, executing=executing)
    _validate_options(request)
    _validate_provenance(request, candidate)
