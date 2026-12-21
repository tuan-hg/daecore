"""Persisted execution-profile state and its fail-safe interpretation.

One content-free JSON record under the Daecore home is the authority for
which profile is active, what the operator requested, what is pending, and
what is suspect. It is written atomically and read with an exact-key
contract: a malformed record never silently degrades into "whatever provider
happens to import" — serving paths fall to the CPU floor with the corruption
and its repair command visible, while repair paths read strictly and rewrite.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import exception_text, paths
from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.inference.profile.contracts import (
    PROFILE_STATE_DIAGNOSIS,
    PROFILE_STATE_REPAIR,
    ExecutionProfile,
    ModelRole,
    ProfileStateError,
    RolePlacement,
)
from daecore.inference.profile.registry import (
    FLOOR_PROFILE,
    SUPPORTED_MODES,
    get_profile,
)
from daecore.runtime_contracts import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    WEBGPU_PROVIDER,
    runtime_install_plan,
    runtime_modes,
)
from daecore.time_utils import utc_now

STATE_FILENAME = "execution-profile.json"
_STATE_SCHEMA = 2

_REQUIRED_KEYS = frozenset({
    "schema",
    "requested_mode",
    "requested_source",
    "active_profile",
    "active_runtime",
    "roles",
    "embedding_compatibility",
    "selection_reason",
    "verification",
    "acceleration_unfinished",
    "pending",
    "suspect",
    "updated_at",
})

_RUNTIME_KEYS = frozenset({"mode", "distribution", "onnx_runtime_version", "runtime_target"})
_VERIFICATION_KEYS = frozenset({"verified_at", "result", "detail"})
_UNFINISHED_KEYS = frozenset({"profile", "reason", "repair", "recorded_at"})
_PENDING_KEYS = frozenset({
    "profile",
    "runtime_target",
    "reason",
    "embedding_compatibility",
    "requested_mode",
    "requested_source",
    "selection_reason",
    "onnx_runtime_version",
    "recorded_at",
    "served_generation",
})
# ``suspect`` maps each degraded scope to its marker: one entry per model
# role plus the whole-profile token, so two concurrently degraded roles never
# overwrite each other and one role's recovery never erases the other's.
_SUSPECT_ENTRY_KEYS = frozenset({"reason", "recorded_at"})
_SUSPECT_TOKENS = frozenset(
    {role.value for role in ModelRole} | {"profile"}
)

_SOURCES = ("auto", "explicit")


def distribution_for_mode(mode: str) -> str:
    """The ONNX Runtime distribution whose overlay realizes ``mode``."""
    return runtime_install_plan(mode).distribution


def _utc_now() -> str:
    return utc_now().isoformat()


@dataclass(frozen=True)
class ProfileRecord:
    """A validated persisted record, kept as plain data for rendering."""

    requested_mode: str
    requested_source: str
    active_profile: str
    active_runtime: dict
    roles: dict
    embedding_compatibility: str
    selection_reason: str
    verification: dict
    acceleration_unfinished: dict | None
    pending: dict | None
    suspect: dict | None
    updated_at: str

    @property
    def mode(self) -> str:
        """The recorded runtime choice, independent of this release's models."""
        return self.active_runtime["mode"]

    def payload(self) -> dict:
        return {
            "schema": _STATE_SCHEMA,
            "requested_mode": self.requested_mode,
            "requested_source": self.requested_source,
            "active_profile": self.active_profile,
            "active_runtime": dict(self.active_runtime),
            "roles": {role: dict(entry) for role, entry in self.roles.items()},
            "embedding_compatibility": self.embedding_compatibility,
            "selection_reason": self.selection_reason,
            "verification": dict(self.verification),
            "acceleration_unfinished": (
                dict(self.acceleration_unfinished)
                if self.acceleration_unfinished is not None
                else None
            ),
            "pending": dict(self.pending) if self.pending is not None else None,
            "suspect": (
                {token: dict(marker) for token, marker in self.suspect.items()}
                if self.suspect is not None
                else None
            ),
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class StateView:
    """Outcome of a fail-safe read: configured, unconfigured, or corrupt."""

    kind: str  # 'configured' | 'unconfigured' | 'corrupt'
    record: ProfileRecord | None
    detail: str | None


@dataclass(frozen=True)
class ActiveProfile:
    """The profile serving paths must use, plus how it was established.

    ``provenance`` is ``record`` for a healthy persisted record; the CPU
    floor is served with provenance ``unconfigured`` (no record yet — install
    owns writing one) or ``corrupt`` (including an unregistered profile).
    Only ``record`` provenance reflects operator-established
    state; every floor provenance carries the repair command.
    """

    profile: ExecutionProfile
    provenance: str
    record: ProfileRecord | None
    detail: str | None

    @property
    def repair(self) -> str | None:
        if self.provenance == "record":
            return None
        return PROFILE_STATE_DIAGNOSIS if self.provenance == "corrupt" else PROFILE_STATE_REPAIR

    @property
    def suspect(self) -> dict[str, dict[str, str]] | None:
        """The recorded degradation markers by scope, or None when nothing is suspect."""
        markers = (self.record.suspect or {}) if self.record is not None else {}
        return {scope: dict(marker) for scope, marker in markers.items()} or None


def state_path(home: Path | None = None) -> Path:
    return (home if home is not None else paths.home()) / STATE_FILENAME


def _check_keys(payload: dict, required: frozenset, label: str) -> None:
    found = set(payload)
    if found != required:
        missing = sorted(required - found)
        unknown = sorted(found - required)
        parts = []
        if missing:
            parts.append(f"missing keys: {', '.join(missing)}")
        if unknown:
            parts.append(f"unknown keys: {', '.join(unknown)}")
        raise ValueError(f"{label} has {'; '.join(parts)}")


def _validate(payload: object) -> ProfileRecord:
    if not isinstance(payload, dict):
        raise ValueError("state is not a JSON object")
    _check_keys(payload, _REQUIRED_KEYS, "state")
    if payload["schema"] != _STATE_SCHEMA:
        raise ValueError(f"unsupported schema: {payload['schema']!r}")
    if payload["requested_mode"] not in SUPPORTED_MODES:
        raise ValueError(f"invalid requested_mode: {payload['requested_mode']!r}")
    if payload["requested_source"] not in _SOURCES:
        raise ValueError(f"invalid requested_source: {payload['requested_source']!r}")
    if not isinstance(payload["active_profile"], str) or not payload["active_profile"]:
        raise ValueError("active_profile must be a non-empty string")
    runtime = payload["active_runtime"]
    if not isinstance(runtime, dict):
        raise ValueError("active_runtime must be an object")
    _check_keys(runtime, _RUNTIME_KEYS, "active_runtime")
    if runtime['mode'] not in runtime_modes():
        raise ValueError("active_runtime mode is invalid")
    if runtime['distribution'] != distribution_for_mode(runtime['mode']):
        raise ValueError("active_runtime distribution does not match its mode")
    roles = payload["roles"]
    expected_roles = {role.value for role in ModelRole}
    if not isinstance(roles, dict) or set(roles) != expected_roles:
        raise ValueError("roles must cover exactly the registered model placements")
    for role, entry in roles.items():
        if not isinstance(entry, dict) or set(entry) != {"provider", "realization"}:
            raise ValueError(f"roles[{role}] must carry provider and realization")
        provider, realization = entry["provider"], entry["realization"]
        if provider is None:
            # Only a record from the release whose CPU profile served no
            # reranker (cpu.r3) leaves a role unserved; update reads it to keep
            # the operator's choice. No registered profile matches it, so it can
            # never pass the registered-profile check below. It can go once no
            # supported update baseline writes such a record.
            if role != ModelRole.RERANKING.value or realization is not None:
                raise ValueError(f"roles[{role}] cannot be unserved")
        elif (
            provider not in (CPU_PROVIDER, CUDA_PROVIDER, WEBGPU_PROVIDER)
            or not isinstance(realization, str) or not realization
        ):
            raise ValueError(f"roles[{role}] has an invalid provider or realization")
    # Reading update metadata does not register the models of another release.
    # Exact current placements are checked here when known and again at the
    # serving boundary; an unknown identity can only be updated or restored.
    registered = get_profile(payload["active_profile"])
    if registered is not None:
        if roles != roles_payload(registered):
            raise ValueError("roles do not match the registered active profile")
        if payload["embedding_compatibility"] != registered.embedding_compatibility.contract_id:
            raise ValueError("embedding_compatibility does not match the registered active profile")
        if runtime.get("distribution") != distribution_for_mode(registered.mode):
            raise ValueError("active_runtime distribution does not match the active profile")
        if runtime['mode'] != registered.mode:
            raise ValueError("active_runtime mode does not match the active profile")
    if not isinstance(runtime.get("onnx_runtime_version"), str) or not runtime.get(
        "onnx_runtime_version"
    ):
        raise ValueError("active_runtime onnx_runtime_version must be non-empty")
    if runtime.get("runtime_target") is not None and not isinstance(
        runtime.get("runtime_target"), str
    ):
        raise ValueError("active_runtime runtime_target must be null or a string")
    if runtime.get("runtime_target") == "":
        raise ValueError("active_runtime runtime_target cannot be empty")
    verification = payload["verification"]
    if not isinstance(verification, dict):
        raise ValueError("verification must be an object")
    _check_keys(verification, _VERIFICATION_KEYS, "verification")
    if verification.get("result") not in {"pass", "unfinished"}:
        raise ValueError("verification result is invalid")
    if not all(
        isinstance(verification.get(key), str) and verification.get(key)
        for key in ("verified_at", "detail")
    ):
        raise ValueError("verification timestamps and detail must be non-empty")
    if not isinstance(payload["selection_reason"], str) or not payload[
        "selection_reason"
    ]:
        raise ValueError("selection_reason must be non-empty")
    if not isinstance(payload["updated_at"], str) or not payload["updated_at"]:
        raise ValueError("updated_at must be non-empty")
    for key, keys in (
        ("acceleration_unfinished", _UNFINISHED_KEYS),
        ("pending", _PENDING_KEYS),
    ):
        value = payload[key]
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{key} must be null or an object")
        _check_keys(value, keys, key)
        if key == "acceleration_unfinished":
            if not all(
                isinstance(value.get(field), str) and value.get(field)
                for field in _UNFINISHED_KEYS
            ):
                raise ValueError("acceleration_unfinished fields must be non-empty")
        if key == "pending":
            pending_profile = get_profile(str(value.get("profile") or ""))
            if not isinstance(value.get("runtime_target"), str) or not value.get(
                "runtime_target"
            ):
                raise ValueError("pending runtime_target must be non-empty")
            if (
                pending_profile is not None
                and value.get("embedding_compatibility")
                != pending_profile.embedding_compatibility.contract_id
            ):
                raise ValueError(
                    "pending embedding_compatibility does not match its profile"
                )
            if value.get("requested_mode") not in SUPPORTED_MODES:
                raise ValueError("pending requested_mode is invalid")
            if value.get("requested_source") not in _SOURCES:
                raise ValueError("pending requested_source is invalid")
            if not all(
                isinstance(value.get(field), str) and value.get(field)
                for field in ("profile", "embedding_compatibility", "reason", "selection_reason", "recorded_at")
            ):
                raise ValueError("pending descriptive fields must be non-empty")
            if not isinstance(value.get("onnx_runtime_version"), str) or not value.get(
                "onnx_runtime_version"
            ):
                raise ValueError("pending onnx_runtime_version must be non-empty")
            served_generation = value.get("served_generation")
            if served_generation is not None and (
                isinstance(served_generation, bool)
                or not isinstance(served_generation, int)
                or served_generation <= 0
            ):
                raise ValueError("pending served_generation must be positive or null")
    suspect = payload["suspect"]
    if suspect is not None:
        if not isinstance(suspect, dict) or not suspect:
            raise ValueError("suspect must be null or a non-empty object")
        for token, marker in suspect.items():
            if token not in _SUSPECT_TOKENS:
                raise ValueError(f"suspect names an unknown scope: {token!r}")
            if not isinstance(marker, dict):
                raise ValueError(f"suspect[{token}] must be an object")
            _check_keys(marker, _SUSPECT_ENTRY_KEYS, f"suspect[{token}]")
            if not all(
                isinstance(marker.get(field), str) and marker.get(field)
                for field in _SUSPECT_ENTRY_KEYS
            ):
                raise ValueError(f"suspect[{token}] fields must be non-empty")
    expected_verification = (
        "unfinished" if payload["acceleration_unfinished"] is not None else "pass"
    )
    if verification.get("result") != expected_verification:
        raise ValueError(
            "verification result does not match acceleration_unfinished"
        )
    if not isinstance(payload["embedding_compatibility"], str) or not payload["embedding_compatibility"]:
        raise ValueError("embedding_compatibility must be a non-empty string")
    return ProfileRecord(
        requested_mode=payload["requested_mode"],
        requested_source=payload["requested_source"],
        active_profile=payload["active_profile"],
        active_runtime=dict(runtime),
        roles={role: dict(entry) for role, entry in roles.items()},
        embedding_compatibility=payload["embedding_compatibility"],
        selection_reason=str(payload["selection_reason"]),
        verification=dict(verification),
        acceleration_unfinished=(
            dict(payload["acceleration_unfinished"])
            if payload["acceleration_unfinished"] is not None
            else None
        ),
        pending=dict(payload["pending"]) if payload["pending"] is not None else None,
        suspect=(
            {token: dict(marker) for token, marker in suspect.items()}
            if suspect is not None
            else None
        ),
        updated_at=str(payload["updated_at"]),
    )


# Fail-safe read memo: placement lookups run on serving paths, so each read
# costs one stat; the parse re-runs only when the file identity changes.
_cache_lock = threading.Lock()
_cache: dict[
    Path,
    tuple[tuple[int, int, int, int, int] | None, StateView],
] = {}


def _stat_signature(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def invalidate_cache() -> None:
    with _cache_lock:
        _cache.clear()


def load_state(home: Path | None = None) -> StateView:
    """Fail-safe read: never raises for absent or malformed state."""
    path = state_path(home)
    try:
        signature = _stat_signature(path)
    except OSError as exc:
        return StateView(
            kind="corrupt",
            record=None,
            detail=exception_text.reason(exc),
        )
    with _cache_lock:
        cached = _cache.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
    if signature is None:
        view = StateView(kind="unconfigured", record=None, detail=None)
    else:
        try:
            record = _validate(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            view = StateView(
                kind="corrupt",
                record=None,
                detail=exception_text.reason(exc),
            )
        else:
            view = StateView(kind="configured", record=record, detail=None)
    with _cache_lock:
        _cache[path] = (signature, view)
    return view


def load_state_strict(home: Path | None = None) -> ProfileRecord | None:
    """Strict read for repair owners: ``None`` when absent, raises on corrupt."""
    view = load_state(home)
    if view.kind == "corrupt":
        raise ProfileStateError(
            f"execution-profile state is unreadable ({view.detail})",
            PROFILE_STATE_DIAGNOSIS,
        )
    return view.record


def active_profile(home: Path | None = None) -> ActiveProfile:
    """The profile authority every serving path asks.

    A healthy record answers with its registered profile. Every failure mode
    answers with the CPU floor plus an explicit provenance — never by
    probing what the current process could import.
    """
    view = load_state(home)
    if view.kind == "unconfigured":
        return ActiveProfile(
            profile=FLOOR_PROFILE,
            provenance="unconfigured",
            record=None,
            detail="no execution-profile record; install writes one",
        )
    if view.kind == "corrupt":
        return ActiveProfile(
            profile=FLOOR_PROFILE,
            provenance="corrupt",
            record=None,
            detail=view.detail,
        )
    record = view.record
    assert record is not None
    pending = record.pending
    if pending is not None and _running_inside(pending.get("runtime_target")):
        # Only the staged candidate runtime realizes the pending profile —
        # that is how a rebuild "through the candidate" resolves the correct
        # placements while every other process keeps the authoritative old
        # pair. No environment variable or flag can select this.
        pending_profile = get_profile(str(pending.get("profile") or ""))
        if pending_profile is not None:
            return ActiveProfile(
                profile=pending_profile,
                provenance="pending-candidate",
                record=record,
                detail="this process runs inside the staged runtime; serving its pending profile",
            )
        unknown = pending["profile"]
    else:
        unknown = record.active_profile
    profile = get_profile(unknown)
    if profile is None:
        return ActiveProfile(
            profile=FLOOR_PROFILE,
            provenance="corrupt",
            record=record,
            detail=f"profile {unknown!r} is not served by this release; run `daecore update`",
        )
    return ActiveProfile(
        profile=profile, provenance="record", record=record, detail=None,
    )


def _running_inside(runtime_target: object) -> bool:
    """Whether this interpreter lives inside ``runtime_target``'s directory."""
    import sys

    if not runtime_target:
        return False
    try:
        target = Path(str(runtime_target)).resolve()
        prefix = Path(sys.prefix).resolve()
    except OSError:
        return False
    return prefix == target or target in prefix.parents


def placement(role: ModelRole, home: Path | None = None) -> RolePlacement:
    return active_profile(home).profile.placement(role)


def roles_payload(profile: ExecutionProfile) -> dict:
    """The per-role realization snapshot an activation records."""
    return {
        entry.role.value: {
            "provider": entry.provider,
            "realization": entry.realization,
        }
        for entry in profile.placements
    }


def _encode(record: ProfileRecord) -> bytes:
    return json.dumps(
        record.payload(), ensure_ascii=False, indent=2, sort_keys=True,
    ).encode("utf-8")


def _write(path: Path, record: ProfileRecord) -> ProfileRecord:
    record = _validate(record.payload())
    payload = _encode(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_write_bytes(path, payload):
        raise ProfileStateError(
            f"could not write execution-profile state at {path}",
            PROFILE_STATE_REPAIR,
        )
    invalidate_cache()
    return record


@contextlib.contextmanager
def _locked(path: Path):
    """Cross-process mutation lock with a short bounded acquisition retry.

    Acquisition failures retry; exceptions from the guarded body propagate
    untouched (the ExitStack separates the two, which a plain try around a
    ``with`` body would not).
    """
    lock_path = path.with_name(path.name + ".lock")
    delays = (0.05, 0.1, 0.2)
    stack = contextlib.ExitStack()
    for attempt in range(len(delays) + 1):
        try:
            stack.enter_context(acquire_exclusive(
                lock_path,
                contention_message=(
                    "another process is updating the execution-profile state"
                ),
            ))
            break
        except LockHeldError:
            if attempt >= len(delays):
                raise
            time.sleep(delays[attempt])
    with stack:
        yield


def record_from_payload(payload: object) -> ProfileRecord:
    """Validate a full state payload (journal round-trips) into a record."""
    return _validate(payload)


def build_activation_record(
    *,
    requested_mode: str,
    requested_source: str,
    profile: ExecutionProfile,
    runtime_target: str | None,
    onnx_runtime_version: str,
    selection_reason: str,
    verification_detail: str,
    acceleration_unfinished: dict | None = None,
) -> ProfileRecord:
    """Construct (without writing) the record one verified activation persists.

    ``acceleration_unfinished`` carries the resolved target that could not be
    completed, its failure reason, and the one exact repair command; passing
    it with the floor profile is how a failed accelerated setup stays a
    visible, resumable outcome instead of a false success.
    """
    if requested_mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported accelerator mode: {requested_mode}")
    if requested_source not in _SOURCES:
        raise ValueError(f"unsupported request source: {requested_source}")
    if get_profile(profile.profile_id) != profile:
        raise ValueError("activation must use a current release profile")
    if acceleration_unfinished is not None:
        _check_keys(
            acceleration_unfinished, _UNFINISHED_KEYS, "acceleration_unfinished",
        )
    now = _utc_now()
    return ProfileRecord(
        requested_mode=requested_mode,
        requested_source=requested_source,
        active_profile=profile.profile_id,
        active_runtime={
            "mode": profile.mode,
            "distribution": distribution_for_mode(profile.mode),
            "onnx_runtime_version": onnx_runtime_version,
            "runtime_target": runtime_target,
        },
        roles=roles_payload(profile),
        embedding_compatibility=profile.embedding_compatibility.contract_id,
        selection_reason=selection_reason,
        verification={
            "verified_at": now,
            "result": "unfinished" if acceleration_unfinished else "pass",
            "detail": verification_detail,
        },
        acceleration_unfinished=acceleration_unfinished,
        pending=None,
        suspect=None,
        updated_at=now,
    )


def write_activation(
    *,
    requested_mode: str,
    requested_source: str,
    profile: ExecutionProfile,
    runtime_target: str | None,
    onnx_runtime_version: str,
    selection_reason: str,
    verification_detail: str,
    acceleration_unfinished: dict | None = None,
    home: Path | None = None,
) -> ProfileRecord:
    """Record a verified activation, preserving its date when the same setup is repeated."""
    record = build_activation_record(
        requested_mode=requested_mode,
        requested_source=requested_source,
        profile=profile,
        runtime_target=runtime_target,
        onnx_runtime_version=onnx_runtime_version,
        selection_reason=selection_reason,
        verification_detail=verification_detail,
        acceleration_unfinished=acceleration_unfinished,
    )
    previous = load_state(home).record
    if previous is not None and previous == replace(
        record, updated_at=previous.updated_at,
        verification={**record.verification, 'verified_at': previous.verification['verified_at']},
    ):
        return previous
    path = state_path(home)
    with _locked(path):
        return _write(path, record)


def restore_record(record: ProfileRecord, home: Path | None = None) -> ProfileRecord:
    """Restore ``record`` with a fresh update time during transition recovery."""
    path = state_path(home)
    with _locked(path):
        return _write(path, _replaced(record))


def remove_state(home: Path | None = None) -> None:
    """Remove the persisted record — rollback to the pre-activation state of
    an installation that never had one."""
    path = state_path(home)
    with _locked(path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        else:
            from daecore.operation_files import sync_parent

            sync_parent(path)
    invalidate_cache()


def _mutate(home: Path | None, mutate) -> ProfileRecord:
    path = state_path(home)
    with _locked(path):
        record = load_state_strict(home)
        if record is None:
            raise ProfileStateError(
                "no execution-profile record to update",
                PROFILE_STATE_REPAIR,
            )
        updated = mutate(record)
        return _write(path, updated)


def relocation_profile_change(source: Path, target: Path, runtimes: tuple[Path, ...]):
    """Rebind the recorded runtimes to the moved home; every other fact is unchanged.

    Boot compares the recorded runtime with the running one, so a record left naming the old
    folder would mark the profile suspect after every move. A record that cannot be read moves
    unchanged, and its owner keeps reporting it.
    """
    from daecore.tree_copy import CopiedPathChange

    view = load_state(source)
    if view.record is None:
        return None
    record = view.record

    def moved(runtime_target):
        if not runtime_target or not Path(runtime_target).is_relative_to(source):
            return runtime_target
        runtime = Path(runtime_target)
        if runtime not in runtimes:
            raise ProfileStateError(
                'the execution profile names a runtime outside the verified relocation set',
                PROFILE_STATE_REPAIR,
            )
        return str(target / runtime.relative_to(source))

    active = {**record.active_runtime, 'runtime_target': moved(record.active_runtime.get('runtime_target'))}
    pending = (None if record.pending is None
               else {**record.pending, 'runtime_target': moved(record.pending.get('runtime_target'))})
    if active == record.active_runtime and pending == record.pending:
        return None
    payload = record.payload()
    payload.update(active_runtime=active, pending=pending)
    return CopiedPathChange(STATE_FILENAME, contents=_encode(_validate(payload)))


def _replaced(record: ProfileRecord, **changes) -> ProfileRecord:
    payload = record.payload()
    payload.pop("schema")
    payload.update(changes)
    payload["updated_at"] = _utc_now()
    return ProfileRecord(**payload)


def record_pending(
    *,
    profile: ExecutionProfile,
    runtime_target: str | None,
    reason: str,
    served_generation: int | None,
    requested_mode: str | None = None,
    requested_source: str | None = None,
    selection_reason: str | None = None,
    onnx_runtime_version: str | None = None,
    home: Path | None = None,
) -> ProfileRecord:
    """Record a staged candidate awaiting an index rebuild before activation."""
    if not runtime_target:
        raise ValueError("pending runtime_target must be non-empty")

    def _stage(record: ProfileRecord) -> ProfileRecord:
        pending = {
            "profile": profile.profile_id,
            "runtime_target": runtime_target,
            "reason": reason,
            "embedding_compatibility": profile.embedding_compatibility.contract_id,
            "requested_mode": requested_mode or profile.mode,
            "requested_source": requested_source or "explicit",
            "selection_reason": (
                selection_reason or f"staged {profile.profile_id}"
            ),
            "onnx_runtime_version": (
                onnx_runtime_version
                or record.active_runtime["onnx_runtime_version"]
            ),
            "recorded_at": _utc_now(),
            "served_generation": served_generation,
        }
        return _replaced(record, pending=pending)

    return _mutate(home, _stage)


def record_suspect(
    role: ModelRole | str,
    reason: str,
    home: Path | None = None,
) -> ProfileRecord:
    """Persist one suspect marker: a :class:`ModelRole` for a role-scoped
    degradation, or the token ``"profile"`` when the whole recorded profile
    is in doubt (runtime realization mismatch at boot).

    Markers merge per scope: a second degraded role adds an entry rather
    than overwriting the first, and only the same scope's recovery removes
    it (:func:`clear_suspect`)."""
    token = role.value if isinstance(role, ModelRole) else str(role)
    if token not in _SUSPECT_TOKENS:
        raise ValueError(f"unknown suspect scope: {token!r}")
    marker = {"reason": reason, "recorded_at": _utc_now()}

    def _merge(record: ProfileRecord) -> ProfileRecord:
        suspect = {
            key: dict(value) for key, value in (record.suspect or {}).items()
        }
        suspect[token] = marker
        return _replaced(record, suspect=suspect)

    return _mutate(home, _merge)


def clear_suspect(
    role: ModelRole | str | None = None,
    home: Path | None = None,
) -> ProfileRecord:
    """Remove one scope's suspect marker, or every marker when ``role`` is
    ``None``. Clearing a scope that carries no marker is a no-op write."""
    token = (
        role.value if isinstance(role, ModelRole)
        else str(role) if role is not None
        else None
    )

    def _cleared(record: ProfileRecord) -> ProfileRecord:
        if token is None:
            return _replaced(record, suspect=None)
        suspect = {
            key: dict(value)
            for key, value in (record.suspect or {}).items()
            if key != token
        }
        return _replaced(record, suspect=suspect or None)

    return _mutate(home, _cleared)


__all__ = [
    "ActiveProfile",
    "ProfileRecord",
    "STATE_FILENAME",
    "StateView",
    "active_profile",
    "build_activation_record",
    "record_from_payload",
    "clear_suspect",
    "distribution_for_mode",
    "invalidate_cache",
    "load_state",
    "load_state_strict",
    "placement",
    "record_pending",
    "record_suspect",
    "relocation_profile_change",
    "remove_state",
    "restore_record",
    "roles_payload",
    "state_path",
    "write_activation",
]
