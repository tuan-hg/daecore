"""The durable record of one update: its immutable request and its continuation state.

The predecessor publishes the request while it owns ``update.lock``; the candidate then records how far it got, so
recovery can resume or roll back from these files alone. The request names what the update installs and replaces, and
the journal states what each decision must leave selected.
"""
from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe, paths
from daecore.daemon import update_protocol
from daecore.daemon.runtime_change import RuntimeSelection
from daecore.daemon.update_protocol import PROTOCOL_VERSION

#: Outcomes that finish a runtime change and leave none pending, so a new one may start.
RESOLVED_RECOVERY = frozenset({"committed", "failed-restored"})


def active_path() -> Path:
    return paths.home() / "runtime-update.json"


def executor_lock_path() -> Path:
    return paths.home() / "runtime-update.lock"


def _directory(journal_id: str) -> Path:
    if len(journal_id) != 32 or any(c not in "0123456789abcdef" for c in journal_id):
        raise RuntimeError("update journal identity is invalid")
    return paths.home() / "recovery" / "updates" / journal_id


def read_request(journal_id: str | None = None, *, executing: bool = False):
    active = json.loads(active_path().read_text(encoding="utf-8"))
    if (
        not isinstance(active, dict)
        or set(active) != {"schema", "id", "request_sha256"}
        or type(active["schema"]) is not int
        or active["schema"] != PROTOCOL_VERSION
    ):
        raise RuntimeError("update handoff protocol is invalid")
    if journal_id is not None and active["id"] != journal_id:
        raise RuntimeError("maintenance names a different update request")
    directory = _directory(active["id"])
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    update_protocol.validate_request(request, executing=executing)
    if request["id"] != active["id"] or update_protocol.digest(request) != active["request_sha256"]:
        raise RuntimeError("update request identity is invalid")
    return request, directory


def read_state(directory: Path) -> dict:
    value = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    digest = value.pop("state_sha256", None)
    if (
        digest != update_protocol.digest(value)
        or type(value.get("schema")) is not int
        or value["schema"] != PROTOCOL_VERSION
        or value.get("decision") not in {"forward", "rollback"}
    ):
        raise RuntimeError("update continuation state is invalid")
    if value.get("decided") and not value.get(
        "data_verified" if value["decision"] == "forward" else "rolled_back"
    ):
        raise RuntimeError("update decision has no completed domain verification")
    return value


def _receipt(payload):
    from daecore.daemon import update_state

    return update_state.update_state_from_payload(payload) if payload is not None else None


@dataclass
class Journal:
    """One journaled update: its validated request, its directory and its continuation state.

    The request names what the update installs and replaces; the state records
    how far it got. :meth:`record` and :meth:`save` publish the state, and
    :meth:`reload` re-reads it where another owner (central recovery, or the
    rollback after a failed convergence) may have written it. The journal also
    states what each decision must leave selected.
    """

    request: dict
    directory: Path
    state: dict

    @classmethod
    def open(cls, request: dict, directory: Path) -> Journal:
        return cls(request, directory, read_state(directory))

    @property
    def id(self) -> str:
        return self.request["id"]

    @property
    def candidate(self) -> Path:
        return Path(self.request["candidate"])

    @property
    def old_runtime(self) -> Path | None:
        return Path(self.request["old_runtime"]) if self.request["old_runtime"] else None

    @property
    def predecessor(self) -> Path | None:
        """The runtime a rollback selects: the old managed runtime, or the tool install it replaced."""
        if self.old_runtime is not None:
            return self.old_runtime
        executable = self.request["predecessor_exe"]
        return Path(executable).parent.parent if executable else None

    @property
    def replaces_runtime(self) -> bool:
        """Whether the candidate is a different directory from the runtime it replaces."""
        return self.old_runtime is None or self.candidate.resolve() != self.old_runtime.resolve()

    @property
    def forward(self) -> bool:
        return self.state["decision"] == "forward"

    @property
    def selected_runtime(self) -> Path | None:
        """The runtime the current decision selects."""
        return self.candidate if self.forward else self.predecessor

    @property
    def selected_profile(self) -> dict | None:
        """The stored profile payload the current decision selects."""
        return self.state["new_profile"] if self.forward else self.state["previous_profile"]

    def save(self) -> None:
        update_protocol.write_record(self.directory / "state.json", self.state)

    def record(self, **changes) -> None:
        self.state.update(changes)
        self.save()

    def reload(self) -> None:
        self.state = read_state(self.directory)

    def forward_selection(self) -> RuntimeSelection:
        """What a committed update leaves selected: the candidate, its settled profile and receipt."""
        return RuntimeSelection(
            runtime=self.candidate,
            profile=self.state["new_profile"],
            settled=True,
            receipt=_receipt(self.request["new_update_state"]),
        )

    def restored_selection(self) -> RuntimeSelection:
        """What a rollback restores: the old pointer, profile and both update receipts."""
        return RuntimeSelection(
            runtime=self.old_runtime,
            profile=self.state["previous_profile"],
            receipt=_receipt(self.state["previous_update"]),
            pending=_receipt(self.state["previous_pending"]),
        )


def _write_kit(directory: Path, candidate: Path, wheels) -> None:
    """Keep this release's own files, so it can finish the update whatever else is lost.

    The folder has a staged release's layout. A launcher that cannot fetch anything runs
    ``kit/daecore/_handover.py``, and so does a later release that finds the candidate gone.
    """
    from _daecore_entry import installed_distribution_evidence

    evidence = installed_distribution_evidence(candidate)
    if evidence is None:
        raise RuntimeError('the update candidate has no complete package to keep for recovery')
    package, version, record = evidence
    kit = directory / 'kit'
    shutil.copytree(package, kit / 'daecore', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(package.parent / '_daecore_entry.py', kit)
    info = kit / f'daecore-{version}.dist-info'
    info.mkdir()
    (info / 'RECORD').write_text(record, encoding='utf-8')
    # An install from wheel files records where it read them, which a rebuild cannot repeat.
    origin = package.parent / info.name / 'direct_url.json'
    if file_probe.path_is_file(origin):
        shutil.copy2(origin, info)
    for wheel in wheels:
        (kit / 'wheels').mkdir(exist_ok=True)
        shutil.copy2(wheel, kit / 'wheels')


def prepare_request(request, candidate: Path, *, explicit_accelerator: bool = False, wheels=()) -> str:
    """Publish one immutable handoff while the predecessor owns update.lock."""
    from daecore.daemon import runtime
    from daecore.daemon.identity import installed_payload_sha256, runtime_fingerprint_for_install
    from daecore.security.key_material import home_identity

    if file_probe.path_exists(active_path()):
        raise RuntimeError("an earlier update still needs recovery")
    journal_id = uuid.uuid4().hex
    directory = _directory(journal_id)
    old = runtime.current_target()
    payload = {
        "schema": PROTOCOL_VERSION,
        "id": journal_id,
        "home": str(paths.home().resolve()),
        "home_id": home_identity(),
        "candidate": str(candidate.resolve()),
        "candidate_sha256": installed_payload_sha256(candidate),
        "candidate_fingerprint": runtime_fingerprint_for_install(candidate),
        "candidate_version": request.candidate_version,
        "old_runtime": str(old.resolve()) if old is not None else None,
        "predecessor_exe": request.predecessor_exe,
        "requested_mode": request.requested_mode,
        "requested_source": request.requested_source,
        "explicit_accelerator": explicit_accelerator,
        "skip_models": request.skip_models,
        "restart_daemon": request.restart_daemon,
        "new_update_state": request.new_update_state,
        # Caller origin is provenance only. Recovery runs from the stable home
        # even if that checkout/directory no longer exists.
        "cwd": str(Path.cwd().resolve()),
    }
    update_protocol.validate_request(payload)
    directory.mkdir(parents=True, exist_ok=False)
    _write_kit(directory, candidate, wheels)
    update_protocol.write_record(directory / "request.json", payload)
    update_protocol.write_record(directory / "state.json", {"schema": PROTOCOL_VERSION, "decision": "forward"})
    update_protocol.write_record(
        active_path(),
        {"schema": PROTOCOL_VERSION, "id": journal_id, "request_sha256": update_protocol.digest(payload)},
    )
    return journal_id


__all__ = [
    'Journal',
    'RESOLVED_RECOVERY',
    'active_path',
    'executor_lock_path',
    'prepare_request',
    'read_request',
    'read_state',
]
