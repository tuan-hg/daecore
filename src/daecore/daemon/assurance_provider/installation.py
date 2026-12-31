"""Where Daecore lives and what runs it: its folder, the installed program and the document reader's sandbox."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from daecore import file_probe
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.daemon.assurance_provider.check import Check
from daecore.time_utils import utc_now

# Each way the home fails control-write custody, as its own Doctor finding.
_HOME_REFUSALS = {
    "write": "home_unsafe",
    "owner": "home_foreign_owner",
    "linked": "home_linked",
    "ancestor": "home_ancestor_unsafe",
    "unopenable": "home_unopenable",
}
# What a document reader outside its sandbox can still do.
_READER_CAN = {
    "read": "read outside files",
    "write": "write outside files",
    "network": "connect to the network",
    "process": "start another process",
    "storage": "write to its container storage",
    "memory": "exceed its memory limit",
    "parent": "keep running after its parent exits",
}


class HomeFolderProvider(Check):
    """The Daecore folder: whether Daecore may write there, and the record of where it lives.

    A damaged record fails, and a ``DAECORE_HOME`` naming another folder needs attention, because it outranks
    the record in every program that inherits it.
    """

    provider_id = "runtime.folder.provider"
    provider_version = "1"

    def __init__(self, home: Path, *, location: Callable[[], object] | None = None, clock=utc_now) -> None:
        super().__init__(clock=clock)
        if location is None:
            from daecore.home_pointer import inspect_location as location
        self._home = Path(home)
        self._location = location

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        from daecore.private_files import control_refusal

        # The same check every control write makes before writing here.
        refusal = control_refusal(self._home) if file_probe.path_is_dir(self._home) else None
        if refusal is not None:
            return self._result(ObservationVerdict.FAIL, _HOME_REFUSALS[refusal.kind], {})
        # Every program without DAECORE_HOME stops on a damaged record, so it outranks a disagreeing variable.
        location = self._location()
        if location.damaged is not None:
            return self._result(ObservationVerdict.FAIL, "home_location_record_damaged", {}, location.details())
        if location.disagreeing:
            return self._result(ObservationVerdict.WARN, "home_location_override_disagrees",
                                {"disagreeing_overrides": len(location.disagreeing)}, location.details())
        return self._result(ObservationVerdict.PASS, "home_folder_verified", {})


def _file_signature(paths) -> tuple:
    signature = []
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            signature.append((str(path), None))
            continue
        signature.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns))
    return tuple(signature)


class _ArtifactVerdict:
    """Custody's verdict on the selected runtime's files, reused while the files it was read from are unchanged,
    so the periodic monitor stats a handful of paths instead of reading the programs again."""

    def __init__(self) -> None:
        # (runtime root, stat signature of the files custody read, verdict)
        self._kept: tuple[Path, tuple | None, object] | None = None

    def read(self, target: Path, artifact_currency):
        if self._kept is None or self._kept[0] != target:
            # First sight of this selection: one read to learn which files the
            # verdict depends on; nothing is vouched for yet.
            artifacts = artifact_currency(target)
            self._kept = (target, None, artifacts)
            return artifacts
        _target, signature, known = self._kept
        if signature is not None and _file_signature(known.inputs) == signature:
            return known
        # The signature is taken BEFORE the one read it vouches for. A file
        # replaced between the two is older than its signature, so the next
        # observation sees a mismatch and reads again; a signature taken after
        # the read could describe the replacement while the verdict described
        # the original, and that stale verdict would then be reused. Never more
        # than one read per observation.
        signature = _file_signature(known.inputs)
        artifacts = artifact_currency(target)
        vouched = signature if tuple(artifacts.inputs) == tuple(known.inputs) else None
        self._kept = (target, vouched, artifacts)
        return artifacts


class RuntimeConfigurationProvider(Check):
    """The installed program: the selected runtime, the copies that start it and its document reader's sandbox.

    Missing files in a structurally valid runtime are report-only failures; they cannot enter the pointer-only
    repair. A stale copy needs attention and names ``daecore update``; nothing here repairs it.
    """

    provider_id = "runtime.configuration.provider"
    provider_version = "2"

    def __init__(self, home: Path, *, clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._home = Path(home)
        self._artifacts = _ArtifactVerdict()

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        from daecore.relay_support.runtime_selection import select_runtime

        pointer = self._home / "runtime" / "current"
        present = {"runtime_pointer": int(file_probe.path_exists(pointer, follow_symlinks=False))}
        if not select_runtime(self._home).managed:
            # A direct package has no enrolled reader and cannot establish a sandbox receipt.
            return self._result(ObservationVerdict.WARN, "decoder_level_unmanaged", present)
        from daecore.daemon.runtime import artifact_currency, is_managed_runtime, pointer_target
        from daecore.document_extraction.binding import installation_observation

        target = pointer_target(pointer.parent)
        if target is None or not is_managed_runtime(target, runtime_root=pointer.parent):
            return self._result(ObservationVerdict.FAIL, "runtime_pointer_broken", present)
        artifacts = self._artifacts.read(target, artifact_currency)
        level = installation_observation(self._home, target)
        return self._judge_programs(artifacts) if level.state == "held" else self._judge_reader(level, artifacts)

    def _judge_programs(self, artifacts) -> ProviderResult:
        if artifacts.unassessable:
            # Host artifacts remain separate from structural launch
            # validity and cannot enter the pointer-only repair.
            return self._result(ObservationVerdict.FAIL, "runtime_artifacts_unavailable", {"runtime_pointer": 1})
        if artifacts.stale:
            checked = sum(state.applicable for state in (artifacts.relay, artifacts.launcher))
            return self._result(ObservationVerdict.WARN, "runtime_artifacts_stale", {
                "runtime_pointer": 1, "stale_artifacts": len(artifacts.stale), "checked_artifacts": checked,
            })
        return self._result(ObservationVerdict.PASS, "runtime_verified", {"runtime_pointer": 1})

    def _judge_reader(self, level, artifacts) -> ProviderResult:
        """A reader whose sandbox does not hold comes first; the programs' own problem joins its details."""
        stale = () if artifacts.unassessable else artifacts.stale
        details = []
        if level.stopped:
            details.append(f'Setting up the sandbox stopped: {level.stopped}')
        if level.allowed:
            details.append('The document reader can ' + ', '.join(_READER_CAN[key] for key in level.allowed) + '.')
        if level.unsupported:
            details.append("This system could not apply the document reader's sandbox.")
        if artifacts.unassessable:
            details.append('Some files that connect your agents could not be read either.')
        elif stale:
            details.append('Installed launch files also need updating.')
        return self._result(
            ObservationVerdict.FAIL if artifacts.unassessable else ObservationVerdict.WARN,
            "decoder_level_below" if level.state == "below" else "decoder_level_unverified",
            {"runtime_pointer": 1, "stale_artifacts": len(stale),
             **{f"decoder_allowed_{key}": 1 for key in level.allowed},
             **{f"decoder_unsupported_{key}": 1 for key in level.unsupported}}, tuple(details))


__all__ = ["HomeFolderProvider", "RuntimeConfigurationProvider"]
