"""Bounded assurance provider for runtime and configuration identity.

The runtime half reads the pointer and asks runtime custody whether the
selected runtime carries a relay and whether the stable relay copy and the
pipx launcher still match it. Missing artifacts in a structurally valid
runtime are report-only failures; they cannot enter the pointer-only repair.
A stale artifact is reported for attention and names
``daecore update`` as the fix; nothing here repairs it. The custody verdict
is reused while the files it was read from are unchanged, so the periodic
monitor stats a handful of paths instead of re-reading the relays.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.config.authority import load_authority_document
from daecore.time_utils import utc_now

MAX_STANDARD_CONFIG_BYTES = 1_048_576


class RuntimeConfigurationProvider:
    provider_id = "runtime.configuration.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        document_loader: Callable[[Path], object] = load_authority_document,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._document_loader = document_loader
        self._clock = clock
        # (runtime root, stat signature of the files custody read, verdict)
        self._artifacts_memo: tuple[Path, tuple, object] | None = None

    def _artifacts(self, target: Path, artifact_currency):
        """Custody's currency verdict for ``target``, reused while unchanged.

        The verdict names the files it was read from; when every one of them
        still has the same identity, size, and modification time and the
        selection is the same root, the previous verdict stands.
        """
        memo = self._artifacts_memo
        if memo is None or memo[0] != target:
            # First sight of this selection: one read to learn which files the
            # verdict depends on; nothing is vouched for yet.
            artifacts = artifact_currency(target, home=self._home)
            self._artifacts_memo = (target, None, artifacts)
            return artifacts
        _target, signature, known = memo
        if signature is not None and self._signature(known.inputs) == signature:
            return known
        # The signature is taken BEFORE the one read it vouches for. A file
        # replaced between the two is older than its signature, so the next
        # observation sees a mismatch and reads again; a signature taken after
        # the read could describe the replacement while the verdict described
        # the original, and that stale verdict would then be reused. Never more
        # than one read per observation.
        signature = self._signature(known.inputs)
        artifacts = artifact_currency(target, home=self._home)
        vouched = signature if tuple(artifacts.inputs) == tuple(known.inputs) else None
        self._artifacts_memo = (target, vouched, artifacts)
        return artifacts

    @staticmethod
    def _signature(paths) -> tuple:
        signature = []
        for path in paths:
            try:
                stat = path.stat()
            except OSError:
                signature.append((str(path), None))
                continue
            signature.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns))
        return tuple(signature)

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("runtime provider received the wrong health contract")
        config_path = self._home / "daecore.toml"
        try:
            stat = config_path.stat()
        except FileNotFoundError:
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_missing",
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        except OSError:
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_unreadable",
                {"configuration_files": 0, "runtime_pointer": 0},
            )
        if not config_path.is_file() or stat.st_size > MAX_STANDARD_CONFIG_BYTES:
            reason = (
                "configuration_authority_oversized"
                if stat.st_size > MAX_STANDARD_CONFIG_BYTES
                else "configuration_authority_invalid"
            )
            return self._result(
                ObservationVerdict.FAIL,
                reason,
                {"configuration_files": 1, "runtime_pointer": 0},
            )
        try:
            self._document_loader(config_path)
        except Exception:  # noqa: BLE001 - invalid authority is the evidence
            return self._result(
                ObservationVerdict.FAIL,
                "configuration_authority_invalid",
                {"configuration_files": 1, "runtime_pointer": 0},
            )

        pointer = self._home / "runtime" / "current"
        pointer_present = os.path.lexists(pointer)
        from daecore.relay_support.identity import select_runtime

        if select_runtime(self._home).managed:
            from daecore.daemon.runtime import (
                artifact_currency,
                is_managed_runtime,
                pointer_target,
            )

            target = pointer_target(pointer.parent)
            if target is None or not is_managed_runtime(target, runtime_root=pointer.parent):
                return self._result(
                    ObservationVerdict.FAIL,
                    "runtime_pointer_broken",
                    {"configuration_files": 1, "runtime_pointer": int(pointer_present)},
                )
            artifacts = self._artifacts(target, artifact_currency)
            if artifacts.unassessable:
                # Host artifacts remain separate from structural launch
                # validity and cannot enter the pointer-only repair.
                return self._result(
                    ObservationVerdict.FAIL,
                    "runtime_artifacts_unavailable",
                    {"configuration_files": 1, "runtime_pointer": 1},
                )
            stale = artifacts.stale
            if stale:
                checked = sum(
                    state.applicable
                    for state in (artifacts.relay, artifacts.launcher)
                )
                return self._result(
                    ObservationVerdict.WARN,
                    "runtime_artifacts_stale",
                    {
                        "configuration_files": 1,
                        "runtime_pointer": 1,
                        "stale_artifacts": len(stale),
                        "checked_artifacts": checked,
                    },
                )
        return self._result(
            ObservationVerdict.PASS,
            "runtime_configuration_verified",
            {
                "configuration_files": 1,
                "runtime_pointer": int(pointer_present),
            },
        )

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


__all__ = ["MAX_STANDARD_CONFIG_BYTES", "RuntimeConfigurationProvider"]
