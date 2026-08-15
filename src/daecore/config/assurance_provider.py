"""Bounded assurance provider for runtime and configuration identity."""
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
        if pointer_present:
            from daecore.daemon.runtime import pointer_target

            if pointer_target(pointer.parent) is None:
                return self._result(
                    ObservationVerdict.FAIL,
                    "runtime_pointer_broken",
                    {"configuration_files": 1, "runtime_pointer": 1},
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
