"""The encrypted assurance authority's states, refusal, opened record and home.

The built-in assembly opens it (``daecore.assurance_runtime.authority``), so the
framework imports neither the key provider nor the meta store.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class AuthorityState(str, Enum):
    ABSENT = "absent"
    LOCKED = "locked"
    UNAVAILABLE = "unavailable"


class AssuranceAuthorityError(RuntimeError):
    def __init__(self, state: AuthorityState, message: str) -> None:
        super().__init__(message)
        self.state = state


@dataclass(frozen=True, slots=True)
class AssuranceAuthority:
    home: Path
    master: Any
    meta_store: Any
    ledger: Any
    integrity: Any


def resolve_assurance_home(
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
) -> Path:
    if home_dir is not None:
        return Path(home_dir)
    memory_root = getattr(config_override, "memory_root", None)
    if memory_root is not None:
        return Path(memory_root).parent
    from daecore.paths import home

    return home()


__all__ = [
    "AssuranceAuthority",
    "AssuranceAuthorityError",
    "AuthorityState",
    "resolve_assurance_home",
]
