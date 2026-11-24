"""The discovery policy one workspace is taken under.

A :class:`WorkspaceAdmission` names what decides a workspace's discovered
files: its root and the composed ignore patterns with their policy identity.
The convention and additive discovery sweeps, intake, single-file re-admission
and the publication inventory checks all take their ignore rules and policy
identity from it, so a full refresh and a single-file reconciliation apply the
same rules by construction. An :class:`AdmissionPass` states whether one
resolution freezes copies for a build.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore.ignore_policy import WorkspaceIgnore


@dataclass(frozen=True)
class AdmissionPass:
    """How one resolution runs discovery.

    ``freeze`` captures a copy of every file the pass takes, which a build
    then reads instead of the live files, and freezes the build's source plan;
    only authoritative build resolves set it.
    """

    freeze: bool = False


@dataclass(frozen=True)
class WorkspaceAdmission:
    """The ignore rules and policy identity one workspace's discovery runs under.

    ``ignore_patterns`` are the composed `daecore.toml` patterns and
    ``policy_hash`` their canonical identity. ``None`` patterns mean no
    resolved policy: discovery then applies its packaged noise fallback, which
    differs from an empty pattern list. Construction reads nothing.
    """

    root: Path
    ignore_patterns: tuple[str, ...] | None = None
    policy_hash: str | None = None

    @classmethod
    def from_policy(cls, root: Path, policy) -> WorkspaceAdmission:
        """A workspace stanza's policy."""
        return cls(Path(root), tuple(policy.ignore_patterns), policy.policy_hash)

    @classmethod
    def of(cls, config) -> WorkspaceAdmission:
        """The policy a resolved workspace configuration carries."""
        return cls(
            Path(config.repo_root),
            tuple(getattr(config, 'ignore_patterns', ())),
            getattr(config, 'policy_hash', None),
        )

    def ignore_rules(self) -> WorkspaceIgnore | None:
        """Fresh rules, so ``ignore_files`` lists exactly what one walk reads.

        Building them reads the repository's git settings and ignore files, so
        a corrupt repository can raise here.
        """
        if self.ignore_patterns is None:
            return None
        return WorkspaceIgnore(self.root, self.ignore_patterns)

    def capture_inventory(self):
        """Walk and fingerprint the discovery candidates as a discovery pass would see them."""
        from daecore.admission.discovery import capture_discovery_inventory

        return capture_discovery_inventory(
            self.root, ignore_rules=self.ignore_rules(), policy_hash=self.policy_hash,
        )

    def classify_workspace(
        self, admission_pass: AdmissionPass, *, rules: WorkspaceIgnore | None, task_message: str,
    ):
        """Take every eligible file of the whole workspace and return the pass's receipt.

        ``rules`` are this policy's :meth:`ignore_rules`, built by the caller
        outside the fallback that wraps this sweep, so a repository whose
        ignore settings cannot be read fails at the caller's boundary instead
        of being absorbed by that fallback.
        """
        from daecore.admission.receipt import receipt_for_workspace
        from daecore.term import task

        if not admission_pass.freeze:
            return receipt_for_workspace(self.root, ignore_rules=rules, policy_hash=self.policy_hash)
        with task(task_message, stream=sys.stderr):
            return receipt_for_workspace(
                self.root, capture_content_snapshot=True, ignore_rules=rules, policy_hash=self.policy_hash,
            )

    def classify_file(self, path: Path):
        """Take one discovery-owned file again without enumerating the workspace."""
        from daecore.admission.receipt import receipt_for_file

        return receipt_for_file(self.root, path, ignore_rules=self.ignore_rules(), policy_hash=self.policy_hash)


__all__ = ['AdmissionPass', 'WorkspaceAdmission']
