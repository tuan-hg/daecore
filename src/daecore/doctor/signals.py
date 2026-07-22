"""Structured doctor signal payloads for operator diagnostics.

DoctorFinding replaces the legacy (name, status, message) tuple return
form. The optional ``payload`` field carries structured data for
reconciliation consumers: page-checksum mismatches name the affected
project, migration-verify-fail names the failed project and timestamp,
and keychain-unreachable names the backend tier observed. Structured
payloads keep downstream automation from regex-parsing English messages.

``SignalName`` is a ``Literal[...]`` union over every name registered in
:data:`daecore.doctor.checks.CHECK_REGISTRY`. The field annotation
``SignalName | str`` widens at the type level so test fabrication can
construct synthetic / unclassified names — production call sites pass
typed ``SignalName`` values and tooling autocompletes them. The runtime
enforcement that the Literal stays in sync with the registry lives in
``tests/archon/test_contract_discriminators.py::SignalNameContractTests``
(asserts ``set(get_args(SignalName)) == set(CHECK_REGISTRY names)``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# 'ACTIVATION' is the loud severity tier: a feature that is APPLICABLE to
# this workspace but is INACTIVE or DEGRADED (the classifier bundle never
# staged, the UserPromptSubmit salience relay never wired, a running daemon
# serving a stale runtime fingerprint). Distinct from FAIL (something is
# broken) and WARN (non-blocking advisory): an unwired-but-applicable layer
# must never read as success. ACTIVATION fails the doctor run (exit-1) and
# renders at the TOP of the three-state surface. See doctor/three_state.py
# (top band) and cli/daemon_commands.py cmd_doctor (exit gate, all three
# render paths).
DoctorStatus = Literal['OK', 'WARN', 'FAIL', 'SKIP', 'INFO', 'ACTIVATION']

# Canonical names for every check registered in
# :data:`daecore.doctor.checks.CHECK_REGISTRY`. New checks MUST be added
# here before they can be emitted as a DoctorFinding — the type system
# refuses any name not in this set so a future emitter can't drift away
# from the partition-routing table in :mod:`daecore.doctor.three_state`.
SignalName = Literal[
    'python',
    'runtime-install',
    'uninstall-recovery',
    'sqlite-vec',
    'runtime-current',
    'maintenance-fence',
    'fs-virtualization',
    'daemon-pidfile',
    'daemon-health',
    'mcp-json-paths',
    'mcp-json-template-hash',
    'codex-cli-config-home',
    'config',
    'env-shadow',
    'embedder',
    'reranker',
    'classifier',
    'admission-prototypes',
    'gpu',
    'index',
    'generation-pointer',
    'generation-artifacts',
    'generation-integrity',
    'generation-publication',
    'schema',
    'embed-geometry',
    'source-quality',
    'live-reindex',
    'source-globs',
    'discovery-cascade-notice',
    'ingest-perf',
    'residency-decision',
    'residency-skip',
    'sample-query',
    'memory-store',
    'setup-split-scope',
    'setup-sentinel-orphans',
    'setup-context-binding',
    'setup-schema-version',
    'setup-template-drift',
    'bi_temporal_skew_detected',
    'daecore-on-path',
    'event-log-errors',
    'workspace-registry',
    'scanner-flagged',
    'env-vars',
    'mcp-rate-limit',
    'keychain-unreachable-at-startup',
    'project-key-decrypt-fail',
    'page-checksum-mismatch',
    'tpm-unavailable-after-opt-in',
    'machine-derived-tier-refused',
    'migration-verify-fail',
    'update-available',
    'seed-drift',
    'reconcile-drift',
    'read-audit-rate',
    'salience-fire-unverified',
    'salience-relay',
    'reconciler-readback',
    'content-rekey-pending',
    'content-rekey-integrity',
    'projection-outbox-lag',
    'plaintext-at-rest',
]


@dataclass(frozen=True, slots=True)
class DoctorFinding:
    # Production call sites pass typed ``SignalName`` values (autocompleted
    # in IDEs that consume the Literal). The ``| str`` widening accommodates
    # tests that fabricate synthetic / unclassified names to exercise the
    # partition-routing default branch; the runtime parity guarantee that
    # SignalName covers every CHECK_REGISTRY entry lives in the contract
    # test ``test_contract_discriminators.SignalNameContractTests``.
    name: SignalName | str
    status: DoctorStatus
    message: str
    payload: object | None = None  # Reconciler-consumed structured data
    # Full-length expansion of a summarized message (e.g. a long source
    # enumeration collapsed to counts on the default screen). Rendered by
    # `doctor --verbose`; always present in `--json`. None when the message
    # already carries everything.
    detail: str | None = None
    # Registered-workspace display name when the finding came from a
    # per-workspace check run (doctor iterates the workspace registry rather
    # than keying on the process cwd). None for install-global checks and for
    # single-target runs (`--project-root`, empty registry). Renderers append
    # it to the row label; the check `name` itself stays a pure SignalName so
    # the contract test and partition routing are unaffected.
    #
    # PRESENTATION ONLY. Never route a repair by this: it is derived from a
    # directory basename, so nothing stops one workspace's name from equalling
    # another's rendered form, and a repair keyed on it would land in the wrong
    # repository. `workspace_id` is the routing key.
    workspace: str | None = None
    # Opaque routing key — the registry's machine-derived workspace_id for the
    # target this finding came from. The registry guarantees these are unique,
    # which display names cannot be: they are what `--fix` resolves a repair's
    # root through. None for install-global checks and single-target runs.
    workspace_id: str | None = None


@dataclass(frozen=True, slots=True)
class EncStoreFailure:
    """Structured payload for F-encstore-* checks."""
    failure_mode: str  # e.g. 'page_checksum_mismatch', 'project_key_decrypt_fail'
    project_id: str | None = None
    detail: str | None = None
    affected_projects: tuple[str, ...] = ()  # When > 1 project affected


__all__ = [
    'DoctorFinding',
    'DoctorStatus',
    'EncStoreFailure',
    'SignalName',
]
