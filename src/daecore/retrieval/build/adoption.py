"""Decide whether a build continues the candidate an earlier one left, or may set it aside."""
from __future__ import annotations

import json
from contextlib import closing, nullcontext
from pathlib import Path

from daecore.retrieval.build import candidate, ledger_publication, state
from daecore.retrieval.build.build_plan import Plan
from daecore.schema_versions import INDEX_SCHEMA_VERSION
from daecore.storage.index import connections, metadata
from daecore.storage.index.generations import candidates


class AdoptionProbe:
    """Decide whether the plan's build may continue the stopped candidate at a path. ``assessment`` keeps what the
    candidate was found to be."""

    def __init__(self, base: Path, plan: Plan):
        self._base, self._request, self._start = base, plan.request, plan.start
        self.assessment = None

    def __call__(self, path) -> bool:
        request = self._request
        if not request.reuse_inference_artifacts:
            return False
        self.assessment = candidate.assess_ledger_candidate(
            path, expected_contract=self._start.contract, expected_basis_sha256=self._start.basis_sha256,
            encryption_key=request.target_encryption_key)
        if not self.assessment.resumable:
            if request.requested_workspace is not None:
                self._refuse_to_retire_another_request(path)
            return False
        with (closing(connections.open_db_readonly(path, encryption_key=request.target_encryption_key,
                                                   metadata_only=True, allow_wal=True)) as stopped,
              closing(connections.open_db_readonly(request.serving_path, metadata_only=True, allow_wal=True))
              if request.serving_path else nullcontext() as previous):
            return ledger_publication.can_adopt(stopped, previous, finalized=self.assessment.finalized)

    def _refuse_to_retire_another_request(self, path) -> None:
        """A scoped refresh cannot retire a whole-index candidate or another workspace's work. It only retires its
        own candidate, when this request now requires another basis."""
        with closing(connections.open_db_readonly(path, encryption_key=self._request.target_encryption_key,
                                                  metadata_only=True, allow_wal=True)) as stopped:
            if metadata.get_meta(stopped, 'schema_version') != str(INDEX_SCHEMA_VERSION):
                candidates.refuse_next_generation_candidate(self._base)
            handoff = state.read_ledger_handoff(stopped)
            if handoff is None:
                candidates.refuse_next_generation_candidate(self._base)
            basis = handoff.basis_json or state.read_ledger_build_record(stopped).basis_json
            if json.loads(basis)['requested_workspace'] != self._request.requested_workspace:
                candidates.refuse_next_generation_candidate(self._base)


__all__ = ['AdoptionProbe']
