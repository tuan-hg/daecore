"""The admission policy one workspace is judged under.

A :class:`WorkspaceAdmission` names everything that decides a workspace's
discovery admission: its root, the composed ignore patterns with their policy
identity, and the embedder whose qualified bands and realization judge the
files the cheaper stages leave uncertain. The convention and additive
discovery sweeps, intake, single-file re-admission and the publication
inventory checks all take their ignore rules, policy identity, bands,
fingerprint and teacher from it, so a full refresh and a single-file
reconciliation run the same policy by construction. An :class:`AdmissionPass`
states how one resolution runs it.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore.ignore_policy import WorkspaceIgnore


@dataclass(frozen=True)
class AdmissionPass:
    """How one resolution runs admission.

    ``embed`` loads the Stage-3 teacher and captures a content snapshot; only
    authoritative build resolves set it, so a pass without it loads no model
    and student abstentions admit fail-open. ``persistent_cache`` keys Stage-3
    prototype vectors in the shared home cache under the embedder fingerprint;
    ``reuse_decisions`` reuses exact cached verdicts; ``lease`` is the build's
    embedder lease, which then owns the teacher session.
    """

    embed: bool = False
    persistent_cache: bool = True
    reuse_decisions: bool = True
    lease: object | None = None


@dataclass(frozen=True)
class WorkspaceAdmission:
    """The ignore rules, policy identity and embedder one workspace is admitted under.

    ``ignore_patterns`` are the composed `daecore.toml` patterns and
    ``policy_hash`` their canonical identity. ``None`` patterns mean no
    resolved policy: the cascade then applies its packaged noise fallback,
    which differs from an empty pattern list. Construction reads nothing;
    the bands refuse an unqualified embedder only when asked for, and an
    inventory capture needs no embedder at all.
    """

    root: Path
    embedder_model: str | None = None
    ignore_patterns: tuple[str, ...] | None = None
    policy_hash: str | None = None

    @classmethod
    def from_policy(cls, root: Path, policy, embedder_model: str | None) -> WorkspaceAdmission:
        """A workspace stanza's policy, judged by the configured embedder or the default one."""
        from daecore.storage.index import model_policy

        return cls(
            Path(root),
            embedder_model or model_policy.EMBED_MODEL,
            tuple(policy.ignore_patterns),
            policy.policy_hash,
        )

    @classmethod
    def of(cls, config) -> WorkspaceAdmission:
        """The policy a resolved workspace configuration carries."""
        return cls(
            Path(config.repo_root),
            getattr(config, 'embedder_model', None),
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

    def bands(self):
        """The Stage-3 bands qualified for this embedder; an unqualified one is refused."""
        from daecore.admission.prototypes import admission_bands

        return admission_bands(self.embedder_model)

    def fingerprint(self) -> str:
        """The identity of this embedder's deterministic admission realization."""
        from daecore.admission.identity import admission_embedder_fingerprint

        return admission_embedder_fingerprint(self.embedder_model)

    def capture_inventory(self):
        """Walk and fingerprint the discovery candidates as admission would see them, loading no model."""
        from daecore.admission.discovery import capture_discovery_inventory

        return capture_discovery_inventory(
            self.root, ignore_rules=self.ignore_rules(), policy_hash=self.policy_hash,
        )

    def classify_workspace(
        self, admission_pass: AdmissionPass, *, rules: WorkspaceIgnore | None, task_message: str,
    ):
        """Run the discovery cascade over the whole workspace.

        ``rules`` are this policy's :meth:`ignore_rules`, built by the caller
        outside the fallback that wraps this sweep, so a repository whose
        ignore settings cannot be read fails at the caller's boundary instead
        of being absorbed by that fallback.
        """
        import daecore.admission.cascade as cascade
        from daecore.term import task

        fingerprint = self.fingerprint() if admission_pass.persistent_cache else None
        settings = {
            'bands': self.bands(),
            'embedder_fingerprint': fingerprint,
            'reuse_decisions': admission_pass.reuse_decisions,
            'ignore_rules': rules,
            'policy_hash': self.policy_hash,
        }
        if not admission_pass.embed:
            return cascade.classify_workspace(self.root, embed_fn=None, **settings)
        teacher = _Teacher(self.embedder_model, lease=admission_pass.lease)
        with task(task_message, stream=sys.stderr):
            return cascade.classify_workspace(
                self.root, embed_fn=teacher.embed, capture_content_snapshot=True, **settings,
            )

    def classify_file(self, path: Path):
        """Admit one discovery-owned file again without enumerating the workspace.

        The teacher loads only if the file reaches Stage 3 and is dropped
        before this returns.
        """
        import daecore.admission.cascade as cascade

        teacher = _Teacher(self.embedder_model, lease=None)
        try:
            return cascade.classify_discovery_file(
                self.root,
                path,
                embed_fn=teacher.embed,
                embedder_fingerprint=self.fingerprint(),
                bands=self.bands(),
                ignore_rules=self.ignore_rules(),
                policy_hash=self.policy_hash,
            )
        finally:
            teacher.release()


class _Teacher:
    """The Stage-3 teacher: the build lease's admission session, or a model loaded on first use."""

    def __init__(self, model_id: str, *, lease) -> None:
        self._model_id = model_id
        self._lease = lease
        self._model = None

    def embed(self, texts: list[str]) -> list:
        from daecore.retrieval import embedders

        if self._lease is not None:
            return list(self._lease.embed_admission(texts, batch_size=embedders.EMBED_BATCH_SIZE))
        if self._model is None:
            self._model = embedders.make_admission_embedder(model_id=self._model_id)
        return list(self._model.embed(texts, batch_size=embedders.EMBED_BATCH_SIZE, parallel=None))

    def release(self) -> None:
        self._model = None


__all__ = ['AdmissionPass', 'WorkspaceAdmission']
