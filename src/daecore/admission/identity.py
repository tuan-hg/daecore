"""Identity of the deterministic embedding realization used for file admission."""
from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib import metadata

from daecore.inference.model.registry import embed_model_fingerprint


@cache
def _admission_runtime_identity() -> str:
    """Hash inference-library versions that can change admission vectors."""

    versions: dict[str, str] = {}
    for distribution in ("fastembed", "tokenizers"):
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    try:
        import onnxruntime
    except ImportError:
        pass
    else:
        # Bind the implementation that Python actually imported. Stale
        # metadata for an inactive accelerated distribution must not evict a
        # CPU-only admission cache.
        versions["onnxruntime"] = str(onnxruntime.__version__)
    material = {
        "schema": "daecore.admission-runtime.v1",
        "distributions": versions,
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def admission_embedder_fingerprint(
    model_id: str,
) -> str:
    """Identity of the deterministic file-admission embedding realization.

    Admission thresholds are provider-sensitive. The production admission
    path therefore binds its CPU-only realization separately from the model's
    provider-neutral dense-index identity.
    """

    from daecore.admission.prototypes import ADMISSION_SAMPLE_MAX_TOKENS
    from daecore.inference.admission_teacher import (
        ADMISSION_TEACHER_BATCH_SIZE,
        ADMISSION_TEACHER_GEOMETRY,
    )
    from daecore.inference.providers import admission_intra_op_threads

    return (
        f"{embed_model_fingerprint(model_id)}"
        "|admission-provider=CPUExecutionProvider"
        f"|admission-max-tokens={ADMISSION_SAMPLE_MAX_TOKENS}"
        f"|admission-compaction={ADMISSION_TEACHER_GEOMETRY}"
        f"|admission-batch-size={ADMISSION_TEACHER_BATCH_SIZE}"
        f"|admission-runtime={_admission_runtime_identity()}"
        f"|admission-intra-op-threads={admission_intra_op_threads()}"
    )


__all__ = ["admission_embedder_fingerprint"]
