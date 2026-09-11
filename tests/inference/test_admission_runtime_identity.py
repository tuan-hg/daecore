from __future__ import annotations

from unittest import mock

from daecore.inference.model import registry as model_registry

MODEL_ID = "daecore/embeddinggemma-300m-memory-ft-v1"


def test_admission_identity_binds_the_fixed_teacher_batch_geometry():
    with mock.patch.object(
        model_registry,
        "_admission_runtime_identity",
        return_value="runtime",
    ), mock.patch(
        "daecore.inference.admission_teacher.ADMISSION_TEACHER_BATCH_SIZE",
        1,
    ):
        single = model_registry.admission_embedder_fingerprint(MODEL_ID)
    with mock.patch.object(
        model_registry,
        "_admission_runtime_identity",
        return_value="runtime",
    ), mock.patch(
        "daecore.inference.admission_teacher.ADMISSION_TEACHER_BATCH_SIZE",
        2,
    ):
        batched = model_registry.admission_embedder_fingerprint(MODEL_ID)

    assert single != batched
