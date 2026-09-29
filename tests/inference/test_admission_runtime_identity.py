from __future__ import annotations

from unittest import mock

from daecore.inference.model import registry as model_registry

MODEL_ID = "daecore/embeddinggemma-300m-memory-ft-v2"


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


def test_admission_identity_binds_the_effective_thread_count():
    # CPU reduction order can change vectors even at batch one. Both reference
    # and file-decision caches must miss when the effective thread count changes.
    with mock.patch("daecore.inference.providers.admission_intra_op_threads", return_value=2):
        restricted = model_registry.admission_embedder_fingerprint(MODEL_ID)
    with mock.patch("daecore.inference.providers.admission_intra_op_threads", return_value=18):
        expanded = model_registry.admission_embedder_fingerprint(MODEL_ID)
    assert restricted != expanded
    assert restricted.endswith("|admission-intra-op-threads=2")
    assert expanded.endswith("|admission-intra-op-threads=18")
