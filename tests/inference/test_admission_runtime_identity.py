from __future__ import annotations

from unittest import mock

from daecore.admission import identity

MODEL_ID = "daecore/embeddinggemma-300m-memory-ft-v2"


def test_admission_identity_binds_the_fixed_teacher_batch_geometry():
    with mock.patch(
        "daecore.inference.admission_teacher.ADMISSION_TEACHER_BATCH_SIZE",
        1,
    ):
        single = identity.admission_embedder_fingerprint(MODEL_ID)
    with mock.patch(
        "daecore.inference.admission_teacher.ADMISSION_TEACHER_BATCH_SIZE",
        2,
    ):
        batched = identity.admission_embedder_fingerprint(MODEL_ID)

    assert single != batched


def test_admission_identity_binds_the_effective_thread_count():
    # CPU reduction order can change vectors even at batch one. Both reference
    # and file-decision caches must miss when the effective thread count changes.
    with mock.patch("daecore.inference.providers.admission_intra_op_threads", return_value=2):
        restricted = identity.admission_embedder_fingerprint(MODEL_ID)
    with mock.patch("daecore.inference.providers.admission_intra_op_threads", return_value=18):
        expanded = identity.admission_embedder_fingerprint(MODEL_ID)
    assert restricted != expanded
    assert restricted.endswith("|admission-intra-op-threads=2")
    assert expanded.endswith("|admission-intra-op-threads=18")
