from __future__ import annotations

import daecore.admission.cascade as cascade
from daecore.admission.prototypes import RELEASE_BANDS, ProtoScore
from daecore.admission.student import StudentScore


def _write_unsure(tmp_path):
    path = tmp_path / "outside.md"
    path.write_text(
        "Operational decision\n\n"
        "The operator reviews the queue before approving a release.\n"
        "A rollback is required when the verification signal differs.\n"
        "Record the reason in the handover note for the next shift.\n",
        encoding="utf-8",
    )


class _Student:
    fingerprint = "student-test"
    shortcut_logit_min = 0.5

    def __init__(self, band="abstain", *, raises=False):
        self.band = band
        self.raises = raises

    @staticmethod
    def may_shortcut_stage1_reason(_reason):
        return True

    def score(self, _text):
        if self.raises:
            raise RuntimeError("student unavailable")
        return StudentScore(
            0.99 if self.band == "admit" else 0.0,
            self.band,
            None if self.band == "admit" else "test-abstention",
        )


class _PrototypeScorer:
    band = "admit"

    def __init__(self, *args, **kwargs):
        pass

    def score_batch(self, texts):
        return [
            ProtoScore(0.8, 0.1, 0.7, self.band)
            for _text in texts
        ]


def test_stage2_confident_admit_skips_the_semantic_embedder(tmp_path):
    _write_unsure(tmp_path)

    def unexpected_embed(_texts):
        raise AssertionError("Stage 3 should not run")

    report = cascade.classify_workspace(
        tmp_path,
        student_model=_Student("admit"),
        embed_fn=unexpected_embed, bands=RELEASE_BANDS,
    )

    assert report.admitted[0].stage == "stage2"
    assert report.unsure == report.admitted
    assert report.student_fingerprint == "student-test"


def test_stage2_abstention_falls_through_to_stage3(tmp_path, monkeypatch):
    _write_unsure(tmp_path)
    scorer = type("RejectingScorer", (_PrototypeScorer,), {"band": "exclude"})
    monkeypatch.setattr(cascade, "ProtoScorer", scorer)

    report = cascade.classify_workspace(
        tmp_path,
        student_model=_Student("abstain"),
        embed_fn=lambda texts: [[1.0, 0.0] for _text in texts],
        embedder_fingerprint="embedder-test", bands=RELEASE_BANDS,
    )

    assert report.rejected[0].stage == "stage3"


def test_student_failure_degrades_to_stage3_not_fail_open(tmp_path, monkeypatch):
    _write_unsure(tmp_path)
    monkeypatch.setattr(cascade, "ProtoScorer", _PrototypeScorer)

    report = cascade.classify_workspace(
        tmp_path,
        student_model=_Student(raises=True),
        embed_fn=lambda texts: [[1.0, 0.0] for _text in texts],
        embedder_fingerprint="embedder-test", bands=RELEASE_BANDS,
    )

    assert report.admitted[0].stage == "stage3"
    assert not report.unsure
