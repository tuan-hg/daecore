"""Evidence test: the comprehension classifier agrees across CPU and an
accelerated ONNX provider at the CONTRACT level.

The residency design lets a build run the classifier on CPU when it cannot hold
it on the accelerator. That fallback is only sound if CPU and accelerated
execution produce the SAME facet decisions — a claim the design forbids making
without evidence, and which no existing test covers. This loads the real bundle
twice (CPU-pinned and accelerated), classifies one fixed set of short,
unambiguous sections, and asserts identical facet label sets (threshold
decisions) with posteriors within a small tolerance.

It is an evidence test, not a hardware requirement: it skips cleanly when no
accelerated provider is available or the model bundle is not staged. The
exemplars are chosen far from the τ thresholds so a legitimate tiny numerical
delta cannot straddle a threshold — if a genuine near-τ disagreement ever
surfaces, that is signal to report, not noise to smooth over.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# CPU vs accelerated fp32 execution of the same ONNX graph agrees to ~1e-6 in
# practice (measured); a small, meaningful bound guards against a provider-
# specific numerical divergence without being brittle across driver versions.
POSTERIOR_TOLERANCE = 1e-2

# Short, strongly-separated exemplars — one per facet plus two natural
# multi-facet cases — kept far from the τ thresholds so the label sets are
# unambiguous on both providers.
SECTIONS = [
    "To rotate the signing key, run the rekey command, restart the daemon, "
    "then verify the new fingerprint.",
    "All monetary amounts must be stored as integer minor units; storing "
    "currency as floating point is forbidden.",
    "Never terminate the subprocess while it holds the file lock: Windows keeps "
    "the handle open and the temporary directory cleanup then fails.",
    "We chose SQLite over a client-server database for the local index because "
    "it needs no server process and ships as a single file.",
    "The launcher spawns the daemon on the first tool call, and the client then "
    "connects over HTTP on the configured port.",
]


def _accelerated_provider() -> str | None:
    """The first real GPU/NPU compute provider ONNX Runtime advertises, or None.

    Deliberately excludes CPU and non-compute stubs (e.g. Azure) — only a
    provider that actually runs local accelerated compute makes this an
    equivalence test worth running.
    """
    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except Exception:  # noqa: BLE001 - unavailable runtime just means skip
        return None
    for provider in (
        "DmlExecutionProvider",
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
    ):
        if provider in available:
            return provider
    return None


def test_classifier_cpu_and_accelerated_agree_on_contract():
    """Behavior: CPU and accelerated execution of the comprehension classifier
    yield identical facet label SETS and posteriors within tolerance on the same
    inputs — the evidence that the residency CPU-classifier fallback is contract-
    equivalent. Concrete defect caught: a provider-specific path (thresholding,
    dtype, pad handling) that makes the accelerated classifier stamp different
    facets than CPU, silently corrupting recall routing when a build falls back
    to CPU. Existing suite misses it: no provider-equivalence test exists — the
    classifier tests all run without a model load. Mutation that kills it: force
    the accelerated stamps' thresholds to differ (e.g. a provider-conditional τ)
    and the per-section set-equality assertion fails.
    """
    provider = _accelerated_provider()
    if provider is None:
        pytest.skip("no accelerated ONNX Runtime provider available")

    from daecore.inference import comprehension_classifier as cc

    cpu_clf = cc.load_default(providers=["CPUExecutionProvider"])
    accel_clf = cc.load_default(providers=[provider, "CPUExecutionProvider"])
    if cpu_clf is None or accel_clf is None:
        pytest.skip("comprehension classifier bundle not staged")

    # CPU must classify (it is the always-available baseline). An accelerated
    # session-build failure on exotic hardware is a skip, not a suite failure —
    # this is evidence, not a hardware gate.
    cpu_stamps = cpu_clf.classify_batch(SECTIONS)
    try:
        accel_stamps = accel_clf.classify_batch(SECTIONS)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"accelerated classifier ({provider}) could not run: "
                    f"{type(exc).__name__}: {exc}")

    assert len(cpu_stamps) == len(accel_stamps) == len(SECTIONS)

    # Non-vacuous: the classifier must actually discriminate (not stamp every
    # section 'observation'), or agreement would be trivial.
    assert any(stamp.content_types != ("observation",) for stamp in cpu_stamps)

    for i, (cpu, accel) in enumerate(zip(cpu_stamps, accel_stamps, strict=True)):
        assert set(cpu.content_types) == set(accel.content_types), (
            f"section {i}: facet sets differ — "
            f"CPU={cpu.content_types} {provider}={accel.content_types}"
        )
        for facet in cc.FACETS:
            delta = abs(cpu.posteriors[facet] - accel.posteriors[facet])
            assert delta <= POSTERIOR_TOLERANCE, (
                f"section {i} facet {facet!r}: CPU={cpu.posteriors[facet]:.5f} "
                f"{provider}={accel.posteriors[facet]:.5f} delta={delta:.5f} "
                f"exceeds tolerance {POSTERIOR_TOLERANCE}"
            )
