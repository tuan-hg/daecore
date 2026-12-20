"""Read back what a memory write and a search actually delivered."""
from __future__ import annotations

import time

from installation_verifier import (
    doctor_readback,
    runner,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
)

# A saved memory can be read by ID before the worker has indexed it.
# Require the marker in a ranked item, even when the first search also
# starts the daemon. Keep the elapsed wait in the qualification evidence.
PROJECTION_POLL_DEADLINE_SEC = 60.0


PROJECTION_POLL_INTERVAL_SEC = 0.5


def poll_until(
    run,
    found,
    *,
    retryable=None,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
    interval_sec: float = PROJECTION_POLL_INTERVAL_SEC,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[runner.Outcome, dict[str, object]]:
    """Return the last outcome and wait statistics, including on timeout."""
    started = clock()
    attempts = 0
    while True:
        attempts += 1
        outcome = run()
        if not outcome.accepted and (retryable is None or not retryable(outcome)):
            break
        if found(outcome):
            break
        if clock() - started >= deadline_sec:
            break
        sleep(interval_sec)
    waited_ms = round((clock() - started) * 1000.0, 3)
    return outcome, {"attempts": attempts, "waited_ms": waited_ms}


def published_index_chunks(outcome: runner.Outcome, *, predecessor: bool = False) -> int | None:
    """Verify the served index count reported by `status --json`.

    The release under test must report this release's status schema. An
    update's predecessor reports its own, usually older schema, so its count
    is accepted on the shape of the fields read here alone.
    """
    if not outcome.ok:
        return None
    payload = runner.json_object(outcome)
    if payload is None:
        return None
    inventory = payload.get('inventory')
    corpus = inventory.get('corpus') if isinstance(inventory, dict) else None
    if not isinstance(corpus, dict) or corpus.get('state') != 'available' or corpus.get('error') is not None:
        return None
    data = corpus.get('data')
    if not isinstance(data, dict) or type(data.get('generation')) is not int or data['generation'] <= 0:
        return None
    chunks = data.get('chunks')
    from daecore.status.snapshot import STATUS_SCHEMA_VERSION

    if (
        type(payload.get("schema_version")) is int
        and (predecessor or payload["schema_version"] == STATUS_SCHEMA_VERSION)
        and payload.get("ok") is True
        and type(chunks) is int
        and chunks > 0
    ):
        return chunks
    return None


def _names_memory(outcome: runner.Outcome, token: str, ranked_reference: str | None = None) -> bool:
    """Whether a delivered memory item of the answer carries the marker."""
    payload = runner.json_object(outcome)
    items = payload.get("items") if payload is not None else None
    if ranked_reference is not None:
        from installation_verifier.worker_recovery import FULLY_RANKED, search_result

        channels = payload.get('channels') if payload else None
        memory = channels.get('memory') if isinstance(channels, dict) else None
        rank, _, _ = search_result(payload)
        if (not isinstance(memory, dict) or memory.get('attempted') is not True
                or memory.get('degraded') is not False or rank not in FULLY_RANKED):
            return False
    return bool(
        outcome.accepted
        and payload is not None
        and payload.get("ok") is True
        and isinstance(items, list)
        and any(
            item.get("channel") == "memory"
            and (ranked_reference is None or item.get('reference') == ranked_reference)
            and token.casefold() in str(item.get("excerpt") or "").casefold()
            for item in items
            if isinstance(item, dict)
        )
    )


# A daemon still loading models may miss the client's health deadline.
_TRANSIENT_SEARCH_CODES = frozenset({'models_warming', 'daemon_unavailable'})


def _search_is_transient(outcome: runner.Outcome) -> bool:
    """Retry a documented temporary answer without accepting it as a read."""
    payload = runner.json_object(outcome)
    return bool(
        outcome.returncode == 1
        and payload is not None
        and payload.get('ok') is False
        and payload.get('code') in _TRANSIENT_SEARCH_CODES
        and payload.get('retryable') is True
    )


def memory_search_readback(
    drive: runner.Runner,
    *,
    token: str,
    ranked_reference: str | None = None,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
    interval_sec: float = PROJECTION_POLL_INTERVAL_SEC,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Wait for a delivered marker, optionally requiring a fully ranked match by ID."""
    outcome, waited = poll_until(
        lambda: drive.run(
            "search", token, "--type", "memory", "--json", timeout=120,
        ),
        lambda answer: _names_memory(answer, token, ranked_reference),
        retryable=_search_is_transient,
        deadline_sec=deadline_sec,
        interval_sec=interval_sec,
        clock=clock,
        sleep=sleep,
    )
    payload = runner.json_object(outcome)
    items = payload.get("items") if payload is not None else None
    return outcome, _names_memory(outcome, token, ranked_reference), {
        **outcome.receipt_evidence(operation="search"),
        "response_ok": payload.get("ok") if payload is not None else None,
        "returned_items": len(items) if isinstance(items, list) else None,
        **waited,
    }


def record_memory_readback(drive: runner.Runner, *, name: str, token: str, failure_detail: str) -> bool:
    """Record delivered memory, including the bounded startup/projection wait."""
    outcome, found, evidence = memory_search_readback(drive, token=token)
    if not found:
        drive.retain_for_diagnosis(outcome)
    runner.check(
        drive, name, found,
        passed='indexed search delivered the committed memory marker',
        failed=failure_detail,
        data=evidence,
        duration_ms=evidence['waited_ms'],
    )
    return found


def record_relevance_mapping(
    drive: runner.Runner, *, mode: str, token: str,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
) -> bool:
    """Require a real search to consume its installed runtime's measured mapping."""
    active = drive.active_runtime_python()
    probe = drive.probe_python(
        f'mode = {mode!r}\n'
        'import json\n'
        'from importlib.resources import files\n'
        'from daecore.model_ids import RERANKER_MODEL_ID\n'
        'from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS\n'
        'from daecore.retrieval.prefix_selection import CalibrationCatalog\n'
        'spec = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]\n'
        'realization = next(r for r in spec.realizations if r.realization.startswith(mode + "-"))\n'
        'runtime_sha = spec.serving_identity(realization)["sha256"]\n'
        'catalog = CalibrationCatalog.from_payload(json.loads(files("daecore").joinpath("data/rerank_calibration.json").read_text()))\n'
        'matches = [c for c in catalog.calibrations if c.binding.runtime_sha256 == runtime_sha\n'
        '           and c.binding.model_sha256 == spec.managed_bundle().manifest_sha256]\n'
        'assert len(matches) == 1, "the installed runtime has no unique measured relevance mapping"\n'
        'print(json.dumps({"calibration_id": matches[0].identity, "runtime_sha256": runtime_sha}))\n',
        python=active,
    ) if active is not None else None
    expected = runner.json_object(probe) if probe is not None and probe.ok else None
    identifier = expected.get('calibration_id') if isinstance(expected, dict) else None
    if not doctor_readback.valid_digest(identifier):
        if probe is not None:
            drive.retain_for_diagnosis(probe)
        drive.record('qualified_relevance_mapping', status=STATUS_FAILED,
                     detail='the active installed runtime could not identify its measured relevance mapping')
        return False

    def mapped(outcome):
        payload = runner.json_object(outcome) or {}
        selection = payload.get('selection') or {}
        return (_names_memory(outcome, token)
                and selection.get('calibration_id') == identifier
                and selection.get('status') in ('confident', 'low_confidence_best_available'))

    outcome, waited = poll_until(
        lambda: drive.run('search', token, '--type', 'memory', '--json', timeout=120),
        mapped, retryable=_search_is_transient, deadline_sec=deadline_sec,
    )
    passed = mapped(outcome)
    if not passed:
        drive.retain_for_diagnosis(outcome)
    payload = runner.json_object(outcome) or {}
    runner.check(
        drive, 'qualified_relevance_mapping', passed,
        passed='indexed search consumed the installed runtime-specific relevance mapping',
        failed='indexed search did not consume its installed measured mapping',
        data={**expected, 'selection': payload.get('selection'), **waited,
                       **outcome.receipt_evidence()},
        duration_ms=waited['waited_ms'],
    )
    return passed


def exact_memory_matches(payload: dict, reference: object, content: str) -> bool:
    inspection = payload.get('inspection') or {}
    record = inspection.get('record') or {}
    return bool(isinstance(reference, str) and reference and payload.get('ok') is True
                and inspection.get('id') == reference and record.get('id') == reference
                and record.get('content') == content)
