"""Read back what a memory write and a search actually delivered."""
from __future__ import annotations

import json
import time

from installation_verifier import (
    doctor_readback,
    runner,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_PASSED,
)

# A memory write commits the canonical record and its projection obligation;
# the daemon's outbox drainer projects it into the served index afterwards,
# which costs one embedding. When no daemon is running, the first search
# also spawns the demand-lived daemon (16 to 19 seconds on the reference
# host) and is answered while that drainer is still working: the record then
# sits in the answer's ``pending`` sidecar, not in its items. A search issued
# in that window is not a lost record, so a readback polls until a delivered
# item names the marker and reports what it waited.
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
    """Repeat ``run()`` until ``found(outcome)`` holds or the deadline passes.

    Returns the last outcome with ``{attempts, waited_ms}``; the caller
    decides the step from that outcome, so a marker that never appears still
    fails with the last output retained. ``found`` must read the structured
    answer rather than the raw text: a search echoes its own query and lists
    an acknowledged but unprojected write in its ``pending`` sidecar, so the
    marker's presence somewhere in the output proves nothing.
    """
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


def published_index_chunks(outcome: runner.Outcome) -> int | None:
    """Verify the served index count reported by `status --json`."""
    if not outcome.ok:
        return None
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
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
        and payload["schema_version"] == STATUS_SCHEMA_VERSION
        and payload.get("ok") is True
        and type(chunks) is int
        and chunks > 0
    ):
        return chunks
    return None


def search_payload(outcome: runner.Outcome) -> dict | None:
    """The parsed ``search --json`` answer, or None when there is none."""
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _names_memory(outcome: runner.Outcome, token: str) -> bool:
    """Whether a delivered memory item of the answer carries the marker."""
    payload = search_payload(outcome)
    items = payload.get("items") if payload is not None else None
    return bool(
        outcome.accepted
        and payload is not None
        and payload.get("ok") is True
        and isinstance(items, list)
        and any(
            item.get("channel") == "memory"
            and token.casefold() in str(item.get("excerpt") or "").casefold()
            for item in items
            if isinstance(item, dict)
        )
    )


# Temporary answers from a daemon that is starting: models still warming, or a
# daemon that could not prove itself in time, as when warm-up delays its health
# answer past the client's two-second check.
_TRANSIENT_SEARCH_CODES = frozenset({'models_warming', 'daemon_unavailable'})


def _search_is_transient(outcome: runner.Outcome) -> bool:
    """Retry a documented temporary answer without accepting it as a read."""
    payload = search_payload(outcome)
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
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
    interval_sec: float = PROJECTION_POLL_INTERVAL_SEC,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Read one exact memory body through the retained public search surface.

    The read polls until a delivered memory item names the marker, so an
    answer given while the daemon's outbox drainer is still projecting the
    write, or while the demand-lived daemon the search spawned is still
    booting, keeps asking instead of failing on the ``pending`` sidecar.
    """
    outcome, waited = poll_until(
        lambda: drive.run(
            "search", token, "--type", "memory", "--json", timeout=120,
        ),
        lambda answer: _names_memory(answer, token),
        retryable=_search_is_transient,
        deadline_sec=deadline_sec,
        interval_sec=interval_sec,
        clock=clock,
        sleep=sleep,
    )
    payload = search_payload(outcome)
    items = payload.get("items") if payload is not None else None
    return outcome, _names_memory(outcome, token), {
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
    drive.record(name, status=STATUS_PASSED if found else STATUS_FAILED,
                 detail='indexed search delivered the committed memory marker' if found else failure_detail,
                 data=evidence, duration_ms=evidence['waited_ms'])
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
    expected = search_payload(probe) if probe is not None and probe.ok else None
    identifier = expected.get('calibration_id') if isinstance(expected, dict) else None
    if not isinstance(identifier, str) or doctor_readback.SHA256.fullmatch(identifier) is None:
        if probe is not None:
            drive.retain_for_diagnosis(probe)
        drive.record('qualified_relevance_mapping', status=STATUS_FAILED,
                     detail='the active installed runtime could not identify its measured relevance mapping')
        return False

    def mapped(outcome):
        payload = search_payload(outcome) or {}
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
    payload = search_payload(outcome) or {}
    drive.record('qualified_relevance_mapping', status=STATUS_PASSED if passed else STATUS_FAILED,
                 detail='indexed search consumed the installed runtime-specific relevance mapping' if passed
                 else 'indexed search did not consume its installed measured mapping',
                 data={**expected, 'selection': payload.get('selection'), **waited,
                       **outcome.receipt_evidence()}, duration_ms=waited['waited_ms'])
    return passed


def exact_memory_matches(payload: dict, reference: object, content: str) -> bool:
    inspection = payload.get('inspection') or {}
    record = inspection.get('record') or {}
    return bool(isinstance(reference, str) and reference and payload.get('ok') is True
                and inspection.get('id') == reference and record.get('id') == reference
                and record.get('content') == content)
