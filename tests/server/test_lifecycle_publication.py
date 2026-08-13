"""Daemon-side evidence for a publication that did not complete.

A background rebuild can publish its generation and still fail to reconcile it
afterwards. That is not a build failure -- the generation IS served -- but it
leaves the served index knowably behind disk until a later reconcile settles it,
and an operator inspecting the daemon has no other way to learn that happened.
The CLI maps the same signal to a non-success exit; the daemon's equivalent is a
durable reindex event.

The build kernel is stubbed here: what is under test is the classification the
daemon applies to a result, not the reconcile loop that produces one.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.observability.semconv import validate_event_record
from daecore.server import lifecycle

_REASON = (
    "sources kept changing across 3 post-flip reconcile rounds; the generation "
    "stays served and its publication is recorded as incomplete"
)


@pytest.fixture
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    config = SimpleNamespace(
        index_path=tmp_path / "index.db", embedder_model="test-embedder"
    )
    monkeypatch.setattr(lifecycle, "_get_config", lambda: config)
    return config


@pytest.fixture
def _events(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr(
        "daecore.server.watcher._append_reindex_event",
        lambda ev: captured.append(ev),
        raising=False,
    )
    monkeypatch.setattr(
        "daecore.workspace.registry.load_registry", lambda: object(), raising=False
    )
    return captured


def _kernel_returns(result: dict, monkeypatch):
    monkeypatch.setattr(
        "daecore.retrieval.indexer._build_global_index_leased",
        # **_kwargs: the daemon caller marks its build preemptible
        # (yield_to_manual_priority); these tests are about publication
        # evidence, not preemption.
        lambda _config, _registry, **_kwargs: result,
        raising=False,
    )


def test_incomplete_publication_is_recorded_and_the_swap_still_stands(
    _home, _events, monkeypatch
):
    # Behavior: a build that published but could not complete its publication
    # appends exactly one durable event, and STILL reports the swap as having
    # happened -- the generation is served. Killing mutation: ignoring the key
    # (no operator-visible trace from the daemon side), or treating it as a
    # build failure and returning False (which would strand the served
    # generation as "nothing swapped" and skip the searcher reset).
    _kernel_returns(
        {"chunk_count": 41, "publication_incomplete": _REASON}, monkeypatch
    )

    swapped = lifecycle._background_rebuild_and_swap_leased()

    assert swapped is True
    assert len(_events) == 1
    assert _events[0] == {
        "kind": "error",
        "source_path": "<automatic-index-build>",
        "error": f"publication incomplete: {_REASON}",
        "inserted": 0,
        "deleted": 0,
        "unchanged": 0,
        "chunk_count": 41,
    }


def test_the_recorded_event_satisfies_the_reindex_log_schema(
    _home, _events, monkeypatch
):
    # The appender DROPS an event that fails validation, so a shape that does
    # not match the `error` schema would be silently discarded and the residual
    # this closes would still be open. Killing mutation: any field the schema
    # does not carry, or a missing required one.
    _kernel_returns(
        {"chunk_count": 7, "publication_incomplete": _REASON}, monkeypatch
    )

    lifecycle._background_rebuild_and_swap_leased()

    record = {"ts": "2026-07-18T12:00:00.000Z", **_events[0]}
    assert validate_event_record(
        "reindex_events", record, file="reindex_events.jsonl"
    ) == []


def test_a_completed_publication_appends_nothing(_home, _events, monkeypatch):
    # The ABSENCE of the key is the success signal, so a healthy build must stay
    # silent. Killing mutation: appending unconditionally, which would mark
    # every ordinary background rebuild as an error.
    _kernel_returns({"chunk_count": 41}, monkeypatch)

    swapped = lifecycle._background_rebuild_and_swap_leased()

    assert swapped is True
    assert _events == []


def test_a_degraded_projection_and_an_incomplete_publication_both_record(
    _home, _events, monkeypatch
):
    # Boundary: the two conditions are independent properties of one result --
    # a build can publish with a degraded memory projection AND fail to complete
    # its publication. Killing mutation: chaining the second check as an `elif`,
    # which would silently drop whichever condition lost the race.
    _kernel_returns(
        {
            "chunk_count": 41,
            "memory_projection_degraded": True,
            "memory_projection_error_type": "OperationalError",
            "publication_incomplete": _REASON,
        },
        monkeypatch,
    )

    lifecycle._background_rebuild_and_swap_leased()

    errors = [event["error"] for event in _events]
    assert errors == [
        "memory projection degraded: OperationalError",
        f"publication incomplete: {_REASON}",
    ]
