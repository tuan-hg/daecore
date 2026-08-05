"""Length-framed stdio protocol for isolated reranker runtimes."""
from __future__ import annotations

import io
import struct
import sys

import pytest

from daecore.inference.rerank_worker_protocol import (
    PROTOCOL_SCHEMA,
    RerankWorkerClient,
    WorkerProtocolError,
    WorkerUnavailableError,
    read_frame,
    serve_worker,
    write_frame,
)


def test_frame_round_trip_preserves_newlines_without_jsonl_ambiguity() -> None:
    stream = io.BytesIO()
    payload = {
        "schema": PROTOCOL_SCHEMA,
        "type": "score",
        "request_id": "r1",
        "query": "first line\nsecond line",
        "passages": ["alpha\nbeta"],
    }

    write_frame(stream, payload)
    stream.seek(0)

    assert read_frame(stream) == payload


def test_partial_frame_fails_loudly() -> None:
    stream = io.BytesIO(struct.pack(">I", 10) + b"{}")

    with pytest.raises(WorkerProtocolError, match="truncated"):
        read_frame(stream)


def test_frame_reader_accepts_normal_short_pipe_reads() -> None:
    encoded = io.BytesIO()
    payload = {"schema": PROTOCOL_SCHEMA, "type": "shutdown", "request_id": "r1"}
    write_frame(encoded, payload)

    class _ShortReader:
        def __init__(self, data: bytes) -> None:
            self.stream = io.BytesIO(data)

        def read(self, length: int) -> bytes:
            return self.stream.read(min(length, 2))

    assert read_frame(_ShortReader(encoded.getvalue())) == payload


def test_worker_binds_profiles_and_scores_raw_text() -> None:
    requests = io.BytesIO()
    write_frame(requests, {
        "schema": PROTOCOL_SCHEMA,
        "type": "score",
        "request_id": "r1",
        "query": "query\ntext",
        "passages": ["first", "second"],
        "pad_to": 512,
    })
    write_frame(requests, {
        "schema": PROTOCOL_SCHEMA,
        "type": "shutdown",
        "request_id": "r2",
    })
    requests.seek(0)
    responses = io.BytesIO()

    class _Scorer:
        def __init__(self) -> None:
            self.calls = []

        def score(self, query, passages, *, pad_to=None):
            self.calls.append((query, passages, pad_to))
            return [0.25, 0.75]

    scorer = _Scorer()
    serve_worker(
        requests,
        responses,
        scorer,
        ranking_contract_sha256="a" * 64,
        serving_realization_sha256="b" * 64,
    )
    responses.seek(0)

    hello = read_frame(responses)
    scores = read_frame(responses)
    stopped = read_frame(responses)
    assert hello == {
        "schema": PROTOCOL_SCHEMA,
        "type": "hello",
        "ranking_contract_sha256": "a" * 64,
        "serving_realization_sha256": "b" * 64,
    }
    assert scores == {
        "schema": PROTOCOL_SCHEMA,
        "type": "scores",
        "request_id": "r1",
        "scores": [0.25, 0.75],
    }
    assert stopped["type"] == "stopped"
    assert scorer.calls == [("query\ntext", ["first", "second"], 512)]


def test_worker_exposes_the_exact_encoded_input_hash_for_qualification() -> None:
    requests = io.BytesIO()
    write_frame(requests, {
        "schema": PROTOCOL_SCHEMA,
        "type": "encoded-input-sha256",
        "request_id": "hash-1",
        "query": "query",
        "passages": ["passage"],
    })
    requests.seek(0)
    responses = io.BytesIO()

    class _Scorer:
        def encoded_input_sha256(self, query, passage):
            assert (query, passage) == ("query", "passage")
            return "c" * 64

    serve_worker(
        requests,
        responses,
        _Scorer(),
        ranking_contract_sha256="a" * 64,
        serving_realization_sha256="b" * 64,
    )
    responses.seek(0)
    read_frame(responses)  # hello

    assert read_frame(responses) == {
        "schema": PROTOCOL_SCHEMA,
        "type": "encoded-input-sha256",
        "request_id": "hash-1",
        "sha256": "c" * 64,
    }


def test_worker_rejects_more_than_the_production_candidate_ceiling() -> None:
    requests = io.BytesIO()
    write_frame(requests, {
        "schema": PROTOCOL_SCHEMA,
        "type": "score",
        "request_id": "too-many",
        "query": "query",
        "passages": ["passage"] * 51,
    })
    requests.seek(0)
    responses = io.BytesIO()

    class _Scorer:
        def score(self, query, passages, *, pad_to=None):
            raise AssertionError("invalid request reached inference")

    serve_worker(
        requests,
        responses,
        _Scorer(),
        ranking_contract_sha256="a" * 64,
        serving_realization_sha256="b" * 64,
    )
    responses.seek(0)
    read_frame(responses)  # hello
    error = read_frame(responses)

    assert error["type"] == "error"
    assert error["request_id"] == "too-many"
    assert error["code"] == "invalid-request"


def test_parent_client_runs_and_stops_a_real_stdio_worker(tmp_path) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(
        """
import hashlib
import sys
from daecore.inference.rerank_worker_protocol import serve_worker

class Scorer:
    def score(self, query, passages, *, pad_to=None):
        return [float(len(query) + len(passage)) for passage in passages]

    def encoded_input_sha256(self, query, passage):
        return hashlib.sha256((query + '\\0' + passage).encode()).hexdigest()

print('native diagnostic', file=sys.stderr)
serve_worker(
    sys.stdin.buffer,
    sys.stdout.buffer,
    Scorer(),
    ranking_contract_sha256='a' * 64,
    serving_realization_sha256='b' * 64,
)
""".lstrip(),
        encoding="utf-8",
    )

    with RerankWorkerClient(
        [sys.executable, str(worker)],
        ranking_contract_sha256="a" * 64,
        serving_realization_sha256="b" * 64,
        startup_timeout_seconds=5.0,
        request_timeout_seconds=5.0,
    ) as client:
        assert client.score("q", ["one", "three"]) == [4.0, 6.0]
        assert client.encoded_input_sha256("q", "one") == (
            __import__("hashlib").sha256(b"q\0one").hexdigest()
        )

    assert client._process.poll() == 0
    assert client._process.stdin.closed
    assert client._process.stdout.closed
    assert client._process.stderr.closed
    assert "native diagnostic" in client.stderr_tail


def test_parent_client_terminates_a_worker_that_never_sends_hello(tmp_path) -> None:
    worker = tmp_path / "stalled.py"
    worker.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    with pytest.raises(WorkerUnavailableError, match="timed out"):
        RerankWorkerClient(
            [sys.executable, str(worker)],
            ranking_contract_sha256="a" * 64,
            serving_realization_sha256="b" * 64,
            startup_timeout_seconds=0.1,
        )
