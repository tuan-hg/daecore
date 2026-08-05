"""Length-framed stdio contract for isolated reranker runtimes."""

from __future__ import annotations

import json
import math
import os
import queue
import struct
import subprocess
import threading
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import BinaryIO

PROTOCOL_SCHEMA = "daecore.rerank-worker.v1"
MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_PASSAGES = 50
MAX_DIAGNOSTIC_PAD_TOKENS = 8192


class WorkerProtocolError(RuntimeError):
    """A frame or message violates the isolated-worker contract."""


class WorkerUnavailableError(RuntimeError):
    """The isolated runtime stopped, timed out, or rejected inference."""


def write_frame(stream: BinaryIO, payload: dict[str, object]) -> None:
    """Write one UTF-8 JSON object with a big-endian length prefix."""

    if not isinstance(payload, dict):
        raise WorkerProtocolError("worker frame payload must be an object")
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise WorkerProtocolError("worker frame is not valid JSON") from exc
    if not encoded or len(encoded) > MAX_FRAME_BYTES:
        raise WorkerProtocolError("worker frame exceeds the size limit")
    stream.write(struct.pack(">I", len(encoded)))
    stream.write(encoded)
    stream.flush()


def _read_exact(stream: BinaryIO, length: int) -> bytes:
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise WorkerProtocolError("truncated worker frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: BinaryIO) -> dict[str, object] | None:
    """Read one frame; clean EOF before a header means parent shutdown."""

    first = stream.read(1)
    if first == b"":
        return None
    header = first + _read_exact(stream, 3)
    (length,) = struct.unpack(">I", header)
    if length < 2 or length > MAX_FRAME_BYTES:
        raise WorkerProtocolError("worker frame has an invalid size")
    body = _read_exact(stream, length)
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise WorkerProtocolError("worker frame contains invalid JSON") from exc
    if not isinstance(payload, dict):
        raise WorkerProtocolError("worker frame payload must be an object")
    return payload


def _profile_sha(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _request_id(payload: dict[str, object]) -> str | None:
    value = payload.get("request_id")
    return value if isinstance(value, str) and value else None


def _error(
    output_stream: BinaryIO,
    *,
    request_id: str | None,
    code: str,
    error_type: str,
) -> None:
    write_frame(output_stream, {
        "schema": PROTOCOL_SCHEMA,
        "type": "error",
        "request_id": request_id,
        "code": code,
        "error_type": error_type,
    })


def _score_request(payload: dict[str, object]) -> tuple[str, str, list[str], int | None]:
    request_id = _request_id(payload)
    query = payload.get("query")
    passages = payload.get("passages")
    pad_to = payload.get("pad_to")
    if request_id is None:
        raise ValueError("request id is missing")
    if not isinstance(query, str):
        raise ValueError("query must be text")
    if (
        not isinstance(passages, list)
        or not 1 <= len(passages) <= MAX_PASSAGES
        or not all(isinstance(passage, str) for passage in passages)
    ):
        raise ValueError("passages exceed the production candidate boundary")
    if pad_to is not None and (
        not isinstance(pad_to, int)
        or isinstance(pad_to, bool)
        or not 1 <= pad_to <= MAX_DIAGNOSTIC_PAD_TOKENS
    ):
        raise ValueError("diagnostic padding is outside the model boundary")
    return request_id, query, list(passages), pad_to


def serve_worker(
    input_stream: BinaryIO,
    output_stream: BinaryIO,
    scorer,
    *,
    ranking_contract_sha256: str,
    serving_realization_sha256: str,
) -> None:
    """Serve score requests until the parent closes stdin or asks to stop.

    The caller owns process creation and stderr routing. This loop writes only
    protocol frames to stdout and never includes query or passage bodies in an
    error response.
    """

    contract_sha = _profile_sha(
        ranking_contract_sha256,
        "ranking contract",
    )
    serving_sha = _profile_sha(
        serving_realization_sha256,
        "serving realization",
    )
    write_frame(output_stream, {
        "schema": PROTOCOL_SCHEMA,
        "type": "hello",
        "ranking_contract_sha256": contract_sha,
        "serving_realization_sha256": serving_sha,
    })
    while True:
        payload = read_frame(input_stream)
        if payload is None:
            return
        request_id = _request_id(payload)
        if payload.get("schema") != PROTOCOL_SCHEMA:
            _error(
                output_stream,
                request_id=request_id,
                code="invalid-request",
                error_type="SchemaMismatch",
            )
            continue
        message_type = payload.get("type")
        if message_type == "shutdown":
            write_frame(output_stream, {
                "schema": PROTOCOL_SCHEMA,
                "type": "stopped",
                "request_id": request_id,
            })
            return
        if message_type not in {"score", "encoded-input-sha256"}:
            _error(
                output_stream,
                request_id=request_id,
                code="invalid-request",
                error_type="UnsupportedMessage",
            )
            continue
        try:
            request_id, query, passages, pad_to = _score_request(payload)
        except (TypeError, ValueError) as exc:
            _error(
                output_stream,
                request_id=request_id,
                code="invalid-request",
                error_type=type(exc).__name__,
            )
            continue
        if message_type == "encoded-input-sha256":
            if len(passages) != 1 or pad_to is not None:
                _error(
                    output_stream,
                    request_id=request_id,
                    code="invalid-request",
                    error_type="InvalidEncodingProbe",
                )
                continue
            try:
                encoded_sha256 = _profile_sha(
                    scorer.encoded_input_sha256(query, passages[0]),
                    "encoded input",
                )
            except Exception as exc:  # noqa: BLE001 - typed worker degradation
                _error(
                    output_stream,
                    request_id=request_id,
                    code="inference-failed",
                    error_type=type(exc).__name__,
                )
                continue
            write_frame(output_stream, {
                "schema": PROTOCOL_SCHEMA,
                "type": "encoded-input-sha256",
                "request_id": request_id,
                "sha256": encoded_sha256,
            })
            continue
        try:
            raw_scores = list(scorer.score(query, passages, pad_to=pad_to))
            if (
                len(raw_scores) != len(passages)
                or not all(
                    not isinstance(value, bool)
                    and isinstance(value, int | float)
                    and math.isfinite(float(value))
                    for value in raw_scores
                )
            ):
                raise ValueError("worker scorer returned an invalid score vector")
            scores = [float(value) for value in raw_scores]
        except Exception as exc:  # noqa: BLE001 - typed worker degradation
            _error(
                output_stream,
                request_id=request_id,
                code="inference-failed",
                error_type=type(exc).__name__,
            )
            continue
        write_frame(output_stream, {
            "schema": PROTOCOL_SCHEMA,
            "type": "scores",
            "request_id": request_id,
            "scores": scores,
        })


class RerankWorkerClient:
    """Sequential parent client for one isolated reranker subprocess.

    The worker receives no ports and inherits no query logging. Requests are
    serialized so a response can never be paired with the wrong caller. A
    timeout terminates the child, while a background stderr drain prevents a
    verbose native runtime from blocking its stdout protocol.
    """

    def __init__(
        self,
        argv: Sequence[str],
        *,
        ranking_contract_sha256: str,
        serving_realization_sha256: str,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        startup_timeout_seconds: float = 30.0,
        request_timeout_seconds: float = 30.0,
        stderr_tail_bytes: int = 64 * 1024,
    ) -> None:
        if not argv or not all(isinstance(value, str) and value for value in argv):
            raise ValueError("worker command must contain non-empty arguments")
        if min(startup_timeout_seconds, request_timeout_seconds) <= 0:
            raise ValueError("worker timeouts must be positive")
        if stderr_tail_bytes < 1:
            raise ValueError("worker stderr tail must be positive")
        self.ranking_contract_sha256 = _profile_sha(
            ranking_contract_sha256,
            "ranking contract",
        )
        self.serving_realization_sha256 = _profile_sha(
            serving_realization_sha256,
            "serving realization",
        )
        self._request_timeout_seconds = float(request_timeout_seconds)
        self._stderr_limit = int(stderr_tail_bytes)
        self._stderr_chunks: deque[bytes] = deque()
        self._stderr_size = 0
        self._stderr_lock = threading.Lock()
        self._lock = threading.Lock()
        self._closed = False
        self._stderr_thread: threading.Thread | None = None
        creationflags = (
            subprocess.CREATE_NO_WINDOW
            if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW")
            else 0
        )
        self._process = subprocess.Popen(
            list(argv),
            cwd=None if cwd is None else str(cwd),
            env=None if env is None else dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        if (
            self._process.stdin is None
            or self._process.stdout is None
            or self._process.stderr is None
        ):
            self._terminate()
            raise WorkerUnavailableError("worker pipes could not be created")
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="daecore-rerank-worker-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        try:
            hello = self._read_with_timeout(float(startup_timeout_seconds))
            if (
                hello.get("schema") != PROTOCOL_SCHEMA
                or hello.get("type") != "hello"
                or hello.get("ranking_contract_sha256")
                != self.ranking_contract_sha256
                or hello.get("serving_realization_sha256")
                != self.serving_realization_sha256
            ):
                raise WorkerProtocolError("worker hello does not match the requested profile")
        except Exception:
            self._terminate()
            raise

    def _drain_stderr(self) -> None:
        stream = self._process.stderr
        assert stream is not None
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return
            with self._stderr_lock:
                self._stderr_chunks.append(bytes(chunk))
                self._stderr_size += len(chunk)
                while self._stderr_size > self._stderr_limit and self._stderr_chunks:
                    removed = self._stderr_chunks.popleft()
                    self._stderr_size -= len(removed)

    @property
    def stderr_tail(self) -> str:
        """Return bounded native-runtime diagnostics without query content."""

        with self._stderr_lock:
            data = b"".join(self._stderr_chunks)
        return data.decode("utf-8", errors="replace")

    def _read_with_timeout(self, timeout_seconds: float) -> dict[str, object]:
        outcome: queue.Queue[object] = queue.Queue(maxsize=1)

        def _read() -> None:
            try:
                outcome.put(read_frame(self._process.stdout))
            except BaseException as exc:  # noqa: BLE001 - hand off to caller
                outcome.put(exc)

        thread = threading.Thread(target=_read, daemon=True)
        thread.start()
        try:
            value = outcome.get(timeout=timeout_seconds)
        except queue.Empty as exc:
            self._terminate()
            raise WorkerUnavailableError("reranker worker timed out") from exc
        if isinstance(value, BaseException):
            raise WorkerUnavailableError(
                f"reranker worker response failed: {type(value).__name__}"
            ) from value
        if value is None:
            raise WorkerUnavailableError(
                f"reranker worker stopped unexpectedly: {self.stderr_tail[-1000:]}"
            )
        assert isinstance(value, dict)
        return value

    def _request(self, message_type: str, **payload: object) -> dict[str, object]:
        with self._lock:
            if self._closed or self._process.poll() is not None:
                raise WorkerUnavailableError("reranker worker is not running")
            request_id = uuid.uuid4().hex
            request = {
                "schema": PROTOCOL_SCHEMA,
                "type": message_type,
                "request_id": request_id,
                **payload,
            }
            try:
                write_frame(self._process.stdin, request)
                response = self._read_with_timeout(self._request_timeout_seconds)
            except (BrokenPipeError, OSError) as exc:
                self._terminate()
                raise WorkerUnavailableError("reranker worker pipe failed") from exc
            if (
                response.get("schema") != PROTOCOL_SCHEMA
                or response.get("request_id") != request_id
            ):
                self._terminate()
                raise WorkerProtocolError("worker response identity does not match its request")
            if response.get("type") == "error":
                raise WorkerUnavailableError(
                    "reranker worker rejected inference "
                    f"({response.get('code')}:{response.get('error_type')})"
                )
            return response

    def score(
        self,
        query: str,
        passages: list[str],
        *,
        pad_to: int | None = None,
    ) -> list[float]:
        response = self._request(
            "score",
            query=query,
            passages=list(passages),
            **({"pad_to": pad_to} if pad_to is not None else {}),
        )
        scores = response.get("scores")
        if (
            response.get("type") != "scores"
            or not isinstance(scores, list)
            or len(scores) != len(passages)
            or not all(
                not isinstance(value, bool)
                and isinstance(value, int | float)
                and math.isfinite(float(value))
                for value in scores
            )
        ):
            self._terminate()
            raise WorkerProtocolError("worker returned an invalid score vector")
        return [float(value) for value in scores]

    def encoded_input_sha256(self, query: str, passage: str) -> str:
        response = self._request(
            "encoded-input-sha256",
            query=query,
            passages=[passage],
        )
        if response.get("type") != "encoded-input-sha256":
            self._terminate()
            raise WorkerProtocolError("worker returned the wrong encoding response")
        return _profile_sha(response.get("sha256"), "worker encoded input")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._process.poll() is None:
                try:
                    request_id = uuid.uuid4().hex
                    write_frame(self._process.stdin, {
                        "schema": PROTOCOL_SCHEMA,
                        "type": "shutdown",
                        "request_id": request_id,
                    })
                    response = self._read_with_timeout(2.0)
                    if (
                        response.get("type") != "stopped"
                        or response.get("request_id") != request_id
                    ):
                        raise WorkerProtocolError("worker did not acknowledge shutdown")
                except Exception:
                    self._terminate()
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._terminate()
            else:
                self._close_pipes()

    def _terminate(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2.0)
        self._close_pipes()

    def _close_pipes(self) -> None:
        for stream in (
            self._process.stdin,
            self._process.stdout,
            self._process.stderr,
        ):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass
        thread = self._stderr_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.5)

    def __enter__(self) -> RerankWorkerClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "MAX_FRAME_BYTES",
    "MAX_PASSAGES",
    "PROTOCOL_SCHEMA",
    "RerankWorkerClient",
    "WorkerProtocolError",
    "WorkerUnavailableError",
    "read_frame",
    "serve_worker",
    "write_frame",
]
