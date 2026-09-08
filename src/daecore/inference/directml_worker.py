"""Crash-contained DirectML session and embedder execution.

DirectML is a native execution provider. An access violation bypasses Python
exception handling, so running it inside the daemon can tear down the MCP
connection mid-call. This module keeps one spawn-based child process as the
only owner of DirectML sessions. Requests are serialized over a private pipe;
native failure closes that pipe and becomes a normal Python exception in the
daemon, where the existing role circuit breaker can degrade safely.

CPU and CUDA stay in-process. The worker is not a second daemon, owns no
authority, persists no content, and exits with its parent.
"""
from __future__ import annotations

import atexit
import multiprocessing
import threading
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROTOCOL_SCHEMA = 2
_START_TIMEOUT_SEC = 20.0
_RELEASE_TIMEOUT_SEC = 2.0
_DML_PROVIDER = "DmlExecutionProvider"


class DirectMLWorkerError(RuntimeError):
    """The isolated DirectML worker could not complete an operation."""


class DirectMLWorkerCrashed(DirectMLWorkerError):
    """The worker process exited before returning an operation result."""

    def __init__(self, *, exit_code: int | None, operation: str) -> None:
        self.exit_code = exit_code
        self.operation = operation
        detail = "unknown" if exit_code is None else str(exit_code)
        super().__init__(
            f"DirectML worker exited during {operation} (exit code {detail})"
        )


@dataclass(frozen=True, slots=True)
class _NodeArg:
    name: str
    shape: list[int | str | None]
    type: str


def _plain_shape(shape: Any) -> list[int | str | None]:
    values = list(shape) if isinstance(shape, list | tuple) else []
    return [
        value
        if value is None or isinstance(value, int | str)
        else str(value)
        for value in values
    ]


def _session_metadata(session: Any) -> dict[str, Any]:
    def nodes(values) -> list[dict[str, Any]]:
        return [
            {
                "name": str(node.name),
                "shape": _plain_shape(node.shape),
                "type": str(node.type),
            }
            for node in values
        ]

    return {
        "providers": [str(value) for value in session.get_providers()],
        "inputs": nodes(session.get_inputs()),
        "outputs": nodes(session.get_outputs()),
    }


def quantize_embedder_padding(inner: Any) -> bool:
    """Configure supported fastembed tokenizers for bounded DirectML shapes."""
    for path in ('model.tokenizer', 'tokenizer', 'model.model.tokenizer'):
        owner = inner
        try:
            attributes = path.split('.')
            for attr in attributes[:-1]:
                owner = getattr(owner, attr)
            tokenizer = getattr(owner, attributes[-1])
        except AttributeError:
            continue
        try:
            tokenizers = [tokenizer]
            query_tokenizer = getattr(owner, '_query_tokenizer', None)
            if query_tokenizer is not None:
                tokenizers.append(query_tokenizer)
            padding = [dict(tokenizer.padding or {}) for tokenizer in tokenizers]
            if any(not params or params.get('length') is not None for params in padding):
                return False
            for tokenizer, params in zip(tokenizers, padding, strict=True):
                tokenizer.enable_padding(
                    direction=str(params.get('direction') or 'right'),
                    pad_id=int(params.get('pad_id') or 0),
                    pad_type_id=int(params.get('pad_type_id') or 0),
                    pad_token=str(params.get('pad_token') or '[PAD]'),
                    pad_to_multiple_of=64,
                )
            return True
        except Exception:  # noqa: BLE001 - fixed batch cap remains the safe fallback
            return False
    return False


def _build_session_options(options: dict[str, Any]):
    import onnxruntime as ort

    from daecore.inference.providers import resident_session_options

    allowed = {
        "disable_cpu_fallback",
        "log_severity_level",
    }
    if set(options) != allowed:
        raise ValueError("DirectML session options do not match the protocol")
    severity = options["log_severity_level"]
    if severity is not None and (
        isinstance(severity, bool) or not isinstance(severity, int)
    ):
        raise ValueError("DirectML log severity must be an integer or null")
    disable_cpu = options["disable_cpu_fallback"]
    if not isinstance(disable_cpu, bool):
        raise ValueError("DirectML CPU-fallback policy must be boolean")

    session_options = resident_session_options(log_severity_level=severity)
    session_options.enable_mem_pattern = False
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if disable_cpu:
        session_options.add_session_config_entry(
            "session.disable_cpu_ep_fallback",
            "1",
        )
    return session_options


def _validate_providers(raw: Any) -> list[str]:
    if not isinstance(raw, list) or not raw or not all(
        isinstance(value, str) and value for value in raw
    ):
        raise ValueError("DirectML providers must be a non-empty string list")
    providers = list(raw)
    if providers[0] != _DML_PROVIDER:
        raise ValueError("DirectML must be the worker's lead provider")
    return providers


def _bind_session_provider(session: Any, providers: list[str]) -> None:
    """Require the requested lead and leave runtime recovery to the role owner.

    ORT can silently substitute CPU during construction and retry on CPU
    after an execution-provider failure. Neither may keep the requested
    accelerated identity. This does not prohibit qualified CPU shape nodes.
    """
    session.disable_fallback()
    actual = session.get_providers()
    if not providers or not actual or actual[0] != providers[0]:
        raise RuntimeError(
            f'Execution provider {providers[0] if providers else "<missing>"} '
            f'did not load as requested; realized providers: {actual}'
        )


def _worker_main(connection) -> None:
    sessions: dict[str, Any] = {}
    embedders: dict[str, Any] = {}
    try:
        from daecore.inference.model.assets import enforce_read_only_model_home

        enforce_read_only_model_home()
        connection.send({"schema": _PROTOCOL_SCHEMA, "kind": "ready"})
        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            request_id = message.get("request_id") if isinstance(message, dict) else None
            operation = message.get("operation") if isinstance(message, dict) else None
            if operation == "shutdown":
                return
            try:
                result = _handle_worker_request(
                    message,
                    sessions=sessions,
                    embedders=embedders,
                )
            except Exception as exc:  # noqa: BLE001 - remote boundary returns typed failure
                response = {
                    "schema": _PROTOCOL_SCHEMA,
                    "request_id": request_id,
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "detail": str(exc)[:2000],
                }
            else:
                response = {
                    "schema": _PROTOCOL_SCHEMA,
                    "request_id": request_id,
                    "ok": True,
                    "result": result,
                }
            connection.send(response)
    finally:
        sessions.clear()
        embedders.clear()
        connection.close()


def _handle_worker_request(
    message: Any,
    *,
    sessions: dict[str, Any],
    embedders: dict[str, Any],
) -> Any:
    if not isinstance(message, dict) or message.get("schema") != _PROTOCOL_SCHEMA:
        raise ValueError("DirectML worker request has an unsupported schema")
    request_id = message.get("request_id")
    if isinstance(request_id, bool) or not isinstance(request_id, int):
        raise ValueError("DirectML worker request id must be an integer")
    operation = message.get("operation")

    if operation == "create_session":
        required = {
            "schema",
            "request_id",
            "operation",
            "session_id",
            "model_path",
            "providers",
            "options",
        }
        if set(message) != required:
            raise ValueError("DirectML create-session request has unexpected fields")
        session_id = str(message["session_id"])
        if not session_id or session_id in sessions:
            raise ValueError("DirectML session id is missing or duplicated")
        model_path = Path(str(message["model_path"]))
        if not model_path.is_absolute() or model_path.suffix.casefold() != ".onnx":
            raise ValueError("DirectML session model path must name an absolute ONNX file")
        if not model_path.is_file():
            raise FileNotFoundError(f"DirectML model is missing: {model_path}")
        providers = _validate_providers(message["providers"])
        if not isinstance(message["options"], dict):
            raise ValueError("DirectML session options must be an object")
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(model_path),
            sess_options=_build_session_options(message["options"]),
            providers=providers,
        )
        _bind_session_provider(session, providers)
        sessions[session_id] = session
        return _session_metadata(session)

    if operation == "run_session":
        required = {
            "schema",
            "request_id",
            "operation",
            "session_id",
            "output_names",
            "feeds",
        }
        if set(message) != required:
            raise ValueError("DirectML run-session request has unexpected fields")
        session = sessions.get(str(message["session_id"]))
        if session is None:
            raise RuntimeError("DirectML session is no longer available")
        output_names = message["output_names"]
        if output_names is not None and not (
            isinstance(output_names, list)
            and all(isinstance(value, str) for value in output_names)
        ):
            raise ValueError("DirectML output names must be a string list or null")
        feeds = message["feeds"]
        if not isinstance(feeds, dict) or not all(
            isinstance(key, str) for key in feeds
        ):
            raise ValueError("DirectML feeds must be a string-keyed object")
        return session.run(output_names, feeds)

    if operation == "session_memory":
        required = {"schema", "request_id", "operation", "session_id", "fresh"}
        if set(message) != required or not isinstance(message["fresh"], bool):
            raise ValueError("DirectML session-memory request has unexpected fields")
        if str(message["session_id"]) not in sessions:
            raise RuntimeError("DirectML session is no longer available")
        from dataclasses import asdict

        from daecore.inference.device_memory import device_memory

        reading = device_memory(_DML_PROVIDER, max_age_seconds=0 if message["fresh"] else 2.0)
        return None if reading is None else asdict(reading)

    if operation == "release_session":
        required = {"schema", "request_id", "operation", "session_id"}
        if set(message) != required:
            raise ValueError("DirectML release-session request has unexpected fields")
        sessions.pop(str(message["session_id"]), None)
        return None

    if operation == "create_embedder":
        required = {
            "schema",
            "request_id",
            "operation",
            "embedder_id",
            "model_id",
            "providers",
            "threads",
            "specific_model_path",
        }
        if set(message) != required:
            raise ValueError("DirectML create-embedder request has unexpected fields")
        embedder_id = str(message["embedder_id"])
        if not embedder_id or embedder_id in embedders:
            raise ValueError("DirectML embedder id is missing or duplicated")
        providers = _validate_providers(message["providers"])
        threads = message["threads"]
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("DirectML embedder thread count must be positive")
        model_id = str(message["model_id"])
        specific = Path(str(message["specific_model_path"]))
        if not specific.is_absolute() or not specific.is_dir():
            raise ValueError("DirectML embedder model path must be an existing directory")
        from daecore.inference.embedding import ManagedTextEmbedding
        from daecore.inference.model.registry import get_embed_spec, open_registered_embed_model
        from daecore.paths import paths_equal

        resolved = Path(open_registered_embed_model(model_id))
        if not paths_equal(resolved, specific):
            raise RuntimeError("DirectML worker resolved a different embedder bundle")
        embedders[embedder_id] = ManagedTextEmbedding(
            get_embed_spec(model_id),
            providers=providers,
            threads=threads,
            specific_model_path=specific,
        )
        return {"providers": providers}

    if operation == "embed":
        required = {
            "schema",
            "request_id",
            "operation",
            "embedder_id",
            "texts",
            "batch_size",
            "input_role",
        }
        if set(message) != required:
            raise ValueError("DirectML embed request has unexpected fields")
        embedder = embedders.get(str(message["embedder_id"]))
        if embedder is None:
            raise RuntimeError("DirectML embedder is no longer available")
        texts = message["texts"]
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise ValueError("DirectML embed texts must be a string list")
        batch_size = message["batch_size"]
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("DirectML embed batch size must be positive")
        return list(embedder.embed(texts, batch_size=batch_size, parallel=None, input_role=message['input_role']))

    if operation == "configure_embedder_padding":
        required = {"schema", "request_id", "operation", "embedder_id"}
        if set(message) != required:
            raise ValueError("DirectML padding request has unexpected fields")
        embedder = embedders.get(str(message["embedder_id"]))
        if embedder is None:
            raise RuntimeError("DirectML embedder is no longer available")
        return quantize_embedder_padding(embedder)

    if operation == "release_embedder":
        required = {"schema", "request_id", "operation", "embedder_id"}
        if set(message) != required:
            raise ValueError("DirectML release-embedder request has unexpected fields")
        embedders.pop(str(message["embedder_id"]), None)
        return None

    raise ValueError(f"unknown DirectML worker operation: {operation!r}")


class _WorkerClient:
    def __init__(
        self,
        *,
        worker_main=_worker_main,
        start_timeout_sec: float = _START_TIMEOUT_SEC,
    ) -> None:
        self._worker_main = worker_main
        self._start_timeout_sec = float(start_timeout_sec)
        self._lock = threading.RLock()
        self._process = None
        self._connection = None
        self._request_id = 0
        self._generation = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _start_locked(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self._discard_locked(terminate=False)
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=True)
        process = context.Process(
            target=self._worker_main,
            args=(child,),
            name="daecore-directml-worker",
            daemon=True,
        )
        try:
            process.start()
        except (OSError, RuntimeError) as exc:
            parent.close()
            child.close()
            raise DirectMLWorkerError(
                f"DirectML worker could not start: {exc}"
            ) from exc
        child.close()
        self._process = process
        self._connection = parent
        if not parent.poll(self._start_timeout_sec):
            self._discard_locked(terminate=True)
            raise DirectMLWorkerError("DirectML worker did not become ready")
        try:
            ready = parent.recv()
        except (EOFError, OSError) as exc:
            exit_code = self._exit_code_locked()
            self._discard_locked(terminate=True)
            raise DirectMLWorkerCrashed(
                exit_code=exit_code,
                operation="startup",
            ) from exc
        if ready != {"schema": _PROTOCOL_SCHEMA, "kind": "ready"}:
            self._discard_locked(terminate=True)
            raise DirectMLWorkerError("DirectML worker returned an invalid ready frame")
        self._generation += 1

    def _exit_code_locked(self) -> int | None:
        process = self._process
        if process is None:
            return None
        process.join(timeout=0.2)
        return process.exitcode

    def _discard_locked(self, *, terminate: bool) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass
        if process is None:
            return
        if terminate and process.is_alive():
            process.terminate()
        process.join(timeout=2.0)
        if terminate and process.is_alive():
            process.kill()
            process.join(timeout=2.0)

    def request(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None,
        start: bool,
        generation: int | None = None,
    ) -> tuple[Any, int]:
        with self._lock:
            if start:
                self._start_locked()
            process = self._process
            connection = self._connection
            if generation is not None and generation != self._generation:
                raise DirectMLWorkerCrashed(
                    exit_code=None,
                    operation=operation,
                )
            if process is None or connection is None or not process.is_alive():
                exit_code = self._exit_code_locked()
                self._discard_locked(terminate=False)
                raise DirectMLWorkerCrashed(
                    exit_code=exit_code,
                    operation=operation,
                )
            self._request_id += 1
            request_id = self._request_id
            message = {
                "schema": _PROTOCOL_SCHEMA,
                "request_id": request_id,
                "operation": operation,
                **payload,
            }
            try:
                connection.send(message)
                if timeout_sec is not None and not connection.poll(
                    max(0.0, float(timeout_sec)),
                ):
                    self._discard_locked(terminate=True)
                    raise DirectMLWorkerError(
                        f"DirectML worker timed out during {operation}"
                    )
                response = connection.recv()
            except DirectMLWorkerError:
                raise
            except (EOFError, OSError) as exc:
                exit_code = self._exit_code_locked()
                self._discard_locked(terminate=True)
                raise DirectMLWorkerCrashed(
                    exit_code=exit_code,
                    operation=operation,
                ) from exc
            if not isinstance(response, dict) or (
                response.get("schema") != _PROTOCOL_SCHEMA
                or response.get("request_id") != request_id
                or set(response).difference({
                    "schema",
                    "request_id",
                    "ok",
                    "result",
                    "error_type",
                    "detail",
                })
            ):
                self._discard_locked(terminate=True)
                raise DirectMLWorkerError(
                    f"DirectML worker returned an invalid {operation} response"
                )
            if response.get("ok") is not True:
                error_type = str(response.get("error_type") or "RuntimeError")
                detail = str(response.get("detail") or "worker operation failed")
                raise DirectMLWorkerError(f"{error_type}: {detail}")
            return response.get("result"), self._generation

    def release(
        self,
        operation: str,
        payload: dict[str, Any],
        *,
        generation: int,
    ) -> None:
        try:
            self.request(
                operation,
                payload,
                timeout_sec=_RELEASE_TIMEOUT_SEC,
                start=False,
                generation=generation,
            )
        except DirectMLWorkerError:
            pass

    def shutdown(self) -> None:
        with self._lock:
            connection = self._connection
            process = self._process
            if connection is not None and process is not None and process.is_alive():
                try:
                    connection.send({
                        "schema": _PROTOCOL_SCHEMA,
                        "request_id": 0,
                        "operation": "shutdown",
                    })
                except OSError:
                    pass
            self._discard_locked(terminate=True)


_CLIENT = _WorkerClient()


def _request_with_one_crash_retry(
    operation: str,
    payload: dict[str, Any],
    *,
    timeout_sec: float | None,
) -> tuple[Any, int]:
    try:
        return _CLIENT.request(
            operation,
            payload,
            timeout_sec=timeout_sec,
            start=True,
        )
    except DirectMLWorkerCrashed:
        return _CLIENT.request(
            operation,
            payload,
            timeout_sec=timeout_sec,
            start=True,
        )


def _release_remote_state(
    operation: str,
    identity_key: str,
    state: dict[str, Any],
) -> None:
    identity = state.pop("identity", None)
    generation = state.pop("generation", None)
    if not isinstance(identity, str) or not isinstance(generation, int):
        return
    _CLIENT.release(
        operation,
        {identity_key: identity},
        generation=generation,
    )


class DirectMLSession:
    """InferenceSession-shaped proxy backed by the isolated worker."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        providers: list[str],
        log_severity_level: int | None = None,
        disable_cpu_fallback: bool = False,
        retry_on_crash: bool = True,
        operation_timeout_sec: float | None = None,
    ) -> None:
        self._model_path = str(Path(model_path).resolve())
        self._requested_providers = list(providers)
        self._log_severity_level = log_severity_level
        self._disable_cpu_fallback = bool(disable_cpu_fallback)
        self._retry_on_crash = bool(retry_on_crash)
        self._operation_timeout_sec = (
            None
            if operation_timeout_sec is None
            else float(operation_timeout_sec)
        )
        if (
            self._operation_timeout_sec is not None
            and self._operation_timeout_sec <= 0
        ):
            raise ValueError("DirectML operation timeout must be positive")
        self._state_lock = threading.RLock()
        self._release_state: dict[str, Any] = {}
        self._finalizer = weakref.finalize(
            self,
            _release_remote_state,
            "release_session",
            "session_id",
            self._release_state,
        )
        self._create_remote()

    def _create_remote(self) -> None:
        session_id = uuid.uuid4().hex
        payload = {
            "session_id": session_id,
            "model_path": self._model_path,
            "providers": list(self._requested_providers),
            "options": {
                "disable_cpu_fallback": self._disable_cpu_fallback,
                "log_severity_level": self._log_severity_level,
            },
        }
        if self._retry_on_crash:
            result, generation = _request_with_one_crash_retry(
                "create_session",
                payload,
                timeout_sec=self._operation_timeout_sec,
            )
        else:
            result, generation = _CLIENT.request(
                "create_session",
                payload,
                timeout_sec=self._operation_timeout_sec,
                start=True,
            )
        if not isinstance(result, dict) or set(result) != {
            "providers",
            "inputs",
            "outputs",
        }:
            raise DirectMLWorkerError("DirectML worker returned invalid session metadata")
        self._session_id = session_id
        self._generation = generation
        self._providers = tuple(str(value) for value in result["providers"])
        self._inputs = tuple(_NodeArg(**value) for value in result["inputs"])
        self._outputs = tuple(_NodeArg(**value) for value in result["outputs"])
        self._release_state.update({
            "identity": session_id,
            "generation": generation,
        })

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self) -> list[_NodeArg]:
        return list(self._inputs)

    def get_outputs(self) -> list[_NodeArg]:
        return list(self._outputs)

    def device_memory(self, *, fresh: bool = False):
        """Read the serving worker's budget, never the caller's DXGI usage.

        Like local probes this is best-effort. A dead worker is still
        surfaced by run(), where the role's one recovery policy owns it.
        """
        from daecore.inference.device_memory import DeviceMemory

        with self._state_lock:
            try:
                result, _generation = _CLIENT.request(
                    "session_memory",
                    {"session_id": self._session_id, "fresh": fresh},
                    timeout_sec=self._operation_timeout_sec,
                    start=False,
                    generation=self._generation,
                )
                return None if result is None else DeviceMemory(**result)
            except (DirectMLWorkerError, TypeError, ValueError):
                return None

    def run(self, output_names, feeds):
        with self._state_lock:
            try:
                result, _generation = self._run_remote(output_names, feeds)
            except DirectMLWorkerCrashed:
                if not self._retry_on_crash:
                    raise
                self._create_remote()
                result, _generation = self._run_remote(output_names, feeds)
        if not isinstance(result, list):
            raise DirectMLWorkerError("DirectML worker returned invalid session output")
        return result

    def _run_remote(self, output_names, feeds) -> tuple[Any, int]:
        return _CLIENT.request(
            "run_session",
            {
                "session_id": self._session_id,
                "output_names": output_names,
                "feeds": feeds,
            },
            timeout_sec=self._operation_timeout_sec,
            start=False,
            generation=self._generation,
        )

    def close(self) -> None:
        with self._state_lock:
            self._finalizer()


class DirectMLEmbedder:
    """Fastembed-shaped proxy backed by the isolated worker."""

    def __init__(
        self,
        model_id: str,
        *,
        providers: list[str],
        threads: int,
        specific_model_path: str | Path,
    ) -> None:
        self._model_id = str(model_id)
        self._requested_providers = list(providers)
        self._threads = int(threads)
        self._specific_model_path = str(Path(specific_model_path).resolve())
        self._padding_configured = False
        self._state_lock = threading.RLock()
        self._release_state: dict[str, Any] = {}
        self._finalizer = weakref.finalize(
            self,
            _release_remote_state,
            "release_embedder",
            "embedder_id",
            self._release_state,
        )
        self._create_remote()

    def _create_remote(self) -> None:
        embedder_id = uuid.uuid4().hex
        result, generation = _request_with_one_crash_retry(
            "create_embedder",
            {
                "embedder_id": embedder_id,
                "model_id": self._model_id,
                "providers": list(self._requested_providers),
                "threads": self._threads,
                "specific_model_path": self._specific_model_path,
            },
            timeout_sec=None,
        )
        if result != {"providers": self._requested_providers}:
            raise DirectMLWorkerError(
                "DirectML worker returned invalid embedder metadata"
            )
        self._embedder_id = embedder_id
        self._generation = generation
        self._release_state.update({
            "identity": embedder_id,
            "generation": generation,
        })
        if self._padding_configured:
            self._configure_padding_remote()

    def embed(self, texts, batch_size: int = 64, parallel=None, *, input_role='passage'):
        if parallel is not None:
            raise ValueError("DirectML worker embedding does not use nested workers")
        if input_role not in ('passage', 'query'):
            raise ValueError('embedding input_role must be passage or query')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('embedding batch size must be positive')
        documents = list(texts)
        with self._state_lock:
            try:
                result, _generation = self._embed_remote(documents, batch_size, input_role)
            except DirectMLWorkerCrashed:
                self._create_remote()
                result, _generation = self._embed_remote(documents, batch_size, input_role)
        if not isinstance(result, list):
            raise DirectMLWorkerError("DirectML worker returned invalid embedding output")
        yield from result

    def _embed_remote(self, documents, batch_size: int, input_role: str) -> tuple[Any, int]:
        return _CLIENT.request(
            "embed",
            {
                "embedder_id": self._embedder_id,
                "texts": documents,
                "batch_size": int(batch_size),
                "input_role": input_role,
            },
            timeout_sec=None,
            start=False,
            generation=self._generation,
        )

    def _daecore_quantize_padding(self) -> bool:
        with self._state_lock:
            try:
                result = self._configure_padding_remote()
            except DirectMLWorkerCrashed:
                self._create_remote()
                result = self._configure_padding_remote()
            self._padding_configured = bool(result)
            return self._padding_configured

    def _configure_padding_remote(self) -> Any:
        result, _generation = _CLIENT.request(
            "configure_embedder_padding",
            {"embedder_id": self._embedder_id},
            timeout_sec=None,
            start=False,
            generation=self._generation,
        )
        return result

    def close(self) -> None:
        with self._state_lock:
            self._finalizer()


def create_resident_session(
    model_path: str | Path,
    *,
    providers: list[str],
    log_severity_level: int | None = None,
    disable_cpu_fallback: bool = False,
    retry_on_crash: bool = True,
    operation_timeout_sec: float | None = None,
    cuda_memory_limit_bytes: int | None = None,
):
    """Create a resident session, isolating DirectML and keeping others local.

    ``cuda_memory_limit_bytes`` caps the CUDA arena at the device budget the
    caller planned against, so an over-budget batch is refused instead of
    silently paged (see ``providers.provider_entries``).
    """
    if providers and providers[0] == _DML_PROVIDER:
        return DirectMLSession(
            model_path,
            providers=providers,
            log_severity_level=log_severity_level,
            disable_cpu_fallback=disable_cpu_fallback,
            retry_on_crash=retry_on_crash,
            operation_timeout_sec=operation_timeout_sec,
        )

    import onnxruntime as ort

    from daecore.inference.providers import (
        provider_entries,
        resident_session_options,
    )

    options = resident_session_options(log_severity_level=log_severity_level)
    if disable_cpu_fallback:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=provider_entries(
            providers, cuda_memory_limit_bytes=cuda_memory_limit_bytes,
        ),
    )
    _bind_session_provider(session, providers)
    return session


def create_embedder(
    model_id: str,
    *,
    providers: list[str],
    threads: int,
    specific_model_path: str | Path,
):
    """Create the profile's embedder with DirectML isolated when selected."""
    if providers and providers[0] == _DML_PROVIDER:
        return DirectMLEmbedder(
            model_id,
            providers=providers,
            threads=threads,
            specific_model_path=specific_model_path,
        )
    from daecore.inference.embedding import ManagedTextEmbedding
    from daecore.inference.model.registry import get_embed_spec

    spec = get_embed_spec(model_id)
    if spec is None:
        raise ValueError(f'unregistered Daecore embedder: {model_id!r}')
    return ManagedTextEmbedding(
        spec,
        providers=[(provider, {'use_tf32': '0'}) if provider == 'CUDAExecutionProvider' else provider
                   for provider in providers],
        threads=threads,
        specific_model_path=specific_model_path,
    )


def reset_directml_worker_for_tests() -> None:
    _CLIENT.shutdown()


atexit.register(_CLIENT.shutdown)

__all__ = [
    "DirectMLEmbedder",
    "DirectMLSession",
    "DirectMLWorkerCrashed",
    "DirectMLWorkerError",
    "create_embedder",
    "create_resident_session",
    "quantize_embedder_padding",
    "reset_directml_worker_for_tests",
]
