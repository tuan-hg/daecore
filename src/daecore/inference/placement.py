"""Prove model placement, shared by preparation and health checks."""
from __future__ import annotations

import json
import traceback
from contextlib import ExitStack
from pathlib import Path

from daecore import exception_text
from daecore._exclusive_lock import LockFault
from daecore.inference.execution import AcceleratorError, is_capacity_refusal
from daecore.inference.hardware import CPU_PROVIDER

# The CPU work an accelerated realization may borrow. ONNX Runtime keeps a
# graph's shape assembly and mask construction on CPU under Vulkan and CUDA
# alike: on both release reranker graphs it is the same 97 nodes (Concat,
# Gather, Unsqueeze, Equal, Where) over int64/bool vectors of at most five
# elements, whatever the sequence length. The proof bounds what a CPU node
# moves, not what it is called: every tensor it reads or writes must be a
# tiny integer/bool vector, or one float scalar. The scalar allowance exists
# because a graph that derives its attention scale from a dimension (the
# release classifier's DeBERTa encoder) carries that one number through
# Cast, Mul, and Sqrt on CPU beside the shape math it came from; an
# activation always has more than one element, so a float vector of any
# size still reads as provider fallback. An operator-name list would pass a
# real embedding lookup or a float Cast/Slice round trip of a whole
# activation tensor, which is exactly what a partial provider fallback looks
# like, and would refuse the harmless Range or Sub a future runtime export
# assembles a mask with. Shape and Size read a tensor's metadata; only what
# they produce is bounded.
_METADATA_ONLY_OPS = frozenset({'Shape', 'Size'})
_SHAPE_VALUE_DTYPES = frozenset({'bool', 'int32', 'int64'})
_SCALAR_VALUE_DTYPES = frozenset({'float', 'float16', 'double', 'bfloat16'})
_SHAPE_VALUE_MAX_ELEMENTS = 16


def placement_failure(
    path: Path,
    providers: tuple[str, ...] | list[str] | None = None,
) -> str | None:
    """Probe one graph in an owned process; native work cannot outlive its wait."""
    import subprocess
    import tempfile

    from daecore.inference.probe import run_python_probe

    script = (
        'import contextlib, json, sys\n'
        'from pathlib import Path\n'
        'from daecore.inference.placement import inspect_placement\n'
        'with contextlib.redirect_stdout(sys.stderr):\n'
        '    reason = inspect_placement(Path(sys.argv[1]), json.loads(sys.argv[2]), '
        'scratch_root=Path(sys.argv[3]))\n'
        'print(json.dumps({"reason": reason}))\n'
    )
    # The parent owns scratch: even a killed native process cannot strand it.
    with tempfile.TemporaryDirectory(prefix='daecore-probe-') as scratch:
        try:
            result = run_python_probe(script, arguments=(str(path), json.dumps(providers), scratch))
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError('model probe exceeded its execution deadline') from exc
        except LockFault:
            raise  # A failed lock is the operator's to repair, never a failed proof.
        except OSError as exc:
            return f'probe process unavailable: {exception_text.error_kind(exc)}'
        if result.returncode:
            return f'probe process exited with status {result.returncode}'
        try:
            payload = json.loads(result.stdout)
        except ValueError:
            return 'probe process returned invalid evidence'
        if not isinstance(payload, dict) or set(payload) != {'reason'}:
            return 'probe process returned invalid evidence'
        reason = payload['reason']
        if reason is not None and (not isinstance(reason, str) or len(reason) > 2048):
            return 'probe process returned invalid evidence'
        return reason


def inspect_placement(
    path: Path,
    providers: tuple[str, ...] | list[str] | None = None,
    *,
    scratch_root: Path | None = None,
) -> str | None:
    """Why one graph fails to prove out on ``providers``, or None when it does.

    Executes the graph with shape-compatible synthetic inputs, without
    staging. ``providers`` defaults to CPU; Doctor's probes pass the active
    profile's per-role chain so the proof covers the realized route. The
    WHOLE probe — session construction included — runs under the shared
    user-wide scheduler, so a CPU or GPU probe never overlaps a serving
    session's ``Run()``. Native ownership is reentrant within the
    owning thread. A probe that cannot run at all — a graph that will
    not open, a session that will not build — and a provider that did not
    load are reported as that rather than as misplaced work, so the message
    tells an environment fault from a placement fault.
    """
    try:
        import numpy as np
        import onnxruntime as ort

        from daecore.inference.sessions.locked_session import device_serialization

        chain = list(providers) if providers else ["CPUExecutionProvider"]
        with device_serialization(chain):
            return _execute_probe_graph(ort, np, path, chain, scratch_root=scratch_root)
    except (AcceleratorError, LockFault):
        raise  # admission was unavailable or its lock failed; no placement proof ran
    except Exception as exc:  # noqa: BLE001 - runtime and provider exceptions are the failed proof
        return f'the probe could not run: {exception_text.error_kind(exc)}'


def profiled_provider(chain: list[str]) -> str | None:
    """The accelerated lead provider whose CPU borrowing the probe must bound.

    ONNX Runtime places a graph's shape-assembly and mask nodes on CPU under
    every accelerator; the trailing CPU entry in a realization's chain
    declares that allowance. The proof below is what keeps it an allowance
    rather than a silent whole-graph fallback, so every lead provider other
    than CPU itself is profiled: an unlisted accelerator must fail the proof
    loudly, never skip it.
    """
    if chain and chain[0] != CPU_PROVIDER:
        return chain[0]
    return None


def _execute_probe_graph(ort, np, path: Path, chain: list[str], *, scratch_root=None) -> str | None:
    """Run one graph on ``chain``: None when it proves out, else the failure.

    Every fault is turned into a reason INSIDE the ``except`` clause, before
    the cleanup below runs: an in-flight traceback keeps the half-built
    native session alive, and with it the profile file ONNX Runtime opened
    at construction, which Windows will not let the temp directory drop.
    """
    unavailable, failure_reason = None, None
    with ExitStack() as work_lifetime:
        accelerated = profiled_provider(chain)
        options = None
        if accelerated is not None:
            from daecore.inference.providers import (
                ensure_cuda_ready,
                resident_session_options,
            )

            ensure_cuda_ready(chain)
            import tempfile

            profile_root = Path(work_lifetime.enter_context(
                tempfile.TemporaryDirectory(prefix='placement-', dir=scratch_root)))
            # The profile below proves CPU borrowing and provider loading directly.
            # ORT's generic copy-node warnings add no diagnosis to this probe;
            # construction/execution errors and placement failures stay visible.
            options = resident_session_options(providers=chain, log_severity_level=3)
            options.enable_profiling = True
            options.profile_file_prefix = str(
                profile_root / 'onnxruntime-profile'
            )
            if CPU_PROVIDER not in chain:
                # The serving session of a realization without a CPU allowance
                # refuses to build when any node needs CPU; the proof must be no
                # looser than that session.
                options.add_session_config_entry(
                    'session.disable_cpu_ep_fallback', '1',
                )
        from daecore.inference.memory_budget import ModelMemory
        from daecore.inference.providers import session_arguments

        memory = ModelMemory(chain[0], path)
        session = None
        profile_path = None
        try:
            try:
                # The same provider entries the serving session is built with,
                # so the proof covers the numerics the product serves.
                with memory.construction() as capacity:
                    # The CUDA pool holds the session plus what admission found
                    # free, so the probe's inference cannot reach the reserve:
                    # a probe that does not fit is refused instead.
                    limit = (None if capacity is None or capacity.available_bytes is None
                             else capacity.resident_bytes + capacity.available_bytes)
                    session = ort.InferenceSession(
                        str(path),
                        **session_arguments(chain, options=options, cuda_memory_limit_bytes=limit or None),
                    )
                if accelerated is not None:
                    # ONNX Runtime builds a working CPU session when a provider
                    # library fails to load; that is an environment fault, not
                    # misplaced work, and must not read as "no node ran on CUDA".
                    realized = list(session.get_providers())
                    if accelerated not in realized:
                        return (
                            f'{accelerated} did not load; the session fell back '
                            f'to {realized}'
                        )
                dtypes = {
                    "tensor(bool)": np.bool_,
                    "tensor(double)": np.float64,
                    "tensor(float)": np.float32,
                    "tensor(float16)": np.float16,
                    "tensor(int32)": np.int32,
                    "tensor(int64)": np.int64,
                    "tensor(uint8)": np.uint8,
                }
                inputs = {}
                for item in session.get_inputs():
                    dtype = next(
                        (value for key, value in dtypes.items() if key in item.type),
                        None,
                    )
                    if dtype is None:
                        return (
                            f'input {item.name} has the unsupported type {item.type}'
                        )
                    shape = tuple(
                        int(dimension)
                        if isinstance(dimension, int) and dimension > 0
                        else (8 if index == 1 else 1)
                        for index, dimension in enumerate(item.shape)
                    )
                    fill = 1 if "attention_mask" in item.name.casefold() else 0
                    inputs[item.name] = np.full(shape, fill, dtype=dtype)
                with memory.batch(None, inputs):
                    outputs = session.run(None, inputs)
                if accelerated is not None:
                    profile_path = Path(session.end_profiling())
                    events = json.loads(profile_path.read_text(encoding='utf-8'))
                outputs_ok = bool(outputs) and all(
                    np.asarray(output).size > 0
                    and np.isfinite(np.asarray(output, dtype=np.float64)).all()
                    for output in outputs
                )
                if not outputs_ok:
                    return 'the graph produced empty or non-finite outputs'
                if accelerated is None:
                    return None
                return _profile_placement_failure(events, accelerated)
            except Exception as exc:  # noqa: BLE001 - release native owners before reporting any failed proof
                if isinstance(exc, AcceleratorError):
                    unavailable = AcceleratorError(exc.code, provider=exc.provider, operation=exc.operation,
                                                   detail=exc.detail, fault_kind=exc.fault_kind)
                elif accelerated is not None and is_capacity_refusal(exc):
                    # The device ran out of memory for the probe: a passing
                    # shortage, never evidence that the graph cannot run.
                    unavailable = AcceleratorError('gpu_allocation_failed', provider=accelerated,
                                                   operation='placement probe',
                                                   detail=exception_text.error_kind(exc))
                else:
                    failure_reason = f'the probe could not run: {exception_text.error_kind(exc)}'
                # Chained constructor/context-manager frames can retain a native
                # profile handle through a reference cycle. Dispose them now;
                # Windows must be able to remove scratch before we return.
                pending, seen = [exc], set()
                while pending:
                    error = pending.pop()
                    if id(error) in seen:
                        continue
                    seen.add(id(error))
                    pending.extend(item for item in (error.__cause__, error.__context__) if item is not None)
                    traceback.clear_frames(error.__traceback__)
                    error.__traceback__ = error.__cause__ = error.__context__ = None
        finally:
            # The session holds its profile file open until profiling ends, and
            # Windows will not remove the directory while it is; every exit has
            # to release both or the temp directories accumulate.
            if session is not None and options is not None and profile_path is None:
                try:
                    session.end_profiling()
                except Exception:  # noqa: BLE001 - releasing the profile is best-effort; the verdict stands
                    pass
            session = None
            memory.released()
    if unavailable is not None:
        raise unavailable
    return failure_reason


def _profile_placement_failure(
    events: object, accelerated_provider: str,
) -> str | None:
    """Why a run profile fails the placement proof, or None when it passes.

    Real work must run on the accelerated provider, every CPU node must move
    only tiny integer or boolean values, and no other provider may appear: a
    third provider means the session is not the chain being proved.
    """
    if not isinstance(events, list):
        return 'the run profile is not an event list'
    accelerated_nodes = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        args = event.get('args')
        if not isinstance(args, dict):
            continue
        provider = str(args.get('provider') or '')
        op_name = str(args.get('op_name') or '')
        if not provider or not op_name:
            continue
        if provider == accelerated_provider:
            accelerated_nodes += 1
        elif provider == CPU_PROVIDER:
            failure = _cpu_node_failure(args, op_name)
            if failure is not None:
                return f'{op_name} ran on CPU {failure}'
        else:
            return f'{op_name} ran on {provider}, outside the proved chain'
    if not accelerated_nodes:
        return f'no node ran on {accelerated_provider}'
    return None


def _cpu_node_failure(args: dict[str, object], op_name: str) -> str | None:
    """Why a CPU node is more than shape bookkeeping, or None when it is not.

    A node whose profile carries no tensor metadata cannot be proved either
    way and is refused as such, so the message tells a metadata gap from a
    real activation on CPU. Integer and boolean values pass as a tiny vector;
    a float passes only as a rank-0 scalar, the shape-derived scale factor
    described above, never as a vector of any length.
    """
    fields = (
        ('output_type_shape',)
        if op_name in _METADATA_ONLY_OPS
        else ('input_type_shape', 'output_type_shape')
    )
    tensors: list[object] = []
    for field in fields:
        values = args.get(field)
        if not isinstance(values, list) or not values:
            return 'without tensor metadata'
        tensors.extend(values)
    for tensor in tensors:
        if not isinstance(tensor, dict) or len(tensor) != 1:
            return 'without tensor metadata'
        dtype, shape = next(iter(tensor.items()))
        if not isinstance(shape, list) or len(shape) > 1:
            return 'over model tensors'
        if dtype in _SCALAR_VALUE_DTYPES:
            if shape:
                return 'over model tensors'
            continue
        if dtype not in _SHAPE_VALUE_DTYPES:
            return 'over model tensors'
        elements = 1
        for dimension in shape:
            if type(dimension) is not int or dimension < 0:
                return 'over model tensors'
            elements *= dimension
        if elements > _SHAPE_VALUE_MAX_ELEMENTS:
            return 'over model tensors'
    return None
