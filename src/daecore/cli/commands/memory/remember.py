"""Terminal adapter for the durable remember operation."""

from __future__ import annotations

import sys
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from typing import TextIO

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import complete_memory_write
from daecore.cli.content_output import emit_content
from daecore.memory.publication import preparation_scope
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
from daecore.memory.records.remember import (
    RememberDisposition,
    RememberWriteResult,
)
from daecore.memory.records.schema import (
    content_too_long,
    validate_memory_content,
    validate_new_memory_text,
)


class _InvalidContent(ValueError):
    """New text the write refused before opening the store, reported as invalid content."""

    code = 'remember.invalid_content'


def _remember_content(argument: str | None, *, stream: TextIO | None = None) -> str:
    """Resolve direct text or bounded redirected stdin; the write checks it against the passage window."""
    if argument is not None:
        return validate_memory_content(argument)

    source = stream if stream is not None else sys.stdin
    try:
        interactive = bool(source.isatty())
    except (AttributeError, OSError):
        interactive = False
    if interactive:
        raise ValueError(
            "provide TEXT or redirect standard input; interactive input is not read"
        )

    binary = getattr(source, 'buffer', None)
    if binary is not None:
        raw = binary.read(MAX_MEMORY_CONTENT_BYTES + 1)
        if not isinstance(raw, bytes):
            raise TypeError('redirected standard input must provide bytes')
        if len(raw) > MAX_MEMORY_CONTENT_BYTES:
            raise ValueError(content_too_long(f'more than {MAX_MEMORY_CONTENT_BYTES}', MAX_MEMORY_CONTENT_BYTES))
        try:
            content = raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise ValueError('redirected standard input must be valid UTF-8') from exc
    else:
        # Injected text streams used by embedders and tests have no byte
        # buffer. Their content still reaches the same UTF-8 byte validator.
        content = source.read(MAX_MEMORY_CONTENT_BYTES + 1)
    return validate_memory_content(content)


def _emit_error(
    message: str,
    *,
    json_mode: bool,
    code: str,
    title: str,
    flow=None,
    retirement: dict | None = None,
) -> int:
    if json_mode:
        machine.emit_error(
            message,
            code=code,
            **({'retirement': retirement} if retirement is not None else {}),
        )
    elif flow is not None:
        flow.finish('failed', title=title[:1].upper() + title[1:], detail=message)
    else:
        term.step("fail", title, detail=message, stream=sys.stderr)
    return exit_codes.FAILED


def _retirement_message(state: dict) -> str:
    """Explain the refusal without offering a write the CLI cannot perform."""
    detail = f"Memory {state['id']} is retained but no longer current."
    if state.get('reason') is not None:
        detail += f" Recorded reason: {state['reason']}."
    else:
        detail += ' No retained reason is available.'
    if state.get('current_id'):
        detail += f" Its current replacement is {state['current_id']}."
    detail += ' Nothing was written. Ask your agent to inspect its history before choosing whether to use this wording again.'
    return detail


def _render_success(result: RememberWriteResult, *, json_mode: bool, flow=None, workspace=None) -> None:
    """Render the saved memory: its rows inside ``flow``, then the verdict that closes it."""
    payload = result.as_payload()
    if json_mode:
        machine.emit_success(
            payload,
        )
        return

    labels = {
        RememberDisposition.CREATED: "New memory saved",
        RememberDisposition.REAFFIRMED: "Existing memory reaffirmed",
    }
    term.step('info', 'Workspace', detail=workspace or _workspace_label(payload['workspace_id']), persistent=True,
              stream=sys.stdout)
    for warning in result.warnings:
        term.step("warn", "Remembered with degraded policy", detail=warning, stream=sys.stdout)
    flow.finish('complete', title=labels[result.disposition], detail=payload['memory_id'])


def _workspace_label(workspace_id: str | None, *, store=None) -> str:
    """The workspace a memory was saved in, as ordinary output names it; its id stays in --json."""
    if workspace_id is None:
        return 'none'
    from daecore.workspace.project_links import UNKNOWN_PROJECT, ProjectView
    from daecore.workspace.registry import load_registry_cached

    try:
        registry = load_registry_cached()
        if store is not None and registry.get(workspace_id) is None:
            return store.database.project_view(registry).label(workspace_id) or UNKNOWN_PROJECT
        return ProjectView(registry).label(workspace_id) or UNKNOWN_PROJECT
    except Exception:  # noqa: BLE001 - naming a saved memory is optional enrichment
        return UNKNOWN_PROJECT


def cmd_remember(args) -> int:
    """Keep one durable fact from direct text or redirected standard input."""
    from daecore.cli.common import shown_error
    from daecore.config import load_config
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.store import (
        MemoryStore,
        MemoryStoreLockError,
        MemoryStoreLockTimeout,
        MemoryStoreWriteError,
    )
    from daecore.workspace.registry import current_process_scope

    json_mode = bool(getattr(args, "json", False))
    try:
        content = _remember_content(getattr(args, "content", None))
    except KeyboardInterrupt:
        if json_mode:
            machine.emit_error(
                "input was interrupted; nothing was written",
                code="remember.interrupted",
            )
        else:
            term.cancelled("nothing was written", stream=sys.stderr)
        return exit_codes.INTERRUPTED
    except (TypeError, ValueError) as exc:
        return _emit_error(
            str(exc),
            json_mode=json_mode,
            code="remember.invalid_content",
            title="memory write refused",
        )
    except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
        if not json_mode:
            raise
        return _emit_error(
            str(exc),
            json_mode=True,
            code="remember.failed",
            title="memory input failed",
        )

    workspace = None

    def _write() -> RememberWriteResult:
        scope = current_process_scope()
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        config = load_config()
        try:
            checked = validate_new_memory_text(content, config=config)
        except ValueError as exc:
            raise _InvalidContent(str(exc)) from exc
        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        store = MemoryStore(config)

        def action():
            nonlocal workspace
            preparation.enter_context(preparation_scope(config, store))
            result = store.remember(
                checked,
                author=MemoryAuthor(producer_id="cli", workspace_id=scope.workspace_id if scope.resolved else None),
            )
            if not json_mode:
                workspace = _workspace_label(result.workspace_id, store=store)
            return result
        result, warning = complete_memory_write(store, action)
        return replace(result, warnings=(*result.warnings, warning)) if warning is not None else result

    # The content is read first, so the flow never runs while input is typed.
    with ExitStack() as preparation, (
        nullcontext() if json_mode else term.lifecycle('Saving a memory', stream=sys.stdout)
    ) as flow:
        try:
            with term.loading('Writing to the encrypted store', flow=flow):
                result = _write()
            if not isinstance(result, RememberWriteResult):
                raise RuntimeError("the memory writer did not return a typed result")
        except KeyboardInterrupt:
            if json_mode:
                machine.emit_error(
                    "write outcome is unknown; inspect memory before retrying",
                    code="remember.interrupted",
                )
            else:
                flow.finish('interrupted', detail="write outcome is unknown; inspect memory before retrying")
            return exit_codes.INTERRUPTED
        except (MemoryStoreLockTimeout, StoreAccessBusyError) as exc:
            return _emit_error(
                shown_error(exc, machine=json_mode),
                json_mode=json_mode,
                code="remember.store_busy",
                title="memory store busy",
                flow=flow,
            )
        except MemoryStoreLockError as exc:
            return _emit_error(
                f"{exc}; nothing was saved; run daecore doctor",
                json_mode=json_mode,
                code="remember.store_lock_failed",
                title="memory store lock failed",
                flow=flow,
            )
        except (TypeError, ValueError) as exc:
            retirement = getattr(exc, 'retirement', None)
            def refused(error=exc):
                return _emit_error(
                    _retirement_message(retirement) if retirement is not None
                    else shown_error(error, machine=json_mode),
                    json_mode=json_mode, code=getattr(error, 'code', 'remember.refused'),
                    title="memory write refused", flow=flow, retirement=retirement,
                )
            if retirement is None:
                return refused()
            return emit_content(refused, lambda: _emit_error(
                'The memory state changed before its details could be shown. Nothing was written; inspect again.',
                json_mode=json_mode, code='remember.state_changed', title='Memory write refused', flow=flow,
            ))
        except (MemoryStoreWriteError, OSError) as exc:
            return _emit_error(
                str(exc),
                json_mode=json_mode,
                code="remember.store_io_failed",
                title="memory store I/O failed",
                flow=flow,
            )
        except Exception as exc:  # noqa: BLE001 -- contracted CLI boundary
            if not json_mode:
                raise
            return _emit_error(
                str(exc),
                json_mode=True,
                code="remember.failed",
                title="memory write failed",
            )
        def unavailable():
            if json_mode:
                machine.emit_success({'disposition': result.disposition.value, 'result_availability': 'unavailable'})
            else:
                flow.finish('complete', title='Memory saved',
                            detail='Its state changed before the result could be shown; inspect the current memory.')
        emit_content(lambda: _render_success(result, json_mode=json_mode, flow=flow, workspace=workspace), unavailable)
    return exit_codes.OK


__all__ = [
    "_remember_content",
    "_render_success",
    "cmd_remember",
]
