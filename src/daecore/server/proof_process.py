"""The separate process an update starts to prove the new version serves a recall.

It opens only what a recall reads, serves on a private loopback port through the read-only view a
paused daemon uses, and holds no authority: it is never the service, publishes no ``daemon.pid``, takes
no startup lease and starts no background work. ``daecore.daemon.update.proof`` is the updater's side.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

from daecore.daemon.update.proof import (
    CALL_SECONDS,
    CREDENTIAL,
    HOST,
    RETRY_SECONDS,
    SERVING_SECONDS,
    ProofFailed,
)
from daecore.relay_support import protocol
from daecore.relay_support.processes import process_start_token
from daecore.time_utils import utc_now


class _ProofWindow:
    """Answers the drain gate as a paused daemon's window does, for the one view this process holds.

    A paused daemon proves its fence owner on every call. Here the owner is the parent, and the pipe
    is that proof: this process dies with it.
    """

    def __init__(self, view):
        self._view = view

    def view(self):
        self._view.capability.read_time('health', now=utc_now())
        return self._view


def _capability(config, manifest):
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.memory.forget import unresolved_forget_requests
    from daecore.operations.frozen_read import FrozenReadCapability

    identity = manifest.frozen_identity
    return FrozenReadCapability(
        manifest.operation_id,
        installation_identity_sha256(identity),
        protocol.parse_time(identity.captured_at),
        min((row.execute_after for row in unresolved_forget_requests(config)), default=None),
        RETRY_SECONDS,
    )


def _serve(directory: Path, tell) -> None:
    """Open what a recall reads, then serve until the pipe closes.

    Unlike ``common_boot`` this settles no profile, finishes no removal, initializes no store and
    starts no housekeeping or watcher. Unlike ``run_daemon`` it takes no lease or lock and publishes
    nothing. The update has already converged the data, and every read below is the frozen view's.
    """
    import anyio

    from daecore import __version__
    from daecore.config import pin_daemon_config
    from daecore.daemon.attachments import AttachmentRegistry, install_registry
    from daecore.daemon.identity import runtime_fingerprint
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.pidfile import mint_attach_token, running_record, write_pidfile
    from daecore.daemon.tls import generate_identity
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.inference.model.staging import suppress_staging_progress
    from daecore.server.application import create_application
    from daecore.server.frozen_reads import FrozenReads
    from daecore.server.lifecycle import serving_lifetime
    from daecore.server.transport import serve_http

    manifest = read_maintenance_manifest()
    if manifest is None or manifest.operation_journal_id != directory.name or manifest.frozen_identity is None:
        raise ProofFailed('this process serves only inside its own update')
    secret = mint_attach_token()
    certificate, private_key = generate_identity()
    install_registry(AttachmentRegistry(keep_running=True)).install_attach_token(secret)
    with serving_lifetime() as serving:
        config = serving.config()
        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        pin_daemon_config(config)
        enforce_read_only_model_opens()
        suppress_staging_progress()
        serving.readiness.begin()
        readiness = serving.readiness.wait(SERVING_SECONDS)
        if not readiness.ready:
            raise ProofFailed(readiness.detail or 'the models did not finish loading')
        serving.prepare_frozen_reads(timeout=CALL_SECONDS)
        serving.update_window = _ProofWindow(FrozenReads.open(serving, _capability(config, manifest)))
        mcp = create_application()
        with socket.create_server((HOST, 0)) as listener:
            port = listener.getsockname()[1]
            write_pidfile(directory / CREDENTIAL, running_record(
                pid=os.getpid(), host=HOST, port=port, started_at=time.time(), version=__version__,
                runtime_fingerprint=runtime_fingerprint(), python_executable=sys.executable, config=None,
                attach_token=secret, tls_certificate=certificate, process_start_token=process_start_token(os.getpid()),
            ))
            tell(port=port)
            anyio.run(serve_http, mcp, HOST, port, threading.Event(), certificate, private_key, [listener])


def _exit_with_the_updater(pipe: int) -> None:
    os.read(pipe, 1)
    os._exit(0)


def _watch_the_pipe() -> None:
    """Die with the updater, from a copy of the pipe that is no longer a standard handle.

    A library's C runtime asks Windows about the standard handles as it loads, and that call waits
    for any read in progress on one, so a thread reading stdin would freeze the next import.
    """
    pipe = os.dup(sys.stdin.fileno())
    with open(os.devnull, 'rb') as nothing:
        os.dup2(nothing.fileno(), sys.stdin.fileno())
    threading.Thread(target=_exit_with_the_updater, args=(pipe,), name='daecore-proof-pipe', daemon=True).start()


def main(directory: str) -> int:
    """Wait for the go line, then serve until the pipe closes.

    The updater writes that line once it has journaled this process, so nothing opens before recovery
    could find it.
    """
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    from daecore import term
    from daecore.testing.crashpoints import crashpoint

    # The answer channel is this module's own; whatever a library prints must not reach it.
    channel = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')
    with open(os.devnull, 'wb') as nothing:
        os.dup2(nothing.fileno(), sys.stdout.fileno())

    def tell(**fields) -> None:
        channel.write(json.dumps(fields) + '\n')
        channel.flush()

    if not sys.stdin.buffer.readline():
        return 1
    _watch_the_pipe()
    try:
        crashpoint('update-proof-serving')
        _serve(Path(directory), tell)
    except BaseException as exc:  # noqa: BLE001 - the reason is this process's whole report
        tell(failed=term.reason(exc))
        return 1
    return 0


__all__ = ['main']
