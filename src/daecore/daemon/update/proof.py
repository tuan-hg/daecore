"""One update's proof that the prepared installation really serves a recall.

After the data work and before the runtime switch, the updater starts a separate process from the
candidate. It opens the index and models as a daemon does, listens on a private loopback port over
TLS and answers one real recall through the read-only view a paused daemon uses, so ordinary admission
stays closed and the read writes nothing. Its address and credential sit in a private file in the
update's journal folder, never in the published pidfile, so no relay can reach it.

The process holds no authority. It is never the service, publishes no ``daemon.pid``, takes no startup
lease and starts no background work. Its pipe from the updater is its lifetime: it opens nothing until
the updater, having journaled its identity, writes a go line, and it exits when the pipe closes.

A failure here raises into the update's rollback. Where no search could run for a reason that says
nothing about the release, the proof does not start, and the result says so.
"""
from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import sys
import tempfile
import threading
from datetime import timedelta
from pathlib import Path

import daecore
from daecore import paths, term
from daecore.daemon.maintenance.events import measure_update_step
from daecore.relay_support import protocol
from daecore.relay_support.environment import child_environment
from daecore.relay_support.processes import process_start_token, stop_process
from daecore.runtime_use import runtime_popen
from daecore.subprocesses import no_window_kwargs
from daecore.time_utils import utc_now

HOST = '127.0.0.1'
CREDENTIAL = 'proof.pid'
SERVING_SECONDS = 600.0
CALL_SECONDS = 120.0
RETRY_SECONDS = 5
_EXIT_SECONDS = 10.0
_CREDENTIAL_FILES = (CREDENTIAL, f'.{CREDENTIAL}.publish.lock')  # The pidfile writer leaves its lock beside the file.
_QUERY = 'What was decided here, and why?'
# A recall stays useful with a part missing, so these arrive as an ordinary reply. Each one means the
# new version could not search; losing only the reranker is a designed fallback and still passes.
_SEARCH_LOST = frozenset({'corpus_embedder_unavailable', 'corpus_index_unavailable', 'memory_channel_degraded'})
_RUN = ('import sys; sys.path.insert(0, sys.argv[1]); from daecore.server import proof_process; '
        'sys.exit(proof_process.main(sys.argv[2]))')


class ProofFailed(RuntimeError):
    """The new version did not serve a real recall."""


def no_search_reason(config) -> str | None:
    """Why no real search can run on this installation, whatever the release; ``None`` when one can."""
    from daecore.assurance.integrity.breach import BreachRefusedError, BreachWatcher
    from daecore.enablement import sentinel_state
    from daecore.memory.forget import unresolved_forget_requests
    from daecore.storage.index.generations import index_exists

    if sentinel_state(scope='user') != 'enabled':
        return 'Daecore is turned off'
    if not index_exists(config.index_path):
        return 'nothing is indexed yet'
    try:
        BreachWatcher(paths.home()).assert_recall_allowed()
    except BreachRefusedError:
        return 'a security alert is blocking reads'
    # The frozen view refuses reads once a forget falls due, and the proof must end before one does.
    latest = utc_now() + timedelta(seconds=SERVING_SECONDS + CALL_SECONDS)
    if any(row.status == 'executing' or row.execute_after <= latest for row in unresolved_forget_requests(config)):
        return 'a forget request is due'
    return None


def prove(config, journal) -> None:
    """Pass only on a served recall that left the store, index and usage records unchanged."""
    from daecore.testing.crashpoints import crashpoint

    reason = no_search_reason(config)
    if reason is not None:
        term.step('skip', 'Real search', detail=f'{reason}, so no real search ran', stream=sys.stdout)
        journal.record(proof={'searched': False, 'reason': reason})
        return
    from daecore.daemon.maintenance.identity import IndexProof

    # Only these two reads share evidence. Both open and validate the
    # encrypted index. A recovery attempt starts with no prior evidence.
    index_proof = IndexProof()
    with measure_update_step('proof_identity_before', update_id=journal.id):
        before = _fingerprint(config, index_proof)
    with tempfile.TemporaryFile() as errors:
        child = _start(journal.directory, errors)
        try:
            crashpoint('update-proof-started')
            journal.record(proof_process={'pid': child.pid, 'start': process_start_token(child.pid)})
            crashpoint('update-proof-journaled')
            with contextlib.suppress(OSError):  # A process that died first is reported by the wait below.
                child.stdin.write(b'go\n')
                child.stdin.flush()
            with measure_update_step('proof_serving', update_id=journal.id):
                port = _await_serving(child, errors)
            crashpoint('update-proof-recalling')
            with measure_update_step('proof_recall', update_id=journal.id):
                _recall(port, journal.directory / CREDENTIAL)
        finally:
            _stop(child)
            _forget_credential(journal.directory)
    crashpoint('update-proof-finished')
    with measure_update_step('proof_identity_after', update_id=journal.id):
        after = _fingerprint(config, index_proof)
    if after != before:
        raise ProofFailed('the real search changed stored data')
    journal.record(proof={'searched': True}, proof_process=None)


def stop_survivor(journal) -> None:
    """Stop a proof process an interrupted updater left, by its journaled identity."""
    process = journal.state.get('proof_process')
    if process is None:
        return
    if process['start'] is not None and not stop_process(process['pid'], process['start'], timeout=_EXIT_SECONDS):
        raise RuntimeError('the process proving an earlier attempt is still running')
    _forget_credential(journal.directory)
    journal.record(proof_process=None)


def ask(url: str, credential: Path, tool: str, arguments: dict, *, timeout: float) -> dict:
    """Send one tool call as a relay does, with the address and secret ``credential`` holds.

    A paused daemon's route takes only these sessionless calls, so this answers with the one JSON-RPC
    reply, whether it carries a result or an error.
    """
    import anyio

    from daecore.daemon.ticket_auth import daemon_http_client
    from daecore.relay_support import http_transport

    frame = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': tool, 'arguments': arguments}}
    headers = http_transport.daemon_headers(frame)
    frame['params']['_meta'] = {
        'io.modelcontextprotocol/protocolVersion': headers['MCP-Protocol-Version'],
        'io.modelcontextprotocol/clientInfo': {'name': 'daecore-update', 'version': daecore.__version__},
        'io.modelcontextprotocol/clientCapabilities': {},
    }

    async def call() -> list[dict]:
        with anyio.fail_after(timeout):
            async with daemon_http_client(url, pidfile=credential) as client:
                reply = await client.post(url, json=frame, headers=headers)
                return http_transport.parse_response_body(reply.text, reply.headers.get('Content-Type', ''))

    return next((row for row in anyio.run(call) if row.get('id') == 1), {})


def recall_failure(reply: dict) -> str | None:
    """Why a recall's reply does not show a real search; ``None`` when it does.

    The packet is the reply's text, and an empty result is a real search that found nothing.
    """
    result = reply.get('result')
    if 'error' in reply or not isinstance(result, dict):
        return f'the prepared installation refused a recall: {reply.get("error", {}).get("message", "no reply")}'
    try:
        packet = json.loads(result['content'][0]['text'])
    except (KeyError, IndexError, TypeError, ValueError):
        return 'the prepared installation answered a recall with no packet'
    if result.get('isError') or not isinstance(packet, dict) or 'returned' not in packet:
        return f'the prepared installation refused a recall: {str(packet)[:200]}'
    lost = sorted({notice.get('code') for notice in packet.get('notices', ())} & _SEARCH_LOST)
    return f'the prepared installation could not search: {", ".join(lost)}' if lost else None


def _fingerprint(config, index_proof) -> tuple:
    from daecore.daemon.maintenance.identity import capture_held_identity, raw_family_sha256
    from daecore.daemon.maintenance.verification import installation_identity_sha256
    from daecore.observability import usage

    identity, store = capture_held_identity(config, proof=index_proof)
    return (
        installation_identity_sha256(identity),
        None if store is None else store.identity['whole_sha256'],
        raw_family_sha256(paths.home() / usage.FILENAME, 'tool usage'),
    )


def _start(directory: Path, errors) -> subprocess.Popen:
    env = child_environment()
    # A background rebuild would write under the fence, and this process only reads.
    return runtime_popen(
        [sys.executable, '-I', '-c', _RUN, str(Path(daecore.__file__).resolve().parents[1]), str(directory)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=env, **no_window_kwargs(),
    )


def _last_words(errors) -> str:
    errors.seek(0, 2)
    errors.seek(max(0, errors.tell() - 1000))
    return errors.read().decode('utf-8', 'replace').strip()


def _await_serving(child: subprocess.Popen, errors) -> int:
    answer: queue.SimpleQueue[bytes] = queue.SimpleQueue()
    threading.Thread(target=lambda: answer.put(child.stdout.readline()), name='daecore-proof-answer',
                     daemon=True).start()
    try:
        line = answer.get(timeout=SERVING_SECONDS)
    except queue.Empty:
        raise ProofFailed(f'the prepared installation did not start serving within {SERVING_SECONDS:.0f} seconds') from None
    if not line:
        raise ProofFailed(f'the prepared installation stopped before serving (exit {child.wait(timeout=_EXIT_SECONDS)}): '
                          f'{_last_words(errors)}')
    reply = json.loads(line)
    if 'port' not in reply:
        raise ProofFailed(f'the prepared installation could not start serving: {reply.get("failed")}')
    return reply['port']


def _recall(port: int, credential: Path) -> None:
    url = protocol.http_url(HOST, port, protocol.MCP_ROUTE)
    try:
        reply = ask(url, credential, 'recall', {'query': _QUERY, 'workspaces': 'all'}, timeout=CALL_SECONDS)
    except Exception as exc:  # noqa: BLE001 - whatever stopped the call, the prepared installation did not serve it
        raise ProofFailed(f'the prepared installation did not answer a recall: {term.reason(exc)}') from exc
    failure = recall_failure(reply)
    if failure is not None:
        raise ProofFailed(failure)


def _forget_credential(directory: Path) -> None:
    for name in _CREDENTIAL_FILES:
        (directory / name).unlink(missing_ok=True)


def _stop(child: subprocess.Popen) -> None:
    """Close the pipe the process lives on, and force it only if it outstays that."""
    with contextlib.suppress(OSError):
        child.stdin.close()
    try:
        child.wait(timeout=_EXIT_SECONDS)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=_EXIT_SECONDS)
    child.stdout.close()


__all__ = [
    'CREDENTIAL', 'HOST', 'RETRY_SECONDS', 'SERVING_SECONDS', 'CALL_SECONDS', 'ProofFailed', 'ask',
    'no_search_reason', 'prove', 'recall_failure', 'stop_survivor',
]
