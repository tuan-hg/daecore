"""The update contract between the installed runtime and this tree.

The operator's installation runs source revision 453ace90 and will be updated
to this tree in one step. That update runs the installed runtime's probe code
inside the candidate, starts the candidate's update transaction and command
line, and reads what they write, so this tree must keep answering exactly as
453ace90 asks. The probe texts below are copied from that revision and run the
way it runs them: as code in a separate interpreter, never imported here. The
same holds for the identity values both runtimes compute for one installation,
the transaction's arguments and request fields, the environment flags it sets,
and the command forms the old runtime starts in the new one. The values in a
request and the result file the transaction writes are exercised end to end by
the installed rehearsal in ``scripts/verify_installation.py``.

Temporary by design: these pins leave once the operator's installation runs
this tree's successor.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tests.architecture import _census

# The pre-pass runtime's probes, verbatim (daemon/update.py
# validate_runtime_candidate and daemon/activation.py at 453ace90).
STATE_PROBE = (
    'from daecore.config import _load_daemon_config\n'
    'from daecore.daemon.update import '
    'validate_runtime_state_compatibility\n'
    'validate_runtime_state_compatibility(_load_daemon_config())\n'
)
SERVER_PROBE = (
    'from daecore.config import _load_daemon_config\n'
    'from mcp.server.mcpserver import MCPServer\n'
    '_load_daemon_config()\n'
    'import daecore.server as server\n'
    'assert isinstance(server.mcp, MCPServer), type(server.mcp)\n'
)
ACTIVATION_PROBE = (
    'import json\n'
    'from daecore.daemon.status import build_snapshot\n'
    'print(json.dumps(build_snapshot(), sort_keys=True))\n'
)
# The provider probe's cross-version core (inference/accelerator.py
# verify_runtime_provider at 453ace90), fixed to the provider every host has.
PROVIDER_PROBE = '\n'.join((
    'import numpy as np',
    'import onnxruntime as ort',
    'from daecore.inference import accelerator as runtime_accelerator',
    'from daecore.inference import providers as runtime_providers',
    'from onnxruntime.datasets import get_example',
    "target_provider = 'CPUExecutionProvider'",
    "discover = getattr(runtime_accelerator, 'available_provider_names', None)",
    "arguments = getattr(runtime_providers, 'session_arguments', None)",
    "assert callable(discover) and callable(arguments), 'Incomplete provider helpers'",
    'assert target_provider in discover()',
    'options = ort.SessionOptions()',
    'session_kwargs = arguments([target_provider], options=options)',
    "session = ort.InferenceSession(get_example('sigmoid.onnx'), **session_kwargs)",
    'assert session.get_providers()[0] == target_provider',
    'input_name = session.get_inputs()[0].name',
    'outputs = session.run(None, {input_name: np.zeros((3, 4, 5), dtype=np.float32)})',
    'assert outputs and np.isfinite(outputs[0]).all()',
))
# Fields the pre-pass activation check reads from the snapshot.
PREDECESSOR_SNAPSHOT_FIELDS = frozenset({
    'alive', 'health_error', 'drain_state', 'runtime_fingerprint', 'execution_profile',
})
# The predecessor refuses these drain states and accepts every other one.
PREDECESSOR_REFUSED_DRAIN_STATES = frozenset({'draining', 'drained', 'forced'})
UPDATE_PROTOCOL_REPLY = {'runtime_update_protocol': 1}
# Command forms the old runtime starts with the candidate's interpreter.
CANDIDATE_CLI_FORMS = (
    ('serve', '--host', '127.0.0.1', '--port', '8765', '--pidfile', 'daemon.pid', '--allow-remote'),
    ('refresh', '--reembed-only', '--_complete-profile-transition'),
    ('update', '--accelerator', 'cpu'),
    ('update', '--source', 'candidate-source'),
    ('restart',),
)
# Setup is parsed by its own parser, after the top-level dispatch hands it on.
CANDIDATE_SETUP_FORM = ('setup', '--refresh-templates', '--yes', '--force')
# The request keys the predecessor writes; the candidate refuses any other set.
PREDECESSOR_REQUEST_KEYS = frozenset({
    'schema', 'id', 'home', 'home_id', 'candidate', 'candidate_sha256',
    'candidate_fingerprint', 'candidate_version', 'old_runtime', 'predecessor_exe',
    'requested_mode', 'requested_source', 'explicit_accelerator', 'skip_models',
    'restart_daemon', 'new_update_state', 'cwd',
})
# Environment flags the predecessor sets on the processes it starts.
PREDECESSOR_ENVIRONMENT_FLAGS = ('DAECORE_UPDATE_CONVERGENCE', 'DAECORE_SERVE_HANDOFF')
# A journal id as the predecessor mints them: 32 lower-case hex digits.
REQUEST_ID = '0123456789abcdef' * 2


def _candidate_env(tmp_path: Path) -> dict[str, str]:
    """An interpreter environment like a candidate probe's: this source, a fresh home."""
    home = tmp_path / 'home'
    env = {
        key: os.environ[key]
        for key in (
            'SystemRoot', 'PATH', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP', 'TMPDIR',
            'LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH',
        )
        if key in os.environ
    }
    env.update({
        'PYTHONPATH': str(_census.REPO / 'src'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONIOENCODING': 'utf-8',
        'HOME': str(home),
        'USERPROFILE': str(home),
        'DAECORE_HOME': str(home / '.daecore'),
        'LOCALAPPDATA': str(tmp_path / 'local-app-data'),
        'XDG_STATE_HOME': str(tmp_path / 'xdg-state'),
        'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1',
    })
    return env


def _run(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *arguments],
        capture_output=True, text=True, timeout=180,
        cwd=str(tmp_path), env=_candidate_env(tmp_path),
    )


@pytest.mark.parametrize('probe', [STATE_PROBE, SERVER_PROBE, PROVIDER_PROBE],
                         ids=['state', 'server', 'provider'])
def test_predecessor_probes_run_in_a_candidate_interpreter(tmp_path, probe):
    completed = _run(tmp_path, '-c', probe)
    assert completed.returncode == 0, completed.stderr[-2000:]


def test_activation_snapshot_carries_the_fields_the_predecessor_reads(tmp_path):
    completed = _run(tmp_path, '-c', ACTIVATION_PROBE)
    assert completed.returncode == 0, completed.stderr[-2000:]

    snapshot = json.loads(completed.stdout)

    assert PREDECESSOR_SNAPSHOT_FIELDS <= set(snapshot)
    assert snapshot['alive'] is False


def test_snapshot_maps_a_live_daemon_reply_onto_the_read_fields(monkeypatch):
    from daecore import paths
    from daecore.daemon import pidfile, status

    home = paths.home()
    pidfile.write_pidfile(home / 'daemon.pid', pidfile.running_record(
        pid=os.getpid(), host='127.0.0.1', port=8765, started_at=1.0,
        tool_timeout_sec=None, version='0.2.0', runtime_fingerprint='a' * 32,
        python_executable=sys.executable, config=None,
        attach_token=pidfile.mint_attach_token(),
    ))
    reply = {
        'pid': os.getpid(), 'version': '0.2.0', 'runtime_fingerprint': 'b' * 32,
        'drain': {'state': 'draining'},
        'execution_profile': {'active_profile': 'cuda-hybrid.r3'},
    }
    monkeypatch.setattr(status, '_fetch_health', lambda *_args, **_kwargs: reply)

    snapshot = status.build_snapshot(daecore_home=home)

    json.dumps(snapshot)
    assert snapshot['alive'] is True
    assert snapshot['health_error'] is None
    assert snapshot['drain_state'] == 'draining'
    assert snapshot['runtime_fingerprint'] == 'b' * 32
    assert snapshot['execution_profile']['active_profile'] == 'cuda-hybrid.r3'


def test_drain_states_stay_the_ones_the_predecessor_understands():
    from daecore.daemon.drain import DrainState

    assert {state.value for state in DrainState} == PREDECESSOR_REFUSED_DRAIN_STATES | {'active'}


def test_update_transaction_answers_its_protocol_probe(tmp_path):
    # The installed runtime adds -I, which an installed candidate needs and a
    # source tree cannot use; the installed rehearsal covers that spelling.
    completed = _run(tmp_path, '-m', 'daecore.daemon.update_transaction', '--protocol')

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert json.loads(completed.stdout) == UPDATE_PROTOCOL_REPLY


@pytest.mark.parametrize(('arguments', 'refusal'), [
    ([REQUEST_ID, '1', 'start'], 'custody is no longer live'),
    ([REQUEST_ID, '1', 'start', '--defer-service-start'], 'custody is no longer live'),
    ([REQUEST_ID, '1'], 'requires a request and live parent custody'),
])
def test_update_continuation_keeps_its_argument_shape(arguments, refusal):
    """Request id, parent pid, parent start identity, and the service-start flag."""
    from daecore.daemon import update_transaction

    with pytest.raises(RuntimeError, match=refusal):
        update_transaction.main(arguments)


@pytest.mark.parametrize('defer', [False, True], ids=['restart-service', 'defer-service'])
def test_update_continuation_accepts_live_custody_from_its_arguments(tmp_path, defer):
    """The predecessor's own argv reaches the request check under live custody.

    The parent holds the update lock the way the predecessor does and names
    itself by process id and start identity; the child must accept that
    custody and then check the request id against the active handoff, which
    names another request here.
    """
    from daecore import paths
    from daecore.daemon.activation import update_lock_path
    from daecore.daemon.filelock import acquire_held_lock
    from daecore.daemon.lifecycle_gate import process_start_identity
    from daecore.daemon.update_transaction import active_path

    home = paths.home()
    home.mkdir(parents=True, exist_ok=True)
    active_path().write_text(json.dumps({
        'schema': UPDATE_PROTOCOL_REPLY['runtime_update_protocol'],
        'id': 'f' * 32, 'request_sha256': '0' * 64,
    }), encoding='utf-8')
    arguments = [
        '-u', '-m', 'daecore.daemon.update_transaction',
        REQUEST_ID, str(os.getpid()), str(process_start_identity(os.getpid())),
        *(['--defer-service-start'] if defer else []),
    ]
    env = {**_candidate_env(tmp_path), 'DAECORE_HOME': str(home), 'DAECORE_UPDATE_CONVERGENCE': '1'}

    lock = acquire_held_lock(update_lock_path(), purpose='update')
    assert lock is not None
    with lock:
        completed = subprocess.run(
            [sys.executable, *arguments], capture_output=True, text=True, timeout=180,
            cwd=str(home), env=env,
        )

    assert completed.returncode != 0
    assert 'maintenance names a different update request' in completed.stderr, completed.stderr[-2000:]


def test_update_request_keys_stay_the_predecessor_set():
    source = (_census.SRC / 'daemon' / 'update_transaction.py').read_text(encoding='utf-8')
    declared = next(
        node.value for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == '_REQUEST_KEYS' for target in node.targets)
    )

    keys = {node.value for node in ast.walk(declared) if isinstance(node, ast.Constant)}

    assert keys == PREDECESSOR_REQUEST_KEYS


@pytest.mark.parametrize('flag', PREDECESSOR_ENVIRONMENT_FLAGS)
def test_environment_flags_the_predecessor_sets_stay_registered(monkeypatch, flag):
    from daecore import envconf

    monkeypatch.setenv(flag, '1')

    assert envconf.get(flag) == '1'


@pytest.mark.parametrize('form', CANDIDATE_CLI_FORMS, ids=lambda form: form[0])
def test_cli_accepts_the_forms_the_predecessor_starts(form):
    from daecore.cli.parser import build_parser

    parsed = build_parser().parse_args(list(form))

    assert parsed.cmd == form[0]


def test_setup_accepts_the_form_the_predecessor_starts(tmp_path):
    from daecore.setup.cli import build_parser

    parsed = build_parser().parse_args(list(CANDIDATE_SETUP_FORM[1:]))
    assert parsed.refresh_templates and parsed.yes and parsed.force

    # Through the top-level command line: only the unknown flag is refused,
    # so the dispatch hands setup to that parser with every predecessor flag.
    completed = _run(tmp_path, '-m', 'daecore', *CANDIDATE_SETUP_FORM, '--no-such-option')
    assert completed.returncode == 2, completed.stderr[-2000:]
    assert 'unrecognized arguments: --no-such-option\n' in completed.stderr


def test_console_entries_stay_on_the_redirect_stub(tmp_path):
    scripts = tomllib.loads(
        (_census.REPO / 'pyproject.toml').read_text(encoding='utf-8'),
    )['project']['scripts']
    assert scripts['daecore'] == scripts['daecore-mcp'] == '_daecore_entry:main'

    completed = _run(tmp_path, '-m', 'daecore', '--version')
    assert completed.returncode == 0, completed.stderr[-2000:]


def _reference_fingerprint(package_root: Path, version: str, record: str) -> str:
    """The pre-pass runtime's fingerprint of one installed distribution."""
    digest = hashlib.sha256()
    digest.update(str(package_root).encode('utf-8', errors='surrogateescape'))
    digest.update(b'\0')
    digest.update(version.encode('utf-8', errors='surrogateescape'))
    digest.update(b'\0')
    digest.update(record.encode('utf-8', errors='surrogateescape'))
    return digest.hexdigest()[:32]


def _reference_payload_digest(package: Path) -> str:
    """The pre-pass runtime's digest of installed package bytes."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob('*')):
        if '__pycache__' in path.parts or path.suffix == '.pyc' or not path.is_file():
            continue
        name = path.relative_to(package).as_posix().encode('utf-8')
        digest.update(len(name).to_bytes(8, 'big') + name)
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _installed_runtime(root: Path) -> tuple[Path, str]:
    site = root / 'Lib' / 'site-packages'
    package = site / 'daecore'
    for relative, body in {
        '__init__.py': b'__version__ = "0.2.0"\n',
        'daemon/__init__.py': b'',
        'daemon/status.py': b'def build_snapshot():\r\n    return {}\r\n',
        'data/table.json': b'{"a": 1}',
        '__pycache__/stale.cpython-312.pyc': b'cached',
    }.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    record = 'daecore/__init__.py,sha256=abc,22\ndaecore/daemon/status.py,sha256=def,44\n'
    dist = site / 'daecore-0.2.0.dist-info'
    dist.mkdir()
    (dist / 'METADATA').write_text('Metadata-Version: 2.4\nName: daecore\nVersion: 0.2.0\n', encoding='utf-8')
    # pip writes RECORD with csv's CRLF rows; the predecessor reads it as text.
    (dist / 'RECORD').write_text(record, encoding='utf-8', newline='\r\n')
    return package.resolve(), record


def test_installed_identity_values_match_the_pre_pass_algorithm(tmp_path):
    from daecore.daemon import identity

    package, record = _installed_runtime(tmp_path / 'runtime')

    assert identity.installed_payload_sha256(tmp_path / 'runtime') == _reference_payload_digest(package)
    assert identity.runtime_fingerprint_for_install(tmp_path / 'runtime') == _reference_fingerprint(
        package, '0.2.0', record,
    )


def test_the_daemon_reports_the_fingerprint_the_predecessor_computes(monkeypatch):
    import daecore
    from daecore.daemon import identity

    class _Distribution:
        version = '0.2.0'

        @staticmethod
        def read_text(name):
            return 'daecore/__init__.py,sha256=abc,22\n' if name == 'RECORD' else None

    monkeypatch.setattr(identity.metadata, 'distribution', lambda name: _Distribution())
    identity.runtime_fingerprint.cache_clear()
    try:
        reported = identity.runtime_fingerprint()
    finally:
        identity.runtime_fingerprint.cache_clear()

    assert reported == _reference_fingerprint(
        Path(daecore.__file__).resolve().parent, '0.2.0', 'daecore/__init__.py,sha256=abc,22\n',
    )
