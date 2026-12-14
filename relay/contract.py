"""Export the generated Python relay's wire constants at build time."""
import hashlib
import importlib.util
import json
import marshal
import sys
import zlib
from pathlib import Path

bundle = Path(__file__).resolve().parents[1] / 'src' / 'daecore' / 'relay.py'
source = bundle.read_bytes()
code = compile(source, str(bundle), 'exec', dont_inherit=True)
relay = {'__name__': 'relay_contract', '__file__': str(bundle)}
exec(code, relay)
packed = importlib.util.MAGIC_NUMBER + zlib.compress(marshal.dumps(code))
Path(sys.argv[1]).with_name('launcher.bin').write_bytes(packed)
python = Path(sys._base_executable).absolute()
if sys.platform == 'win32' and python.with_name('pythonw.exe').is_file():
    python = python.with_name('pythonw.exe')
strings = {
    'PYTHON': str(python),
    'BUNDLE': str(bundle),
    'DIGEST': hashlib.sha256(source).hexdigest(),
    'PACKED_DIGEST': hashlib.sha256(packed).hexdigest(),
}
# Only read constants. The build must never inspect a user's installation.
for key in (
    'HEALTH_ROUTE', 'ATTACH_ROUTE_CHALLENGE', 'ATTACH_ROUTE_ACQUIRE',
    'ATTACH_ROUTE_RENEW', 'ATTACH_ROUTE_RELEASE', 'ATTACH_ROUTE_READY', 'CWD_META_KEY',
    'EPISODE_META_KEY', 'TOOL_TIMEOUT_META_KEY', 'PIDFILE_NAME', 'SENTINEL_FILENAME',
    'UNAUTHENTICATED_KIND', 'DRAIN_REFUSAL_ERROR', 'LIFECYCLE_MAINTENANCE_KIND',
    'PIDFILE_STATE_RUNNING', 'PIDFILE_STATE_DRAINING', 'TICKET_VERSION',
    'TURNED_OFF_NOTICE', 'UPDATE_LOCK_NAME', 'SET_ASIDE_MARKER_NAME', 'UPDATE_WINDOW_CAPABILITY',
    '_SUBSCRIPTION_META_KEY', '_MCP_PROTOCOL_VERSION', '_DAEMON_MCP_PROTOCOL_VERSION',
    '_UNAVAILABLE_INSTRUCTIONS', '_DISCOVER_ID_PREFIX', '_ANSWER_LABEL', '_CLIENT_TICKET_LABEL',
):
    value = relay[key]
    strings[key.lstrip('_')] = value.decode('ascii') if isinstance(value, bytes) else value
with Path(sys.argv[1]).open('w', encoding='utf-8', newline='\n') as output:
    for key, value in strings.items():
        print(f'pub const {key}: &str = {json.dumps(value, ensure_ascii=False)};', file=output)
    nonce = '0123456789abcdef' * 2
    answer = relay['challenge_answer']('fixture', nonce, 116)
    ticket = relay['ticket_from_challenge']('fixture', nonce, answer)
    assert ticket is not None
    for key, value in [('NONCE', nonce), ('ANSWER', answer), ('TICKET', ticket)]:
        print(f'#[cfg(test)] pub const TEST_{key}: &str = "{value}";', file=output)
    for key in (
        'RELAY_PROTOCOL_VERSION', 'PIDFILE_SCHEMA', 'MAX_INFLIGHT_REQUESTS', 'UPDATE_WINDOW_VERSION',
        'TOOL_TIMEOUT_SEC', 'TOOL_RESPONSE_TIMEOUT_SEC', '_ATTACH_CONTROL_TIMEOUT_SEC',
        '_ATTACH_RELEASE_TIMEOUT_SEC', '_ATTACH_SPAWN_ATTEMPT_LIMIT', '_HANDSHAKE_START_WAIT_SEC',
    ):
        value = relay[key]
        assert int(value) == value
        print(f'pub const {key.lstrip("_")}: u64 = {int(value)};', file=output)
