"""Export the generated Python relay's wire constants and Windows label at build time."""
import hashlib
import importlib.util
import json
import marshal
import sys
import tomllib
import zlib
from pathlib import Path

crate = Path(__file__).resolve().parent
package = tomllib.loads((crate / 'Cargo.toml').read_text(encoding='utf-8'))['package']
metadata = package['metadata']['daecore']
exported = 'snapshot' in metadata
relative = 'mcp_relay.py' if exported else '../src/daecore/relay.py'
print(f'cargo:rerun-if-changed={relative}')
bundle = crate / relative
source = bundle.read_bytes()
digest = hashlib.sha256(source).hexdigest()
if exported and digest != metadata['snapshot']['sha256']:
    raise ValueError('exported launcher differs from the pinned source')
# The code object's filename travels inside the compressed program. Only
# __file__ at execution time should name an actual installation.
code = compile(source, 'mcp_relay.py', 'exec', dont_inherit=True)
relay = {'__name__': 'relay_contract', '__file__': str(bundle)}
exec(code, relay)
if sys.platform == 'win32':
    print('cargo:rerun-if-changed=src/windows.rc')
    template = (crate / 'src/windows.rc').read_text(encoding='ascii')
    version = package['version']
    resource = template.format(
        product=relay['WINDOWS_SERVICE'], description=relay['WINDOWS_CONNECTION'],
        filename=package['name'] + '.exe', version=version,
        numbers=version.partition('-')[0].partition('+')[0].replace('.', ',') + ',0',
    )
    Path(sys.argv[1]).with_name('relay.rc').write_text(resource, encoding='ascii')
packed = importlib.util.MAGIC_NUMBER + zlib.compress(marshal.dumps(code))
Path(sys.argv[1]).with_name('launcher.bin').write_bytes(packed)
strings = {
    'DIGEST': digest,
    'PACKED_DIGEST': hashlib.sha256(packed).hexdigest(),
}
# Only read constants. The build must never inspect a user's installation.
for key in (
    'HEALTH_ROUTE', 'ATTACH_ROUTE_CHALLENGE', 'ATTACH_ROUTE_ACQUIRE',
    'ATTACH_ROUTE_RENEW', 'ATTACH_ROUTE_RELEASE', 'ATTACH_ROUTE_READY', 'CWD_META_KEY',
    'EPISODE_META_KEY', 'PROGRAM_META_KEY', 'TOOL_TIMEOUT_META_KEY', 'PIDFILE_NAME', 'SENTINEL_FILENAME',
    'UNAUTHENTICATED_KIND', 'DRAIN_REFUSAL_ERROR', 'LIFECYCLE_MAINTENANCE_KIND',
    'PIDFILE_STATE_RUNNING', 'PIDFILE_STATE_DRAINING', 'TICKET_VERSION',
    'TURNED_OFF_NOTICE', 'UPDATE_LOCK_NAME', 'SET_ASIDE_MARKER_NAME', 'UPDATE_WINDOW_CAPABILITY',
    '_SUBSCRIPTION_META_KEY', '_MCP_PROTOCOL_VERSION', '_DAEMON_MCP_PROTOCOL_VERSION',
    '_UNAVAILABLE_INSTRUCTIONS', '_DISCOVER_ID_PREFIX', '_ANSWER_LABEL', '_CLIENT_TICKET_LABEL',
    'RUNS_AGAIN_TOOL', 'RUNS_AGAIN_ARGUMENT',
):
    value = relay[key]
    strings[key.lstrip('_')] = value.decode('ascii') if isinstance(value, bytes) else value
# The fields of each refusal the relay gives itself, as the JSON text of its error's `data`.
for code in ('turned_off', 'maintenance_active', 'not_ready', 'not_answered', 'invalid_request', 'wrong_service'):
    strings[code.upper()] = json.dumps(relay['refusal_fields'](code))
strings['NOT_ANSWERED_RUNS_AGAIN'] = json.dumps(relay['refusal_fields']('not_answered', answers=relay['LOOK_FIRST']))
with Path(sys.argv[1]).open('w', encoding='utf-8', newline='\n') as output:
    print(f'pub const LAUNCHER_SIZE: u64 = {len(source)};', file=output)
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
        '_ATTACH_RELEASE_TIMEOUT_SEC', '_ATTACH_SPAWN_ATTEMPT_LIMIT', '_HANDSHAKE_START_WAIT_SEC', 'RETRY_AFTER_MS',
    ):
        value = relay[key]
        assert int(value) == value
        print(f'pub const {key.lstrip("_")}: u64 = {int(value)};', file=output)
    print(f'pub const MCP_TOOL_MAINTENANCE_ERROR_CODE: i32 = {relay["MCP_TOOL_MAINTENANCE_ERROR_CODE"]};', file=output)
