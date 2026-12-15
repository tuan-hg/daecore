"""The short-lived service launcher. It never receives MCP input or the host's pipes."""
import hashlib
import importlib.util
import json
import marshal
import math
import os
import sys
import zlib
from pathlib import Path
from urllib.parse import urlsplit


def load():
    path, digest = sys.argv[1:3]
    # This pipe belongs only to the helper. Never unmarshal bytes from a
    # host, writable cache or file. Check both digests before decoding.
    packed = sys.stdin.buffer.read()
    if hashlib.sha256(packed).hexdigest() != sys.argv[5]:
        raise ValueError('invalid helper')
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('launcher changed')
    module = {'__name__': 'relay_bootstrap', '__file__': path}
    if packed[:4] == importlib.util.MAGIC_NUMBER:
        code = marshal.loads(zlib.decompress(packed[4:]))
    else:
        code = compile(data, path, 'exec', dont_inherit=True)
    exec(code, module)
    module['capture_handoffs']()
    return module


def seconds(name, default):
    try:
        value = float(os.environ.get(name, ''))
    except ValueError:
        return default
    return max(0., value) if math.isfinite(value) else default


def plan(r):
    pointer = None if os.environ.get('DAECORE_HOME', '').strip() else r['home_pointer_path']()
    if pointer is not None:
        r['read_home_pointer_file'](pointer)
    before = pointer_stamp(pointer)
    home = r['daecore_home']()
    if r['native_home_refusal'](missing=False) is not None:
        raise ValueError('retired home')
    url, host, port, explicit = r['_resolve_daemon_url']()
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        raise ValueError('invalid endpoint')
    workspace = r['_LAUNCH_CWD']
    project = str(r['project_sentinel_path'](home, Path(workspace))) if workspace else None
    owner = profile = None
    if os.name == 'nt':
        owner = r['_identity_windows_user']()
        try:
            profile = r['_identity_windows_profile_user']()
        except OSError:
            pass
    timeout = seconds('DAECORE_SPAWN_TIMEOUT', 60.)
    budget = seconds('DAECORE_LAUNCHER_SPAWN_BUDGET_SEC', 30.)
    updating = r['_update_in_progress']()
    if before != pointer_stamp(pointer) or home != r['daecore_home']():
        raise ValueError('location changed')
    endpoint = r['endpoint_digest'](url, host, port, explicit)
    return dict(endpoint=endpoint, home=str(home), pointer=str(pointer) if pointer else None, stamp=before,
                owner=owner, profile=profile, workspace=workspace, project=project,
                explicit=explicit, host=host, port=port, tls=parsed.scheme == 'https',
                route=parsed.path + ('?' + parsed.query if parsed.query else ''),
                timeout=timeout, budget=budget, updating=updating)


def pointer_stamp(path):
    if path is not None:
        try:
            with path.open('rb') as stream:
                data = stream.read(65537)
            if len(data) > 65536:
                raise ValueError('invalid pointer')
            return hashlib.sha256(data).hexdigest()
        except FileNotFoundError:
            pass
    return None


def start(r):
    # Resolve the endpoint and recheck the operator's fences inside the same
    # process that runs the existing election, settlement and broker code.
    _, host, port, explicit = r['_resolve_daemon_url']()
    if (explicit or r['native_home_refusal'](missing=False) is not None or
            r['native_lifecycle_disabled']() or r['_update_in_progress']()):
        return False
    return r['maybe_spawn_daemon'](host, port, float(sys.argv[4]))


try:
    relay = load()
    value = start(relay) if sys.argv[3] == 'start' else plan(relay)
    print(json.dumps(value))
except Exception:  # noqa: BLE001 - never expose local identity data through a traceback
    sys.exit('Daecore could not verify the launcher or home. Run daecore doctor.')
