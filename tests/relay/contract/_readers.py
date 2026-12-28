"""Drive local clients through their own connection checks without sending a prompt."""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import time
from pathlib import Path

import psutil

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._helpers.processes import kill_process_tree
from tests.relay.contract._process import Host

_COMMANDS = {
    'codex': ['app-server', '--stdio'],
    'claude': ['mcp', 'list'],
    'grok': ['mcp', 'list-tools', 'daecore'],
    'opencode': ['mcp', 'list', '--pure'],
    'devin': ['--process-model', 'in-process', 'acp'],
    'antigravity': ['acp'],
    'copilot': ['--no-auto-update', '--disable-builtin-mcps', '--no-remote', '--acp'],
    'hermes': ['mcp', 'test', 'daecore'],
}
_ACP = {'antigravity', 'copilot', 'devin'}


def programs(filename):
    """Accept paths, never shell commands or extra client options."""
    assert filename and Path(filename).is_absolute(), 'pass --host-readers with an absolute JSON file path'
    readers = json.loads(Path(filename).read_text(encoding='utf-8-sig'))
    assert isinstance(readers, dict) and readers and readers.keys() <= _COMMANDS.keys()
    for host, paths in readers.items():
        assert isinstance(paths, list)
        assert len(paths) == 1 or (host == 'grok' and len(paths) == 2 and paths[1].endswith('.js'))
        assert all(Path(p).is_absolute() and Path(p).is_file() for p in paths)
        if os.name == 'nt':
            assert Path(paths[0]).suffix.lower() == '.exe'
    return readers


def _environment(box, host):
    from installation_verifier import sandbox

    proxy = 'http://127.0.0.1:1'
    env = sandbox.child_env(box)
    env.update(CI='1', DO_NOT_TRACK='1', TERM='dumb', NO_COLOR='1',
               HTTP_PROXY=proxy, HTTPS_PROXY=proxy, NO_PROXY='127.0.0.1,localhost',
               DAECORE_LAUNCHER_SPAWN_BUDGET_SEC='0', DAECORE_SPAWN_TIMEOUT='0')
    if host == 'claude':
        env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1', DISABLE_AUTOUPDATER='1',
                   CLAUDE_CODE_DISABLE_AUTO_MEMORY='1')
        # Trust only this empty, disposable workspace.
        path = box.profile / '.claude.json'
        settings = json.loads(path.read_text(encoding='utf-8'))
        settings['projects'] = {key: {'hasTrustDialogAccepted': True}
                                for key in (str(box.workspace), box.workspace.as_posix())}
        settings['hasCompletedOnboarding'] = True
        path.write_text(json.dumps(settings), encoding='utf-8')
    elif host == 'copilot':
        env.update(COPILOT_OFFLINE='true', COPILOT_AUTO_UPDATE='false', COPILOT_PROVIDER_TYPE='openai',
                   COPILOT_PROVIDER_BASE_URL=proxy + '/v1', COPILOT_MODEL='offline-test')
    elif host == 'opencode':
        env.update(OPENCODE_DISABLE_AUTOUPDATE='true', OPENCODE_DISABLE_MODELS_FETCH='true',
                   OPENCODE_DISABLE_DEFAULT_PLUGINS='true')
    elif host == 'devin':
        env.update(DEVIN_DISABLE_AUTO_UPDATE='1', DEVIN_NO_AUTO_UPDATE='1', DEVIN_DISABLE_TELEMETRY='1')
    elif host == 'hermes':
        env['HERMES_HOME'] = str(box.profile / ('Local/hermes' if os.name == 'nt' else '.hermes'))
        # Its plugin installer would run on after the check and write into the sandbox.
        env['HERMES_DISABLE_LAZY_INSTALLS'] = '1'
    return env


def prepare(box, host, command):
    """Hermes keeps its own Python environment in each Hermes home, and must download it before the offline check."""
    if host != 'hermes':
        return
    env = _environment(box, host)
    for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'HERMES_DISABLE_LAZY_INSTALLS'):
        del env[name]
    result = subprocess.run([*command, 'pm', 'repair'], cwd=box.workspace, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    assert result.returncode == 0, result.stdout[-2000:].decode('utf-8', errors='replace')


def _exchange(pipe, host, cwd, reply):
    """Advance one local session. Codex exposes a direct call that needs no model."""
    result = reply.get('result', {})
    number = reply.get('id')
    if host in _ACP:
        if number == 1 and result.get('protocolVersion'):
            pipe.send('session/new', 2, cwd=str(cwd), mcpServers=[])
        if number == 2:
            if result.get('sessionId'):
                return 'session opened'
            if host == 'antigravity' and reply.get('error', {}).get('message') == 'Authentication required':
                return 'sign-in required'
    if host == 'codex':
        if number == 1 and 'result' in reply:
            pipe.send('initialized')
            pipe.send('thread/start', 2, cwd=str(cwd), ephemeral=True, approvalPolicy='never', sandbox='read-only')
        if number == 2 and result.get('thread'):
            pipe.send('mcpServer/tool/call', 3, threadId=result['thread']['id'], server='daecore',
                      tool='health', arguments={})
        if number == 3 and result.get('content') and not result.get('isError'):
            if json.loads(result['content'][0]['text']).get('outcome') == 'healthy':
                return 'health answered'
    return None


def _exercise(process, host, box, selection, log, offset):
    from installation_verifier.managed_relay import ManagedRelay

    pipe = Host(process)
    client = {'name': 'local-test', 'version': '1'}
    if host in _ACP:
        pipe.send('initialize', 1, protocolVersion=1, clientCapabilities={}, clientInfo=client)
    elif host == 'codex':
        pipe.send('initialize', 1, clientInfo=client, capabilities={'experimentalApi': True})
    required = {'server/discover', 'tools/list'}
    if host == 'devin':
        required.remove('tools/list')
    if host == 'codex':
        required.add('tools/call')
    seen = set()
    listed = set()
    said = []
    connected = host in ('copilot', 'antigravity', 'codex')
    outcome = None
    parent = psutil.Process(process.pid)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        try:
            for child in parent.children(recursive=True):
                if child.pid not in seen and child.name().lower() in ('daecore-relay', 'daecore-relay.exe'):
                    ManagedRelay.check_process(box, selection, child.pid)
                    seen.add(child.pid)
        except psutil.NoSuchProcess:
            pass  # A client can close its pipe before the next sample.
        try:
            line = pipe.frames.get(timeout=0.05)
        except queue.Empty:
            line = b''
        if line is None:
            break
        if host not in _ACP and host != 'codex':
            # Some clients report a failed connection with a successful
            # exit code. Require their own result alongside the service log.
            text = line.decode('utf-8', errors='replace').strip()
            if text:
                said.append(text)
            if host == 'claude':
                connected |= text.startswith('daecore:') and text.endswith(' Connected')
            elif host == 'opencode':
                # The CLI can color the status word even with NO_COLOR set.
                plain = re.sub(r'\x1b\[[0-9;]*m', '', text)
                connected |= plain.endswith('daecore connected')
            elif text:
                name = text.removeprefix('- ').split()[0]
                if name in PUBLIC_MCP_TOOL_NAMES:
                    listed.add(name)
                connected = listed == set(PUBLIC_MCP_TOOL_NAMES)
            continue
        if line:
            reply = json.loads(line)
            if host == 'devin' and reply.get('method') == '_cognition.ai/output':
                info = reply.get('params', {})
                connected |= (info.get('channel') == 'MCP: daecore'
                              and info.get('message') == "MCP server 'daecore' connected successfully")
            outcome = outcome or _exchange(pipe, host, box.workspace, reply)
        if outcome and seen and connected and required <= set(log.read_text().splitlines()[offset:]):
            break
    else:
        raise AssertionError(f'{host} did not finish the connection check: {said[-20:]}')
    methods = log.read_text().splitlines()[offset:]
    assert seen and connected and required <= set(methods), (host, len(seen), methods, said[-20:])
    if host in _ACP or host == 'codex':
        assert outcome, host
    return len(seen), sorted(set(methods)), outcome or 'command completed'


def exercise(box, host, command, selection):
    """Require the actual process image and completed methods during this invocation."""
    log = box.profile / 'methods'
    log.touch(exist_ok=True)
    offset = len(log.read_text().splitlines())
    process = subprocess.Popen(
        [*command, *_COMMANDS[host]], cwd=box.workspace, env=_environment(box, host),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL if host in _ACP or host == 'codex' else subprocess.STDOUT,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    try:
        count, methods, outcome = _exercise(process, host, box, selection, log, offset)
        process.stdin.close()
        assert process.wait(timeout=15) == 0, host
        print(f'{host}: {count} relay(s), {", ".join(methods)}, {outcome}', flush=True)
    finally:
        if process.poll() is None:
            kill_process_tree(process)
