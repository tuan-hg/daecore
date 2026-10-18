"""Capture the README example using real tools and disposable local state.

Run from the source checkout with its development environment and PYTHONPATH=src:
    python tools/readme_demo.py --models PATH_TO_PREPARED_MODELS --output OUTPUT_DIR

Model files are read-only. Existing memories, host settings and services are untouched.
The named agents are scripted MCP client roles, not model-generated conversations.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = 'Cedar preview builds publish directly to the live folder.'
CURRENT = 'Cedar preview builds run in a temporary directory.'
REASON = 'A failed build must not replace the working site.'
IMPORTED = 'Check Cedar preview builds with a smoke test before publishing.'
DOCUMENT = 'Publish Cedar preview output only after the build checks pass.'
QUERY = 'Where do Cedar preview builds run?'


def isolated_environment(sample: Path, models: Path) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith('DAECORE_')}
    env.update({
        'DAECORE_HOME': str(sample / 'home'),
        'DAECORE_MODELS_HOME': str(models),
        'DAECORE_MODELS_READ_ONLY': '1',
        'LOCALAPPDATA': str(sample / 'local-app-data'),
        'XDG_STATE_HOME': str(sample / 'state'),
        'XDG_RUNTIME_DIR': str(sample / 'runtime'),
        'PYTHONPATH': str(ROOT / 'src'),
        'PYTHONIOENCODING': 'utf-8',
        'NO_COLOR': '1',
    })
    return env


def delete_sample_key(sample: Path) -> None:
    """Remove only the disposable home's credential before its identity disappears."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.security.key_material import (
        execute_key_deletion,
        plan_key_deletion,
        revalidate_key_deletion_plan,
    )

    home = sample / 'home'
    if os.environ.get('DAECORE_HOME') != str(home) or not (sample / 'sample.json').is_file():
        raise RuntimeError('key cleanup requires the disposable sample created by this script')
    plan = plan_key_deletion(home=home)
    refusal = plan.refusal or revalidate_key_deletion_plan(plan, home=home)
    if refusal:
        raise RuntimeError(f'sample key cleanup refused: {refusal}')
    with operation_scope(INTERNAL_OPERATION_TYPES['key-material-management'], initiator=Initiator.INTERNAL):
        outcome = execute_key_deletion(plan)
    if not outcome.complete:
        raise RuntimeError(f'sample key cleanup failed: {outcome.as_dict()}')


def remove_sample(sample: Path, owned_processes: list, env: dict[str, str], models: Path, output: Path) -> None:
    """Keep the sample recoverable if either process or credential cleanup fails."""
    if any(process.is_running() for process in owned_processes):
        raise RuntimeError('a sample process is still running')
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), '--models', str(models), '--output', str(output),
         '--clean-root', str(sample)], env=env, capture_output=True, text=True, encoding='utf-8',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'sample key cleanup failed: {result.stderr}\n{result.stdout}')
    shutil.rmtree(sample)


def seed(sample: Path) -> None:
    """Run in a child process so all store handles close before cleanup."""
    home = sample / 'home'
    if os.environ.get('DAECORE_HOME') != str(home) or not (sample / 'sample.json').is_file():
        raise RuntimeError('the seed requires the disposable sample created by this script')
    from daecore.cli.parser import build_parser
    from daecore.config import load_daemon_config
    from daecore.daemon.sync_policy import replace_sync_policy
    from daecore.memory.native_import import (
        NativeMemorySource,
        import_native_memory_sources,
        refresh_native_memory_source,
    )
    from daecore.memory.native_providers import SOURCE_CODEX, provider_for_kind
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import operation_type_for_cli
    from daecore.operations.runtime import operation_scope
    from daecore.security.key_material import bootstrap_master
    from daecore.sync.consent import grant_install_sources
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    home.mkdir()
    workspace = sample / 'cedar'
    (workspace / 'docs').mkdir(parents=True)
    (workspace / 'docs' / 'previews.md').write_text('# Cedar previews\n\n' + DOCUMENT + '\n', encoding='utf-8')
    native = sample / 'native-memory'
    native.mkdir()
    (native / 'raw_memories.md').write_text('# Cedar preview checks\n\n' + IMPORTED + '\n', encoding='utf-8')
    port = json.loads((sample / 'sample.json').read_text())['port']
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n[daemon]\nkeep_running = true\n'
        f'[setup.daemon]\nport = {port}\n[query_log]\nenabled = false\n'
        '[[workspace."ws-cedar".sources]]\nname = "guides"\npath = "docs"\nrecursive = true\n',
        encoding='utf-8',
    )
    bootstrap_master(home=home)
    register_workspace(WorkspaceEntry(workspace_id='ws-cedar', display_name='Cedar', root_path=str(workspace)))
    # Only the explicitly supplied fixture can be imported. Disable automatic
    # discovery before the service starts; the real host memory is never scanned.
    replace_sync_policy(automatic=False)
    source = refresh_native_memory_source(NativeMemorySource(
        kind=SOURCE_CODEX, path=native, files=(), consent_key=provider_for_kind(SOURCE_CODEX).consent_key_base,
    ))
    with operation_scope(operation_type_for_cli(build_parser().parse_args(['sync'])), initiator=Initiator.CLI):
        grant_install_sources([source])
        report = import_native_memory_sources(load_daemon_config(), [source])
    if report.records_imported != 1 or report.errors or report.skipped:
        raise RuntimeError(f'sample import did not complete: {report}')


def command(arguments: list[str], *, env: dict[str, str], cwd: Path, timeout: int = 180) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, '-m', 'daecore.cli', *arguments], env=env, cwd=cwd,
        capture_output=True, text=True, encoding='utf-8', timeout=timeout,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{arguments[0]} failed ({result.returncode}): {result.stderr}\n{result.stdout}')
    return result


def require_sample_process(record: dict, process: subprocess.Popen, port: int, home: Path) -> None:
    import psutil

    pid = record.get('pid')
    # A Windows venv launcher owns the actual Python process as its child.
    owned = pid == process.pid or (os.name == 'nt' and isinstance(pid, int)
                                  and psutil.Process(pid).ppid() == process.pid)
    if (not owned or process.poll() is not None or record.get('port') != port
            or record.get('host') != '127.0.0.1'
            or Path(record.get('config') or '').resolve() != home / 'daecore.toml'):
        raise RuntimeError('the endpoint does not belong to the sample process and home')


async def capture(sample: Path, env: dict[str, str]) -> dict:
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from mcp.types import Implementation

    workspace = sample / 'cedar'
    parameters = StdioServerParameters(
        command=sys.executable, args=['-m', 'daecore.relay'],
        env=env, cwd=workspace,
    )

    async def call(client, name, **arguments):
        result = await client.call_tool(name, arguments)
        packet = json.loads(result.content[0].text)
        if result.is_error or 'code' in packet:
            raise RuntimeError(f'{name} refused: {packet}')
        return packet

    async with (
        Client(stdio_client(parameters), read_timeout_seconds=180,
               client_info=Implementation(name='Claude Code', version='readme-demo')) as claude,
        Client(stdio_client(parameters), read_timeout_seconds=180,
               client_info=Implementation(name='Codex', version='readme-demo')) as codex,
    ):
        saved = await call(claude, 'remember', content=OLD, model=None)
        corrected = await call(codex, 'supersede_memory', target_memory_id=saved['id'],
                               new_content=CURRENT, correction_reason=REASON, model=None)
        deadline = time.monotonic() + 180
        while True:
            recalled = await call(claude, 'recall', query=QUERY, workspaces='all')
            items = recalled.get('items', [])
            if any(item['id'] == corrected['id'] for item in items):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f'corrected memory never reached search: {recalled}')
            await asyncio.sleep(1)
        if any(item['id'] == saved['id'] for item in items):
            raise RuntimeError('recall returned the replaced memory as current')
        lookup = await asyncio.to_thread(command, ['search', QUERY, '--all', '--json'], env=env, cwd=workspace)
        inspected = await asyncio.to_thread(
            command, ['search', '--inspect', corrected['id'], '--include-bodies', '--json'], env=env, cwd=workspace,
        )
        return {'saved': saved, 'corrected': corrected, 'recalled': recalled,
                'search': json.loads(lookup.stdout), 'inspection': json.loads(inspected.stdout)}


def transcript(result: dict) -> str:
    """Select real response fields, refusing an incomplete example."""
    saved, corrected = result['saved'], result['corrected']
    search, inspection = result['search'], result['inspection']
    detail = inspection['inspection']
    old_id = detail['lineage']['replacement_of']
    if (not search['ok'] or not inspection['ok'] or saved['outcome'] != 'created'
            or corrected['outcome'] != 'replaced' or not old_id.startswith(saved['id'])
            or detail['record']['content'] != CURRENT
            or detail['expanded_bodies'][old_id] != OLD
            or detail['lineage']['correction']['reason'] != REASON):
        raise RuntimeError('the captured responses do not demonstrate the intended correction')
    recalled = next(item for item in result['recalled']['items'] if item['id'] == corrected['id'])
    if recalled['content'] != CURRENT or not recalled.get('corrected'):
        raise RuntimeError('recall did not return the corrected record')
    rows = search['items']
    expected = {'owned_memory': CURRENT, 'imported_memory': IMPORTED, 'corpus': DOCUMENT}
    if (len(rows) != 3 or {item['kind'] for item in rows} != set(expected)
            or any(expected[item['kind']] not in item['excerpt'].splitlines() for item in rows)):
        raise RuntimeError('search did not return saved memory, imported memory and a document')
    lines = [
        'Claude Code · remember', f'  "{OLD}"', f'  created: {saved["id"]}', '',
        f'Codex · supersede_memory({saved["id"]})', f'  "{CURRENT}"', f'  reason: {REASON}',
        f'  replacement: {corrected["id"]}', '',
        f'Claude Code · recall("{search["request"]["query"]}")',
        f'  "{recalled["content"]}"', f'  corrected: {str(recalled["corrected"]).lower()}', '',
        f'$ daecore search "{search["request"]["query"]}" --all --json',
    ]
    for item in rows:
        body = [line for line in item['excerpt'].splitlines() if line.strip() and not line.startswith('#')]
        lines.append(f'  {item["kind"]}: ' + ' '.join(body))
    lines += [
        f'  selection: {search["selection"]["status"]}; reranker: {search["ranking"]["reranker_state"]}', '',
        f'$ daecore search --inspect {corrected["id"]} --include-bodies --json',
        f'  previous: {detail["expanded_bodies"][old_id]}',
        f'  current:  {detail["record"]["content"]}',
        f'  reason:   {detail["lineage"]["correction"]["reason"]}',
    ]
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True, help='existing, prepared Daecore model directory')
    parser.add_argument('--output', type=Path, required=True, help='directory for the captured sample')
    parser.add_argument('--seed-root', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--clean-root', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed_root:
        seed(args.seed_root)
        return
    if args.clean_root:
        delete_sample_key(args.clean_root)
        return
    models = args.models.resolve(strict=True)
    if not models.is_dir():
        parser.error('--models must be a directory')
    args.output.mkdir(parents=True, exist_ok=True)
    sample = Path(tempfile.mkdtemp(prefix='daecore-readme-')).resolve()
    try:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        (sample / 'sample.json').write_text(json.dumps({'port': port}), encoding='utf-8')
        env = isolated_environment(sample, models)
        print('Preparing disposable sample state.', flush=True)
        prepared = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), '--models', str(models), '--output', str(args.output),
             '--seed-root', str(sample)], env=env, capture_output=True, text=True, encoding='utf-8',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if prepared.returncode:
            raise RuntimeError(f'sample preparation failed: {prepared.stderr}\n{prepared.stdout}')
        print('Building the sample index with automatic source discovery off.', flush=True)
        command(['refresh', '--all'], env=env, cwd=sample / 'cedar')
        with (args.output / 'daemon.log').open('w', encoding='utf-8') as log:
            import psutil

            process = subprocess.Popen(
                [sys.executable, '-m', 'daecore.cli', 'serve', '--host', '127.0.0.1', '--port', str(port)],
                env=env, cwd=sample / 'cedar', stdout=log, stderr=log,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            owned = [psutil.Process(process.pid)]
            try:
                deadline = time.monotonic() + 90
                pidfile = sample / 'home' / 'daemon.pid'
                while not pidfile.is_file():
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('sample service did not start; see daemon.log')
                    time.sleep(.1)
                require_sample_process(json.loads(pidfile.read_text(encoding='utf-8')), process, port, sample / 'home')
                owned.extend(owned[0].children(recursive=True))
                print('Verified the sample service; capturing real MCP and CLI calls.', flush=True)
                result = asyncio.run(capture(sample, env))
                (args.output / 'capture.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
                (args.output / 'transcript.txt').write_text(transcript(result), encoding='utf-8')
            finally:
                if owned[0].is_running():
                    owned.extend(owned[0].children(recursive=True))
                if process.poll() is None:
                    try:
                        require_sample_process(json.loads(pidfile.read_text(encoding='utf-8')),
                                               process, port, sample / 'home')
                        command(['disable'], env=env, cwd=sample / 'cedar', timeout=60)
                        process.wait(timeout=30)
                    finally:
                        # Never send a shutdown to an unverified endpoint.
                        # Process handles retain identity even if a PID is reused.
                        for child in reversed(owned):
                            try:
                                child.terminate()
                            except psutil.NoSuchProcess:
                                pass
                        _, alive = psutil.wait_procs(owned, timeout=30)
                        if alive:
                            raise RuntimeError('a sample process did not stop')
        remove_sample(sample, owned, env, models, args.output)
        print('Capture complete; sample processes, credentials and temporary state removed.', flush=True)
    except BaseException:
        print(f'Sample preserved for inspection and cleanup: {sample}', file=sys.stderr)
        raise


if __name__ == '__main__':
    main()
