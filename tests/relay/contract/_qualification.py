"""Build a disposable installation using the release sandbox and the app's own host writers."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_PROVISION = """
import sys
sys.path.insert(0, sys.argv[4])
from daecore import release_install
print(release_install.published_runtime({
    'home': sys.argv[1], 'python': sys._base_executable, 'staging': sys.argv[2],
    'uv': sys.argv[3], 'mode': 'provision', 'argv': ['setup'],
}))
"""

_WRITE_HOSTS = """
import json, os, sys
from dataclasses import replace
from pathlib import Path
import daecore
from daecore.daemon import operation_hooks, runtime
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.setup import execute, plan, render

operation_hooks.install()
profile = Path(sys.argv[1])
assert Path.home().resolve() == profile.resolve()
assert Path(daecore.__file__).is_relative_to(Path(sys.prefix))
params = render.build_render_params(daecore_version=daecore.__version__, daemon_port=int(sys.argv[2]))
if sys.argv[3] == 'legacy':
    # Seed the older registration explicitly. The product no longer has a
    # transport switch and the new command must come from ordinary setup.
    from daecore.paths import relay_script_path
    with operation_scope('daecore.cli.update', initiator=Initiator.CLI):
        runtime.publish_relay(Path(sys.prefix))
    base = Path(sys._base_executable).resolve()
    program = base.with_name('pythonw.exe') if os.name == 'nt' else base
    params = replace(params, mcp_command=str(program), mcp_json_args=json.dumps([str(relay_script_path())]))
plans = plan.build_plan(enabled_hosts={host: True for host in plan.HOST_KEYS}, render_params=params)
assert all(p.enabled and not p.planning_error for p in plans), [(p.host, p.planning_error) for p in plans]
files = {p.host: [str(item.target_path) for item in p.items] for p in plans}
for paths in files.values():
    for path in paths:
        assert Path(path).resolve().is_relative_to(profile.resolve()), path
with operation_scope(INTERNAL_OPERATION_TYPES['host-configuration-mutation'], initiator=Initiator.INTERNAL):
    report = execute.apply_plans(plans)
    assert report.all_ok, report
print(json.dumps(files))
"""


def run(command, box, env):
    result = subprocess.run(command, cwd=box.workspace, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                            timeout=300, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    assert result.returncode == 0, (result.stdout[-1500:], result.stderr[-2000:])
    return result.stdout.decode('utf-8')


def install(install, box, env):
    """Use the same verified local wheel for the tool and the managed runtime."""
    from daecore import package_install

    uv = install.uv
    env.update(UV_OFFLINE='1', UV_NO_INDEX='1', UV_LINK_MODE='copy', UV_PYTHON_DOWNLOADS='never',
               UV_FIND_LINKS=install.tools.as_uri())
    run([*uv, 'tool', 'install', '--python', sys.executable, install.wheel.path], box, env)
    install.wheel.installed(box.venv_python)
    packages = box.root / 'packages'
    packages.mkdir()
    for wheel in [*install.tools.glob('*.whl'), install.wheel.path]:
        assert wheel == install.wheel.path or not wheel.name.startswith('daecore-')
        shutil.copyfile(wheel, packages / wheel.name)
    env['UV_FIND_LINKS'] = packages.as_uri()
    stage = box.root / 'stage'
    stage.mkdir()
    prepare = """
import sys
from pathlib import Path
from daecore import _handover
print(_handover._small_environment(sys.argv[1], sys._base_executable, Path(sys.argv[2]), Path.cwd()))
print(Path(_handover.__file__).parent.parent)
"""
    installer, release = run([box.venv_python, '-I', '-B', '-c', prepare, uv[0], stage], box, env).splitlines()[-2:]
    selected = run([installer, '-I', '-B', '-c', _PROVISION, box.home, stage, uv[0], release], box, env)
    target = Path(selected.splitlines()[-1])
    assert target.is_relative_to(box.home / 'runtime')
    python = package_install.runtime_executable(target, 'python')
    install.wheel.installed(python)
    run([python, '-I', '-B', '-m', 'daecore.entry', 'activate'], box, env)
    return python


def write_hosts(box, env, python, *, legacy=False):
    hermes = box.profile / ('Local/hermes' if os.name == 'nt' else '.hermes') / 'config.yaml'
    if not hermes.exists():
        hermes.parent.mkdir(parents=True, exist_ok=True)
        hermes.write_text('model: {}\n', encoding='utf-8')
    soul = hermes.with_name('SOUL.md')
    if not soul.exists():
        soul.write_text('# Existing Hermes instructions\n', encoding='utf-8')
    text = run([python, '-I', '-B', '-c', _WRITE_HOSTS, box.profile, str(box.port),
                'legacy' if legacy else 'selected'], box, env)
    return json.loads(text.splitlines()[-1])
