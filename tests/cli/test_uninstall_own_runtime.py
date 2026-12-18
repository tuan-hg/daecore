"""Uninstall finishes after it deletes the folder its own code runs from.

With no launcher waiting outside the runtime, the process removes the runtime it was started from
and only then writes the note that lets a later setup find the kept memory. A module first
imported after the removal is already gone, so each one that work needs has to be loaded before.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

from tests._helpers.processes import PROCESS_START
from tests.e2e._drill_harness import SRC, describe, drill_env, result

_DRIVER = r'''
import json, sys
from pathlib import Path

import daecore
from daecore.setup.uninstall_execution import execute_uninstall
from daecore.setup.uninstall_types import ApprovedUninstallPlan

home, code = Path(sys.argv[1]), Path(daecore.__file__)
started_there = code.is_relative_to(home / 'runtime')
outcome = execute_uninstall(ApprovedUninstallPlan(
    items=(), dry_run=False, purge=False, system_home=home, frozen_manifest_version='1.2.3',
    frozen_manifest_created_at='2026-07-09T02:00:00+00:00',
))
print('RESULT ' + json.dumps({
    'started_there': started_there, 'code_left': code.exists(), 'success': outcome.success,
}))
'''


def test_uninstall_records_the_kept_memory_after_deleting_the_code_it_runs_from(tmp_path):
    home = tmp_path / '.daecore'
    running = home / 'runtime' / 'daecore-1'
    shutil.copytree(SRC, running, ignore=shutil.ignore_patterns('__pycache__'))
    store = home / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'ENC')
    env = drill_env(home)
    env['PYTHONPATH'] = os.pathsep.join((str(running), env['PYTHONPATH']))

    done = subprocess.run(
        [sys.executable, '-c', PROCESS_START + _DRIVER, str(home)],
        env=env, capture_output=True, text=True, timeout=240,
    )

    assert result(done) == {'started_there': True, 'code_left': False, 'success': True}, describe(done)
    assert store.read_bytes() == b'ENC'
    assert json.loads((home / 'orphaned.json').read_text(encoding='utf-8'))['daecore_version'] == '1.2.3'
