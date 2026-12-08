"""Preview the production setup wizard with sample data and no installation work.

Run it with the Python of your Daecore development environment, which has the
pinned packages; a plain `python` may lack them, or carry an older
prompt_toolkit the wizard cannot use:

    <dev-python> tools/setup_demo.py
    <dev-python> tools/setup_demo.py --low-memory

With `--low-memory` the first page warns and the run ends at the model check.
Use a terminal for the wizard; redirected output shows only the sample receipts.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace as Row
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from daecore import term  # noqa: E402
from daecore.setup.bootstrap.receipt import render_completion  # noqa: E402
from daecore.setup.bootstrap.types import (  # noqa: E402
    InstallBack,
    InstallReadiness,
    InstallResult,
    StepResult,
)
from daecore.setup.bootstrap.wizard import InstallWizard  # noqa: E402
from daecore.setup.hosts import HOST_KEYS  # noqa: E402
from daecore.setup.merge.types import MergeAction  # noqa: E402

HOME = 'Example/Daecore'
NODES = ('filesystem', 'native-memory', 'models', 'setup', 'refresh', 'daemon+mcp', 'doctor')
REFUSAL = 'not enough free memory: needs 432 MiB, 325 MiB free'


def _results(low_memory: bool):
    """A ready setup, or one whose model check never got its memory."""
    if not low_memory:
        return InstallResult(0, steps=(StepResult('doctor', 'ok'),),
                             readiness=InstallReadiness('memory-ready', True, 0, 'Verified sample outcome'))
    blocked = 'blocked by prerequisite: models'
    return InstallResult(1, steps=(
        StepResult('filesystem', 'ok'), StepResult('models', 'failed', rc=1, note=REFUSAL),
        StepResult('setup', 'blocked', rc=1, note=blocked), StepResult('refresh', 'blocked', rc=1, note=blocked),
        StepResult('native-memory', 'blocked', rc=1, note=blocked),
        StepResult('daemon+mcp', 'blocked', rc=1, note=blocked), StepResult('doctor', 'blocked', rc=1, note=blocked),
    ), readiness=InstallReadiness('failed', False, 1, 'steps requiring attention: models',
                                  'close other programs that use memory, then run daecore setup'))


def main(low_memory: bool):
    dot = term.glyph('·')
    term.header(f'Preview only {dot} sample data {dot} no installation changes')
    profile = Row(hardware=None, label='CPU' if low_memory else 'CUDA',
                  selection_reason='no supported GPU was detected' if low_memory else 'supported NVIDIA device',
                  notice='The matching runtime and models will be verified.')
    samples = [Row(kind='codex', consent_key='codex-sample', files=('notes.md',), path='Example/Codex/memories', readable=True),
               Row(kind='claude-code', consent_key='claude-sample', files=('project.md',), path='Example/Claude/project-memory', readable=True)]
    plan = Row(existing_setup=False, accelerator=profile, setup_hosts=('codex',), native_memory=Row(selected=samples, error=None),
               runtime_config=Row(config=Row(embedder_model='Gemma embeddings', reranker_model='Ettin reranking')),
               setup=Row(advisories=('Preview only: these sample changes will not be applied.',), host_plans=[],
                         relay=Row(needs_write=True, destination='Example/Daecore/relay/mcp_relay.py')),
               options=Row(skip=(), force=False, refresh_templates=False, yes=True),
               refresh=Row(detail='No existing workspaces to repair', registry=Row(workspaces=())),
               fs=Row(finding=None), orphan_manifest=None, nodes=NODES)
    memory = Row(low_now=low_memory, needed_bytes=1900 << 20, free_bytes=(1200 if low_memory else 4600) << 20)
    result = _results(low_memory)
    if sys.stdin.isatty() and sys.stdout.isatty():
        wizard = InstallWizard()
        with wizard.display():
            while True:
                try:
                    wizard.system(profile, 'Preview only. Sample data; no files, models or settings will be changed.',
                                  memory, remeasure=lambda: memory)
                    selected = wizard.hosts({key: Row(detected=key == 'codex',
                                                      note='Settings found' if key == 'codex' else 'No settings found')
                                             for key in HOST_KEYS})
                    plan.setup_hosts = tuple(key for key, enabled in selected.items() if enabled)
                    plan.setup.host_plans = [Row(host=host, enabled=True, planning_error=None, items=[
                        Row(target_path=f'Example/{host}/user-settings', merge_plan=Row(action=MergeAction.CREATE), retires=None)
                    ]) for host in plan.setup_hosts]
                    plan.native_memory.selected = wizard.memory(samples)
                    wizard.approve(plan)
                    break
                except InstallBack:
                    continue
            steps = [('Preparing local storage', 'Local storage', 'ok'), ('Preparing models', 'Models', 'ok'),
                     ('Preparing agent configuration', 'Agent configuration', 'ok'),
                     ('Connecting agent memory', 'Agent memory', 'ok'),
                     ('Verifying memory service', 'Memory service online', 'ok'),
                     ('Verifying full diagnostics', 'Full diagnostics', 'ok')]
            if low_memory:
                steps = [steps[0], ('Preparing models', 'Models', 'failed')]
            for working, label, status in steps:
                wizard.step(working)
                if label == 'Models':
                    with term.task('Preparing embedding model', stream=wizard.transcript) as task:
                        time.sleep(.8)
                        if low_memory:
                            task.set_note('Waiting for free memory · 325/432 MiB')
                            time.sleep(2.5)
                else:
                    time.sleep(.6)
                wizard.step(label, StepResult(label, status, note=REFUSAL if status == 'failed' else ''))
    term.header(f'Sample completion {dot} no installation was performed')
    render_completion(plan, result, home=HOME)


if __name__ == '__main__':
    try:
        with patch('daecore.inference.system.system_details', return_value=(
            'System: Windows · x64', 'Processor: Example 12-core CPU',
            'Memory: 32 GiB installed', 'GPU: NVIDIA GeForce RTX 4080 · 16 GiB dedicated memory',
        )), patch('daecore.paths.home', return_value=HOME):
            main('--low-memory' in sys.argv[1:])
    except KeyboardInterrupt:
        term.cancelled('no installation changes were made')
