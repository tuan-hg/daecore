"""Preview the production setup wizard with sample data and no installation work.

Run: python tools/setup_demo.py
Use a terminal for the wizard; redirected output shows only a sample receipt.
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


def main():
    dot = term.glyph('·')
    term.header(f'Preview only {dot} sample data {dot} no installation changes')
    profile = Row(hardware=None, label='CUDA', selection_reason='Supported NVIDIA device',
                  notice='The matching runtime and models will be verified.')
    samples = [Row(kind='codex', consent_key='codex-sample', files=('notes.md',), path='Example/Codex/memories', readable=True),
               Row(kind='claude-code', consent_key='claude-sample', files=('project.md',), path='Example/Claude/project-memory', readable=True)]
    plan = Row(existing_setup=False, accelerator=profile, setup_hosts=('codex',), native_memory=Row(selected=samples, error=None),
               runtime_config=Row(config=Row(embedder_model='Gemma embeddings', reranker_model='Ettin reranking')),
               setup=Row(advisories=('Preview only: these sample changes will not be applied.',), host_plans=[],
                         relay=Row(needs_write=True, destination='Example/Daecore/relay/mcp_relay.py')),
               options=Row(skip=(), force=False, refresh_templates=False),
               refresh=Row(detail='No existing workspaces to repair', registry=Row(workspaces=())),
               fs=Row(finding=None), orphan_manifest=None)
    result = InstallResult(0, steps=(StepResult('doctor', 'ok'),),
                           readiness=InstallReadiness('memory-ready', True, 0, 'Verified sample outcome'))
    if sys.stdin.isatty() and sys.stdout.isatty():
        wizard = InstallWizard()
        with wizard.display():
            while True:
                try:
                    wizard.system(profile, 'Preview only. Sample data; no files, models or settings will be changed.')
                    selected = wizard.hosts({key: Row(detected=key == 'codex', note='Sample detection result') for key in HOST_KEYS})
                    plan.setup_hosts = tuple(key for key, enabled in selected.items() if enabled)
                    plan.setup.host_plans = [Row(host=host, enabled=True, planning_error=None, items=[
                        Row(target_path=f'Example/{host}/user-settings', merge_plan=Row(action=MergeAction.CREATE), retires=None)
                    ]) for host in plan.setup_hosts]
                    plan.native_memory.selected = wizard.memory(samples)
                    wizard.approve(plan)
                    break
                except InstallBack:
                    continue
            for name in ('Preparing models', 'Configuring selected agents', 'Verifying memory service', 'Running full diagnostics'):
                wizard.step(name)
                time.sleep(.6)
                wizard.step(name, StepResult(name, 'ok'))
    term.header(f'Sample completion {dot} no installation was performed')
    render_completion(plan, result)


if __name__ == '__main__':
    try:
        with patch('daecore.inference.system.system_details', return_value=(
            'Preview: example device specifications', 'System: Windows · x64',
            'Processor: Example 12-core CPU', 'Memory: 32 GiB installed',
            'GPU: NVIDIA GeForce RTX 4080 · 16 GiB dedicated memory',
        )):
            main()
    except KeyboardInterrupt:
        term.aborted('Preview cancelled. No installation changes were made.')
