"""Preview the production setup wizard with sample data and no installation work.

Run it with the Python of your Daecore development environment, which has the
pinned packages; a plain `python` may lack them, or carry an older
prompt_toolkit the wizard cannot use:

    <dev-python> tools/setup_demo.py
    <dev-python> tools/setup_demo.py --low-memory

With `--low-memory` the first page warns and the run ends at the model check.
Use a terminal for the wizard; redirected output shows only the sample receipt.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Row
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from daecore import term  # noqa: E402
from daecore.inference import profile  # noqa: E402
from daecore.setup.bootstrap.types import (  # noqa: E402
    AcceleratorInstallPlan,
    InstallBack,
    InstallPlan,
    NativeMemoryPlan,
    StepResult,
)
from daecore.setup.bootstrap.wizard import InstallWizard  # noqa: E402
from daecore.setup.bootstrap.words import Downloads  # noqa: E402
from daecore.setup.hosts import HOST_KEYS  # noqa: E402
from daecore.setup.merge.types import MergeAction, MergePlan  # noqa: E402
from daecore.term.events import ProgressEvent  # noqa: E402
from tools.cli_gallery_installation import setup_receipt, short_of_memory  # noqa: E402

HOME = 'Example/Daecore'
MIB = 1 << 20
FOUND = {'claude', 'codex'}
# As the driver reports a card, so that a page showing this raw text is seen here too.
CARD = profile.HardwareSnapshot('win32', 'AMD64', True, 'GPU 0: NVIDIA GeForce RTX 3060 Ti (UUID: GPU-00000000-1111)', 'nvidia', None)


def _plan() -> InstallPlan:
    """A first setup on a PC with an NVIDIA card."""
    timed = AcceleratorInstallPlan('activate', profile_id=profile.profile_for_mode('cuda').profile_id, mode='cuda', label='CUDA', hardware=CARD,
                                   alternate_profile_id='cpu.r4')
    return InstallPlan(
        options=Row(skip=(), refresh_templates=False, yes=True), fs=Row(finding=None),
        runtime_config=Row(config=Row(embedder_model='Embedding model', reranker_model='Reranker')),
        accelerator=timed, native_memory=NativeMemoryPlan(), orphan_manifest=None,
        setup=Row(advisories=('Preview only: nothing on this device changes.',), host_plans=[], write_count=0),
        setup_hosts=(), refresh=Row(action='no-work', detail='No workspace yet', registry=Row(workspaces=())),
        nodes=('filesystem', 'models', 'setup', 'refresh', 'native-memory', 'daemon+mcp', 'doctor'),
        downloads=Downloads(models=726 * MIB, gpu=872 * MIB, trial=True))


def _connections(host: str):
    target = Path(HOME) / host / 'settings'
    return Row(host=host, enabled=True, planning_error=None, items=[
        Row(target_path=target, retires=None, merge_plan=MergePlan(MergeAction.CREATE, target, 'Example'))])


def _review(wizard: InstallWizard, plan: InstallPlan, memory) -> InstallPlan:
    """The four pages, and the plan as they leave it. Going back answers them again."""
    sources = tuple(Row(kind=kind, consent_key=kind, files=files, path=f'Example/{kind}/memory', readable=True)
                    for kind, files in (('claude-code', ('project.md', 'notes.md')), ('codex', ('notes.md',))))
    while True:
        try:
            wizard.system(plan.accelerator, 'No saved memories found. New ones will be stored encrypted on this device.',
                          memory, remeasure=lambda: memory, downloads=plan.downloads)
            selected = wizard.hosts({key: Row(detected=key in FOUND, note='Settings found' if key in FOUND
                                              else 'No settings found') for key in HOST_KEYS})
            hosts = tuple(key for key, chosen in selected.items() if chosen)
            plan.setup.host_plans = [_connections(host) for host in hosts]
            chosen = replace(plan, setup_hosts=hosts, native_memory=NativeMemoryPlan(selected=tuple(wizard.memory(sources))))
            wizard.approve(chosen)
            return chosen
        except InstallBack:
            continue


def _download(name: str, size: int, stream) -> None:
    with term.Progress(f'Downloading {name}', size * MIB, unit='bytes', settle=False, stream=stream) as progress:
        for tenth in range(1, 11):
            time.sleep(.25)
            progress.update(size * MIB * tenth // 10)


def _models(wizard: InstallWizard, low_memory: bool) -> StepResult:
    if low_memory:
        with term.task('Testing the embedding model', stream=wizard.transcript) as task:
            task.set_note('waiting for free memory · 325/432 MiB')
            time.sleep(2.5)
        return short_of_memory()[0][1]
    for name, size in (('the embedding model', 433), ('the reranker', 293)):
        _download(name, size, wizard.transcript)
        with term.task(f'Testing {name}', stream=wizard.transcript):
            time.sleep(1.2)
    return StepResult('models', 'ok')


def _device(wizard: InstallWizard) -> StepResult:
    """The GPU's files, its test, and the switch, which a second copy of Daecore finishes."""
    with term.lifecycle(None, stream=wizard.transcript) as flow:
        for label, detail, seconds in (('Preparing Daecore for the GPU', None, 1), ('Downloading the GPU files', 'about 872 MiB', 3),
                                       ('Timing the GPU against the CPU', 'a few minutes at most', 3), ('Switching to the GPU', None, .5)):
            flow.stage('apply', label, detail=detail)
            time.sleep(seconds)
        for label in ('Stopping Daecore', 'Saving a recovery copy', 'Testing the new version'):
            wizard.transcript.on_progress(ProgressEvent(label))
            time.sleep(1)
        flow.hand_over()
    return StepResult('acceleration', 'ok')


def _progress(wizard: InstallWizard, plan: InstallPlan, low_memory: bool) -> list[StepResult]:
    """Every step in Setup's own order, up to one that fails."""
    results = []
    order = [name for name in plan.shown_steps if name != 'acceleration']
    order.insert(order.index('daemon+mcp'), 'acceleration')
    for name in order:
        started = time.monotonic()
        wizard.step(name)
        if name == 'models':
            result = _models(wizard, low_memory)
        elif name == 'acceleration':
            result = _device(wizard)
        else:
            time.sleep(1)
            result = StepResult(name, 'ok')
        result.seconds = time.monotonic() - started
        wizard.step(name, result)
        results.append(result)
        if result.status == 'failed':
            break
    return results


def main(low_memory: bool) -> None:
    dot = term.glyph('·')
    term.header(f'Preview only {dot} sample data {dot} no installation changes')
    plan, results, began = _plan(), [], None
    memory = Row(low_now=low_memory, needed_bytes=1900 * MIB, free_bytes=(1200 if low_memory else 4600) * MIB)
    if sys.stdin.isatty() and sys.stdout.isatty():
        wizard = InstallWizard()
        with wizard.display():
            plan = _review(wizard, plan, memory)
            results = _progress(wizard, plan, low_memory)
        began = wizard.began
    if low_memory:
        steps, readiness = short_of_memory()
        setup_receipt([*(results or steps[:2]), *steps[2:]], readiness, started=began)
    else:
        setup_receipt(results, started=began)


if __name__ == '__main__':
    details = ('System: Windows · x64', 'Processor: Intel Core i7-12700F · 12 cores', 'Memory: 15.8 GiB · 6.2 GiB free',
               'GPU: NVIDIA GeForce RTX 3060 Ti · 8 GiB')
    try:
        with (patch('daecore.inference.system.system_details', return_value=details), patch('daecore.paths.home', return_value=HOME),
              patch('daecore.setup.bootstrap.words.serving_device', return_value='NVIDIA GPU')):
            main('--low-memory' in sys.argv[1:])
    except KeyboardInterrupt:
        term.cancelled('no installation changes were made')
