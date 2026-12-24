"""Setup names each step, the device that searches run on and what it downloads in a reader's words."""
from __future__ import annotations

import pytest

from daecore.inference import profile
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap import words
from daecore.setup.bootstrap.types import AcceleratorInstallPlan
from tests._helpers.gpu_timing import gpu_timing

_MIB = 1 << 20
_CARDS = {'nvidia': 'NVIDIA GeForce RTX 3060 Ti', 'amd': 'AMD Radeon RX 7800 XT', 'intel': 'Intel(R) Iris(R) Xe Graphics',
          'apple': 'Apple M3 Pro'}


def _device(vendor: str | None, *, found: bool = True):
    detail = _CARDS.get(vendor, 'An old card')
    return profile.HardwareSnapshot('win32', 'AMD64', found, detail if found else None, vendor)


@pytest.mark.parametrize('vendor, mode, label, shown', [
    ('nvidia', 'cuda', 'CUDA', 'NVIDIA GPU'), ('amd', 'vulkan', 'Vulkan', 'AMD GPU'), ('intel', 'vulkan', 'Vulkan', 'Intel GPU'),
    ('apple', 'metal', 'Metal', 'Apple GPU'),
])
def test_a_card_that_setup_still_has_to_time_is_named_beside_the_cpu(vendor, mode, label, shown):
    plan = AcceleratorInstallPlan('activate', mode=mode, label=label, hardware=_device(vendor), alternate_profile_id='cpu.r4')
    assert words.planned_device(plan) == (f'{shown} or CPU, whichever proves faster', label)


@pytest.mark.parametrize('hardware, why', [
    (_device(None, found=False), 'no graphics card found'), (_device(None), 'no supported graphics card'),
])
def test_a_device_without_a_usable_card_says_why_it_uses_the_cpu(hardware, why):
    assert words.planned_device(AcceleratorInstallPlan('record', mode='cpu', hardware=hardware)) == ('CPU', why)


@pytest.mark.parametrize('outcome, mode, shown', [
    ('gpu', 'cuda', ('NVIDIA GPU', '6.6 times faster than the CPU')),
    ('cpu', 'cpu', ('CPU', 'the graphics card was not clearly faster')),
    ('refused', 'cpu', ('CPU', "the graphics card's driver cannot run the models")),
    ('unstable', 'cpu', ('CPU', 'the graphics card could not be timed')),
])
def test_an_earlier_timing_says_what_it_found(monkeypatch, outcome, mode, shown):
    check = gpu_timing(outcome, 'gpu' if mode == 'cuda' else 'cpu', gpu=profile.profile_for_mode('cuda').profile_id,
                       reranker={'gpu_ms': 69.0, 'cpu_ms': 455.0, 'gpu_pace': 1.0, 'cpu_pace': 1.0})
    monkeypatch.setattr(profile, 'load_speed_check', lambda: check)
    assert words.planned_device(AcceleratorInstallPlan('record', mode=mode, hardware=_device('nvidia'))) == shown


def test_a_device_a_person_chose_is_their_choice_even_on_a_pc_with_a_card():
    plan = AcceleratorInstallPlan('record', 'cpu', 'explicit', mode='cpu', hardware=_device('nvidia'))
    assert words.planned_device(plan) == ('CPU', 'your choice')


@pytest.mark.parametrize('mode, shown', [('cuda', 'Search uses the NVIDIA GPU'), ('cpu', 'Search uses the CPU')])
def test_the_finished_step_names_the_device_that_serves(monkeypatch, mode, shown):
    from types import SimpleNamespace

    monkeypatch.setattr(profile, 'active_profile', lambda: SimpleNamespace(profile=profile.profile_for_mode(mode)))
    monkeypatch.setattr(profile, 'probe_hardware', lambda: _device('nvidia'))
    assert words.finished('acceleration') == shown


@pytest.mark.parametrize('downloads, shown', [
    (words.Downloads(), None),
    (words.Downloads(models=726 * _MIB), ('About 726 MiB', 'the models')),
    (words.Downloads(models=726 * _MIB, gpu=872 * _MIB, trial=True), ('About 1.6 GiB', 'the models, and files to try your GPU')),
    (words.Downloads(gpu=872 * _MIB), ('About 872 MiB', 'files for your GPU')),
])
def test_the_first_page_says_how_much_will_be_downloaded(downloads, shown):
    assert downloads.row() == shown


def test_only_files_that_are_missing_count_as_a_download(monkeypatch):
    from types import SimpleNamespace

    from daecore import package_install
    from daecore.inference import model_preparation

    monkeypatch.setattr(model_preparation, 'preparation_plan', lambda _config: SimpleNamespace(known_download_bytes=726 * _MIB))
    monkeypatch.setattr(package_install, 'overlay_download_bytes', {'cuda': 872 * _MIB}.__getitem__)
    fresh = AcceleratorInstallPlan('activate', mode='cuda', alternate_profile_id='cpu.r4')
    assert words.planned_downloads(None, fresh) == words.Downloads(726 * _MIB, 872 * _MIB, trial=True)
    there = AcceleratorInstallPlan('activate', mode='cuda', installed=True)
    for plan in (there, AcceleratorInstallPlan('record', mode='cuda'), AcceleratorInstallPlan('activate', mode='cpu')):
        assert words.planned_downloads(None, plan).gpu == 0

    def unreadable(_config):
        raise OSError('the model folder could not be read')

    # A size that cannot be read never stops a setup.
    monkeypatch.setattr(model_preparation, 'preparation_plan', unreadable)
    assert words.planned_downloads(None, there) == words.Downloads()


def test_every_step_has_a_name_what_it_does_and_what_it_has_done():
    assert {*STEP_NAMES, 'filesystem', 'native-memory', 'acceleration', 'daemon+mcp'} == set(words.STEPS)
    texts = [text for step in words.STEPS.values() for text in (step.name, step.running, step.done)]
    assert len(set(texts)) == len(texts)
