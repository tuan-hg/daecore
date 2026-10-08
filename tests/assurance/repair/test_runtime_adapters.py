"""Runtime pointer repair is observed through its registered adapters."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pytest

from daecore.assurance.repair.contracts import StepObservation, VerificationVerdict
from daecore.assurance.repair.registry import RepairInvocation
from daecore.assurance_runtime.repair import build_builtin_repair_registry
from daecore.daemon import runtime
from tests._helpers.runtime_targets import make_runtime_target


@pytest.fixture
def repair(tmp_path, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import REPAIR_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    recipe_id = 'runtime.current-pointer.repair'
    binding = build_builtin_repair_registry().require(recipe_id)
    invocation = RepairInvocation('work-1', recipe_id, 'runtime.configuration:global', 'occ-1', 'global', 1)
    with operation_scope(REPAIR_OPERATION_TYPES[recipe_id], initiator=Initiator.INTERNAL):
        yield binding, invocation


def digest(status, message):
    # The established precondition identity includes these two null fields.
    material = {'name': 'runtime-current', 'status': status, 'message': message,
                'detail': None, 'payload': None}
    return hashlib.sha256(json.dumps(material, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True).encode()).hexdigest()


@pytest.mark.parametrize('state', ['absent', 'valid', 'missing', 'incomplete', 'repairable'])
def test_read_only_probe_and_verifier_preserve_evidence_identity(tmp_path, repair, state):
    binding, invocation = repair
    pointer = tmp_path / 'runtime' / 'current'
    target = tmp_path / 'runtime' / 'ghost'
    if state == 'absent':
        message = 'managed runtime not configured -- the CLI runs its installed package directly'
    elif state == 'valid':
        target = make_runtime_target(tmp_path)
        message = f'pointer -> {target}'
    else:
        if state == 'incomplete':
            binaries = target / ('Scripts' if sys.platform == 'win32' else 'bin')
            binaries.mkdir(parents=True)
            (binaries / ('python.exe' if sys.platform == 'win32' else 'python')).write_bytes(b'')
        condition = 'runtime incomplete' if state == 'incomplete' else 'target missing'
        message = f'pointer -> {target} ({condition})'
        if state == 'repairable':
            make_runtime_target(tmp_path)
            message += '; repair target available'
    if state != 'absent':
        pointer.parent.mkdir(parents=True, exist_ok=True)
        pointer.write_text(str(target) + '\n')
    expected = state in {'absent', 'valid'}
    before = pointer.read_bytes() if pointer.exists() else None
    result = binding.verifier.verify(invocation)
    assert result.verdict is (VerificationVerdict.PASS if expected else VerificationVerdict.FAIL)
    assert binding.steps['flip-current'].probe(invocation) is (
        StepObservation.APPLIED if expected else StepObservation.NOT_APPLIED
    )
    assert result.evidence_digest == binding.precondition.fingerprint(invocation) == digest('OK' if expected else 'FAIL', message)
    assert (pointer.read_bytes() if pointer.exists() else None) == before


def test_repair_selects_newest_valid_target_and_verifies_real_readback(tmp_path, repair):
    binding, invocation = repair
    old = make_runtime_target(tmp_path, 'daecore-old')
    new = make_runtime_target(tmp_path, 'daecore-new')
    (tmp_path / "runtime/current").write_text(str(tmp_path / "runtime/daecore-missing"))
    os.utime(old, (1_600_000_000,) * 2)
    os.utime(new, (1_600_000_100,) * 2)
    binding.steps['flip-current'].apply(invocation)
    assert runtime.current_target() == new
    result = binding.verifier.verify(invocation)
    assert result.verdict is VerificationVerdict.PASS
    assert result.evidence_digest == digest('OK', f'pointer -> {new}')


@pytest.mark.parametrize('incomplete', [False, True])
def test_repair_refuses_without_a_valid_installed_distribution(tmp_path, repair, incomplete):
    binding, invocation = repair
    if incomplete:
        target = tmp_path / 'runtime' / 'daecore-corrupt'
        binaries = target / ('Scripts' if sys.platform == 'win32' else 'bin')
        binaries.mkdir(parents=True)
        (binaries / ('python.exe' if sys.platform == 'win32' else 'python')).write_bytes(b'')
        site = target / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3.12/site-packages')
        (site / 'daecore').mkdir(parents=True)
        (site / 'daecore/__init__.py').write_bytes(b'')
    with pytest.raises(RuntimeError, match='daecore update'):
        binding.steps['flip-current'].apply(invocation)
    assert runtime.current_target() is None


def test_verifier_does_not_trust_a_successful_apply_return(tmp_path, monkeypatch, repair):
    binding, invocation = repair
    make_runtime_target(tmp_path)
    (tmp_path / 'runtime/current').write_text(str(tmp_path / 'runtime/ghost'))
    monkeypatch.setattr(runtime, 'flip_to', lambda _target: None)
    binding.steps['flip-current'].apply(invocation)
    assert binding.verifier.verify(invocation).verdict is VerificationVerdict.FAIL


def test_verifier_unavailability_stays_inconclusive(monkeypatch, repair):
    binding, invocation = repair
    def unavailable():
        raise OSError('state unavailable')
    monkeypatch.setattr(runtime, 'health', unavailable)
    result = binding.verifier.verify(invocation)
    assert result.verdict is VerificationVerdict.INCONCLUSIVE
    assert result.evidence_digest == hashlib.sha256(b'runtime-pointer-verifier-unavailable').hexdigest()


def test_verification_verdict_and_digest_describe_the_same_read(tmp_path, monkeypatch, repair):
    binding, invocation = repair
    target = make_runtime_target(tmp_path)
    pointer = tmp_path / 'runtime/current'
    pointer.write_text(str(target) + '\n')
    original_health = runtime.health
    def change_after_observation():
        observation = original_health()
        pointer.write_text(str(tmp_path / 'runtime/ghost') + '\n')
        return observation
    monkeypatch.setattr(runtime, 'health', change_after_observation)
    result = binding.verifier.verify(invocation)
    assert result.verdict is VerificationVerdict.PASS
    assert result.evidence_digest == digest('OK', f'pointer -> {target}')
