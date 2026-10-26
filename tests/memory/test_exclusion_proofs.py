"""Exclusion matching stays exact across independent installation keys."""
from dataclasses import replace

import pytest

from daecore.memory.records.exclusion_identity import (
    comparison_family_id,
    instance_commitment,
    legacy_identity_fingerprint,
    legacy_instance_fingerprint,
)
from daecore.memory.records.exclusions import ExclusionProof, Exclusions
from daecore.memory.records.succession import (
    TERMINAL_SUCCESSION,
    UNAVAILABLE_SUCCESSION,
    SuccessionEndpoint,
)
from daecore.security.key_material import derive_erasure_fingerprint_key

_AT = '2026-10-26T12:00:00Z'
_A, _B, _C = ('mem_' + letter * 64 for letter in 'abc')
_INC = '1' * 64


def _proof(key, identity, *, kind='incarnation', route=TERMINAL_SUCCESSION):
    family = comparison_family_id(key)
    fingerprint = (legacy_instance_fingerprint(key, identity, _INC) if kind == 'incarnation'
                   else legacy_identity_fingerprint(key, identity))
    return ExclusionProof(fingerprint, family, kind, 'fg_' + '1' * 32, _AT,
                          route if kind == 'incarnation' else None)


def test_established_forget_fingerprints_remain_byte_identical():
    key = derive_erasure_fingerprint_key(b'k' * 32)
    assert legacy_instance_fingerprint(key, 'mem_' + '1' * 64, '2' * 64) == (
        'cfe638061079d1c696be9b0cd90759f0ff6890fdd694e532d199b8f6d4244858')
    assert legacy_identity_fingerprint(key, 'mem_' + '1' * 64) == (
        'ba58d23de27dbfb9c9761b17f32c013f641de3adfc7000e0e6df5c95828ec687')
    assert instance_commitment(_A, _INC) != instance_commitment(_A, '2' * 64)


def test_transferred_proofs_distinguish_instance_from_automatic_recreation():
    key = b'a' * 32
    exact = _proof(key, _A)
    identity = _proof(key, _A, kind='identity')
    exclusions = Exclusions({comparison_family_id(key): key}, [exact, identity])
    assert exclusions.matching(_A, _INC) == (exact.fingerprint,)
    assert exclusions.matching(_A, '2' * 64) == ()
    assert exclusions.matching(_A) == (identity.fingerprint,)
    assert ExclusionProof.from_dict(exact.to_dict()) == exact


def test_successions_compose_across_devices_and_repeated_transfers():
    a, b = b'a' * 32, b'b' * 32
    first = _proof(a, _A, route=SuccessionEndpoint('successor', _B, _INC))
    second = _proof(b, _B, route=SuccessionEndpoint('successor', _C, _INC))
    left = Exclusions({comparison_family_id(a): a}, [first])
    right = Exclusions({comparison_family_id(b): b}, [second])
    combined = left.union(right)
    assert combined.successions_for({_A: _INC, _B: _INC}) == {
        _A: SuccessionEndpoint('successor', _C, _INC), _B: SuccessionEndpoint('successor', _C, _INC),
    }
    assert combined.union(left).proofs == combined.proofs
    assert right.union(left).proofs == combined.proofs


def test_disagreeing_routes_do_not_choose_the_newest_device_clock():
    a, b = b'a' * 32, b'b' * 32
    proofs = [_proof(a, _A, route=SuccessionEndpoint('successor', _B, _INC)),
              _proof(b, _A, route=SuccessionEndpoint('successor', _C, _INC))]
    combined = Exclusions({comparison_family_id(a): a, comparison_family_id(b): b}, proofs)
    assert combined.successions_for({_A: _INC}) == {_A: UNAVAILABLE_SUCCESSION}
    altered = replace(proofs[0], committed_at='2026-10-26T13:00:00Z')
    with pytest.raises(ValueError, match='conflicting exclusion'):
        combined.union(Exclusions({comparison_family_id(a): a}, [altered]))


def test_conflicting_intermediate_is_resolved_before_minimizing_its_predecessors():
    key = b'a' * 32
    a = _proof(key, _A, route=SuccessionEndpoint('successor', _B, _INC))
    b = _proof(key, _B, route=SuccessionEndpoint('successor', _C, _INC))
    alternate = replace(b, succession=SuccessionEndpoint('successor', 'mem_' + 'd' * 64, _INC))
    family = {comparison_family_id(key): key}
    left, right = Exclusions(family, [a, b]), Exclusions(family, [a, alternate])
    assert left.union(right).successions_for({_A: _INC, _B: _INC}) == {
        _A: UNAVAILABLE_SUCCESSION, _B: UNAVAILABLE_SUCCESSION,
    }


def test_later_family_conflict_reaches_an_already_minimized_predecessor():
    import itertools

    states = []
    for key, identity, successor in ((b'a' * 32, _A, _B), (b'b' * 32, _B, _C),
                                      (b'c' * 32, _B, 'mem_' + 'd' * 64)):
        proof = replace(_proof(key, identity, route=SuccessionEndpoint('successor', successor, _INC)),
                        instance=instance_commitment(identity, _INC))
        states.append(Exclusions({comparison_family_id(key): key}, [proof]))
    for order in itertools.permutations(states):
        combined = Exclusions({}, ())
        for incoming in order:
            combined = combined.union(incoming)
        assert combined.successions_for({_A: _INC, _B: _INC}) == {
            _A: UNAVAILABLE_SUCCESSION, _B: UNAVAILABLE_SUCCESSION,
        }
        assert combined.union(states[0]).successions_for({_A: _INC}) == {_A: UNAVAILABLE_SUCCESSION}


def test_legacy_family_without_equality_evidence_does_not_imply_an_unrelated_instance():
    key, second, foreign = b'a' * 32, b'b' * 32, b'c' * 32
    a = _proof(key, _A, route=SuccessionEndpoint('successor', _B, _INC))
    b = _proof(second, _B, route=SuccessionEndpoint('successor', _C, _INC))
    combined = Exclusions({comparison_family_id(key): key}, [a]).union(
        Exclusions({comparison_family_id(second): second}, [b]))
    assert combined.successions_for({_A: _INC}) == {_A: SuccessionEndpoint('successor', _C, _INC)}
    # Without its raw input or portable commitment, another family's opaque
    # historical marker cannot prove whether it aliases the removed B.
    unknown = _proof(foreign, 'mem_' + 'e' * 64)
    incomplete = combined.union(Exclusions({comparison_family_id(foreign): foreign}, [unknown]))
    assert incomplete.successions_for({_A: _INC}) == {_A: UNAVAILABLE_SUCCESSION}


def test_key_family_and_required_route_are_validated():
    key = b'a' * 32
    with pytest.raises(ValueError, match='does not match'):
        Exclusions({comparison_family_id(key): b'b' * 32}, [])
    with pytest.raises(ValueError, match='succession proof'):
        replace(_proof(key, _A), succession=None)
    with pytest.raises(ValueError, match='no comparison family'):
        Exclusions({}, [_proof(key, _A)])
