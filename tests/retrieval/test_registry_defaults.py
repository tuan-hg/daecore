from __future__ import annotations

# Registry-default assertion: the live envconf defaults must equal the
# evaluated operating points. Rerank caps, gate mode, and the funcword
# threshold were each chosen by paired evaluation; a drifted registry
# default silently runs the system at an unevaluated operating point
# while the eval record claims otherwise. Any intentional change must
# update BOTH the registry and this pin, citing the new evaluation.

EVALUATED_OPERATING_POINTS = {
    # 0 = K-relative score depth max(2*top_k, 50); the fixed-cap operating
    # point was retired when rerank depth was decoupled from the cut so the
    # cross-encoder always scores wider than K (else hit@k is tautological)
    'DAECORE_RERANK_CAP': 0,
    # keyword-shape cap: preserves +0.24pp keyword MRR@10 vs skip while
    # bounding fused-order disruption (paired covers_all@10 F-E -3.40pp)
    'DAECORE_RERANK_KEYWORD_CAP': 10,
    'DAECORE_RERANK_KEYWORD_MODE': 'cap',
    # golden_set_v3_expanded_keyword: keyword extracts ~6% function words,
    # full questions ~30%; 0.20 separates the modes
    'DAECORE_RERANK_FUNCWORD_THRESHOLD': 0.20,
}


def test_registry_defaults_match_evaluated_operating_points():
    from daecore.envconf import REGISTRY

    for name, expected in EVALUATED_OPERATING_POINTS.items():
        assert REGISTRY[name].default == expected, (
            f'{name} registry default {REGISTRY[name].default!r} != '
            f'evaluated operating point {expected!r} — either restore the '
            f'default or re-evaluate and update this pin'
        )


def test_keyword_mode_default_is_a_valid_mode():
    from daecore.envconf import REGISTRY

    assert REGISTRY['DAECORE_RERANK_KEYWORD_MODE'].default in {'skip', 'cap', 'off'}
