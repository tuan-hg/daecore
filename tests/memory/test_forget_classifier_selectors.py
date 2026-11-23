"""Erasure refuses classifier selectors before opening any storage."""
import json

import pytest

from daecore.memory.erasure_selection import ForgetError, capture_forget_plan, decode_filter
from daecore.memory.forget import plan_forget


@pytest.mark.parametrize('selector', [{'label': 'decision'}, {'strict': False}, {'scored': False},
                                     {'state': 'all', 'scored': True}, {'label': None}])
@pytest.mark.parametrize('installed', [False, True])
def test_classifier_selectors_never_plan_erasure(selector, installed, monkeypatch):
    monkeypatch.setattr('daecore.inference.roles.classifier.available',
                        lambda: installed)
    def storage_must_not_open(*args, **kwargs):
        pytest.fail('classifier-based erasure reached storage')
    monkeypatch.setattr('daecore.memory.store.MemoryStore', storage_must_not_open)
    for read in (lambda: decode_filter(json.dumps(selector)), lambda: capture_forget_plan(None, reference=None, workspace=None, filters=selector, at=None, deadline=float('inf')),
                 lambda: plan_forget(None, filters=selector)):
        with pytest.raises(ForgetError, match='does not support these selectors') as error:
            read()
        assert 'browse' in str(error.value) and 'exact mem_' in str(error.value)
        assert 'classifier' not in str(error.value)
