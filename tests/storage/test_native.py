"""Consumers receive only a companion with the supported shared contracts."""
from types import ModuleType

import pytest

from daecore.storage import native


def test_load_returns_the_companion_without_wrapping_its_interface():
    module = native.load()
    assert isinstance(module, ModuleType)
    assert native.load() is module


@pytest.mark.parametrize(('attribute', 'value', 'message'), [
    ('BLOCK_ROWS', 32768, 'keyword block geometry'),
    ('SWEEP_THREADS_MAX', 32, 'sign-code kernel'),
    ('SWEEP_THREADS_MAX', None, 'sign-code kernel'),
])
def test_load_refuses_incompatible_or_incomplete_companions(monkeypatch, attribute, value, message):
    # Exercise the published loader against altered public companion exports.
    module = native.load()
    if value is None:
        monkeypatch.delattr(module, attribute)
    else:
        monkeypatch.setattr(module, attribute, value)
    with pytest.raises(RuntimeError, match=message):
        native.load()
