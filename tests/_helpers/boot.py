"""Keep boot tests at the store/readiness boundary without opening models."""
from types import SimpleNamespace

from daecore.server.lifecycle import get_context


def isolated_content_plane(monkeypatch):
    serving = get_context()
    store = SimpleNamespace(list_records=lambda **_kwargs: [])
    monkeypatch.setattr(serving, 'memory_store', lambda: store)
    monkeypatch.setattr(serving.readiness, 'begin', lambda **_kwargs: None)
    monkeypatch.setattr(serving, 'run_background', lambda _name, _operation: None)
    return serving
