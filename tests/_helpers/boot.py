"""Keep boot tests at the store/readiness boundary without opening models."""
import json
from types import SimpleNamespace

from daecore.paths import home
from daecore.server.lifecycle import get_context


def isolated_content_plane(monkeypatch):
    serving = get_context()
    store = SimpleNamespace(check_owed=False, list_records=lambda **_kwargs: [])
    monkeypatch.setattr(serving, 'memory_store', lambda **_kwargs: store)
    monkeypatch.setattr(serving.readiness, 'begin', lambda **_kwargs: None)
    monkeypatch.setattr(serving, 'run_background', lambda _name, _operation: None)
    return serving


def boot_stages() -> list[str]:
    """The startup stages this home's daemon event log recorded, in order."""
    path = home() / 'daemon_events.jsonl'
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    return [row['stage'] for row in rows if row['kind'] == 'lifecycle.boot_stage']
