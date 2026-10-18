"""Observe the persisted task timestamp after real scheduler execution."""
import json


def recorded_task(path, name):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))['tasks'].get(name)
