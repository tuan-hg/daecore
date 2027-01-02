"""Tell the fake relay how to answer, and read which requests it received."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore_sdk import Daecore

MADE_FROM = '0.3.19'
HELLO = {'hello': True}
SILENCE: dict = {}


def reply(**fields):
    return {'reply': {'outcome': 'served', 'duration_ms': 1.0, **fields}}


def refused(code, *, retryable=True, **fields):
    """An error from Daecore itself, not from a tool."""
    return {'error': {'code': -32000, 'message': f'{code} happened.', 'data': {
        'code': code, 'retryable': retryable, 'action': 'Do as told.', 'action_by': 'agent', **fields}}}


class StandIn:
    def __init__(self, folder: Path):
        self.folder = folder

    def plan(self, *calls, hello=(HELLO,), version=MADE_FROM, **more):
        text = json.dumps({'hello': hello, 'calls': calls, 'version': version, **more})
        (self.folder / 'plan.json').write_text(text, encoding='utf-8')
        return self

    def connect(self, app='test', *, env=None, **options) -> Daecore:
        script = str(Path(__file__).with_name('_stand_in.py'))
        entry = {'command': sys.executable, 'args': [script, str(self.folder)], 'env': env or {}}
        return Daecore(app, connection=entry, **{'timeout': 20, **options})

    def heard(self, method=None) -> list[dict]:
        log = self.folder / 'heard.jsonl'
        frames = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
        return [frame for frame in frames if method in (None, frame['method'])]

    def calls(self) -> list[dict]:
        return [frame['params'] for frame in self.heard('tools/call')]

    def started(self) -> list[dict]:
        return [json.loads(path.read_text(encoding='utf-8')) for path in sorted(self.folder.glob('started-*'))]

    def ended(self) -> list[int]:
        """Return one number for each relay that exited by itself: the most requests it had at the same time."""
        return [int(path.read_text()) for path in self.folder.glob('ended-*')]
