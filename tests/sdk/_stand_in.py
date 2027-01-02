"""A fake relay. It answers each request as the test's `plan.json` says. Its argument is the folder with that file."""
import json
import os
import sys
import threading
import time
from pathlib import Path

WRITING = threading.Lock()
RUNNING: set = set()


def say(number, **answer):
    with WRITING:
        RUNNING.discard(number)
        sys.stdout.buffer.write(json.dumps({'jsonrpc': '2.0', 'id': number, **answer}).encode() + b'\n')
        sys.stdout.buffer.flush()


def answer(number, step, version):
    """Do one step of the plan: send a reply or an error, exit, or send nothing."""
    time.sleep(step.get('after', 0))
    stamp = {'_meta': {'io.modelcontextprotocol/serverInfo': {'name': 'daecore', 'version': version}}}
    if 'end' in step:
        sys.stderr.write(step['end'])
        sys.stderr.flush()
        os._exit(3)
    if 'error' in step:
        say(number, error=step['error'])
    elif 'reply' in step:
        say(number, result={**stamp, 'content': [{'type': 'text', 'text': json.dumps(step['reply'])}]})
    elif 'hello' in step:
        say(number, result=stamp)


def main(folder):
    plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
    steps = {'server/discover': plan['hello'], 'tools/call': plan['calls']}
    (folder / f'started-{os.getpid()}.json').write_text(
        json.dumps({'environment': dict(os.environ), 'folder': os.getcwd()}), encoding='utf-8')
    most = 0
    with (folder / 'heard.jsonl').open('ab', buffering=0) as heard:
        for line in sys.stdin.buffer:
            heard.write(line)
            frame = json.loads(line)
            if waiting := steps.get(frame['method']):
                step = waiting.pop(0) if len(waiting) > 1 else waiting[0]
                with WRITING:
                    RUNNING.add(frame['id'])
                    most = max(most, len(RUNNING))
                threading.Thread(target=answer, args=(frame['id'], step, plan['version']), daemon=True).start()
    if plan.get('stays'):
        time.sleep(60)
    (folder / f'ended-{os.getpid()}').write_text(str(most))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
