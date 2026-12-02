"""A real pipe peer for observing process and ledger behavior under decoder faults."""
from __future__ import annotations

import json
import sys
import time

from daecore.document_extraction import frames, worker


def main():
    mode, *log = sys.argv[1:]
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    if mode == 'input_memory':
        def no_room(stream, _number):
            stream.read(frames.HEADER.size + 1)
            raise MemoryError

        frames.request = no_room
        return worker.main()
    if mode == 'missing_ready':
        time.sleep(120)
    if mode == 'bad_ready':
        frames.send(sink, frames.READY, 1)
        return
    frames.send(sink, frames.READY, 0)
    if mode == 'blocked_write':
        source.read(frames.HEADER.size + 1)
        time.sleep(120)
    number = 1
    while True:
        if mode == 'split_deadline':
            time.sleep(.45)
        try:
            suffix, data = frames.request(source, number)
        except EOFError:
            return
        if log:
            with open(log[0], 'a', encoding='utf-8') as calls:
                print(mode, file=calls)
        fault = mode
        if mode.startswith('reused_'):
            fault = mode.removeprefix('reused_') if number > 1 else 'ok'
        if fault == 'crash':
            sys.exit(9)
        if fault == 'hang':
            time.sleep(120)
        if fault == 'late':
            time.sleep(1)
        if fault == 'unavailable':
            sys.modules['lxml'] = sys.modules['lxml.etree'] = None
        if fault == 'result_limit':
            worker.limits.RESULT_BYTES = 256
        if fault == 'split_deadline':
            time.sleep(.45)
            payload = {'document': None, 'disposition': 'unsupported', 'reason': 'format_mismatch'}
        elif fault in ('memory', 'limit', 'damaged'):
            payload = {'document': None, 'disposition': 'limit', 'reason': 'document page limit exceeded'}
            if fault == 'memory':
                payload.update(cause='memory', reason='document extraction memory limit exceeded')
            if fault == 'damaged':
                payload.update(disposition='malformed', reason='malformed_document')
        elif fault == 'reply':
            payload = {'disposition': 'parsed'}
        elif fault == 'claimed_change':
            payload = {'document': None, 'disposition': 'malformed', 'reason': 'source_changed', 'cause': 'input_changed'}
        else:
            payload = json.loads(worker.extract(data, suffix))
            if fault == 'unformed':
                payload['document']['units'][0]['end'] = 10 ** 9
            elif fault == 'textless':
                payload['document'].update(text='', units=[], links=[], anchors=[], notes=[])
            elif fault == 'limit_with_document':
                payload.update(disposition='limit', reason='document page limit exceeded')
            elif fault == 'identity':
                payload['input_sha256'] = '0' * 64
        encoded = json.dumps(payload).encode()
        if fault in ('truncated_header', 'truncated_body'):
            header = frames.HEADER.pack(frames.RESULT, number, len(encoded))
            sink.write(header[:1] if fault == 'truncated_header' else header + encoded[:-1])
            sink.flush()
            return
        if fault == 'oversized':
            sink.write(frames.HEADER.pack(frames.RESULT, number, 0xffffffff))
            # A valid reply behind the refused declaration cannot recover the stream.
        if fault == 'bad_json':
            encoded = b'{'
        tag = {'ready_reply': frames.READY, 'unknown_reply': b'unknown'}.get(fault, frames.RESULT)
        frames.send(sink, tag, number + (fault == 'wrong_number'), encoded)
        number += 1


if __name__ == '__main__':
    main()
