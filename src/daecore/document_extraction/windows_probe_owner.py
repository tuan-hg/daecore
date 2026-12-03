"""Hold one checked decoder open until the parent-death check kills this owner."""
import json
import sys
from pathlib import Path


def main():
    import _winapi
    import msvcrt

    nonce, options, *paths = sys.argv[1:]
    sys.path.extend(paths)
    from daecore.document_extraction import frames
    from daecore.document_extraction.level_probe import ProbeProgram

    base, entry, packages, profile, confined = json.loads(options)
    program = ProbeProgram(Path(base), Path(entry), tuple(map(Path, packages)), profile)
    with program.probe_child(confined) as child:
        frames.send(child.stdin, frames.RESULT, 0, nonce.encode())
        if frames.receive(child.stdout, frames.RESULT, 0) != nonce.encode():
            return
        # The launcher still owns the process object when we open this handle. The observer
        # duplicates the handle, so it can never mistake a reused PID for the checked decoder.
        handle = _winapi.OpenProcess(0x100001, False, child.pid)  # synchronize and terminate
        try:
            observation = [nonce, handle, msvcrt.get_osfhandle(child.stdin.fileno())]
            frames.send(sys.stdout.buffer, frames.RESULT, 0, json.dumps(observation).encode())
            sys.stdin.buffer.read(1)
        finally:
            _winapi.CloseHandle(handle)
            child.stdin.close()


if __name__ == '__main__':
    main()
