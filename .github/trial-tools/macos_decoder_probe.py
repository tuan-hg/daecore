"""Trial tool, removed with trials.yml: list every refusal the confined macOS decoder meets on real documents.

The decoder's profile kills the process at its first refused read, so a failing run names one missing
permission at a time. This starts the decoder as Daecore does (same interpreter, flags, empty environment,
working folder and entry) and gives it the four-format test's documents, sealed with variants of the core's
profile, which it reads from the core's source:

  kill        the core's own seal: the failure as the tests see it;
  mirror      the probe's copy of that profile, sealed through ctypes: the copy matches when this fails alike;
  refuse      the copy without its kills: each refused operation fails quietly and the log names it;
  report      the copy with each kill rule turned into an allow rule that reports: the decoder runs unchanged
              and the log names every operation the kill rules would have stopped;
  report, with the working folder outside the sealed folders, as the launcher tests' layout makes it.

The ctypes seal loads ctypes before the seal, which the decoder does not. After each run the unified log's
sandbox lines for that process follow. Last, ten children sealed by the core's seal try each operation the
profile kills (read and write outside, connect, fork) once, catch the refusal and stay alive three seconds,
so each line shows whether macOS kills the process at once, later or never. It always exits 0 once it has
run: it measures.
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from daecore.document_extraction import frames, session  # noqa: E402
from tests._helpers import extracted_documents  # noqa: E402

ENTRY = Path(session.__file__).with_name('entry.py').resolve()
PROFILE_SOURCE = ROOT / 'core' / 'src' / 'decoder_macos.rs'
KILL = '(with send-signal SIGKILL)'

CHILD = r'''
import json, os, runpy, sys

mode, pieces, entry, *libraries = sys.argv[1:]
pieces = json.loads(pieces)
sys.path.extend(libraries)
from daecore_core import _native

real_seal = _native.seal_macos_decoder

def probe_seal(roots):
    # Built here, as the core builds it: one numbered parameter per folder the decoder seals.
    import ctypes
    readable = pieces['readable'] + ''.join(f' (subpath (param "R{index}"))' for index in range(len(roots)))
    text = pieces['template'].replace('{readable}', readable).replace('{helper}', pieces['helper'])
    text = text.replace('{quiet}', pieces['quiet'])
    parameters = []
    for index, root in enumerate(roots):
        parameters += [f'R{index}'.encode(), os.fsencode(root)]
    parameters += [b'BIN', os.fsencode(os.path.dirname(os.path.realpath(sys.executable)))]
    init = ctypes.CDLL('/usr/lib/libsandbox.1.dylib').sandbox_init_with_parameters
    init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p),
                     ctypes.POINTER(ctypes.c_char_p)]
    array = (ctypes.c_char_p * (len(parameters) + 1))(*parameters, None)
    error = ctypes.c_char_p()
    if init(text.encode(), 0, array, ctypes.byref(error)) != 0:
        raise OSError(f'sandbox refused the profile: {error.value!r}')

def seal(roots):
    # The readable roots must stay in the order the profile numbers them.
    roots = list(roots)
    os.write(2, f'PROBE sealing {len(roots)} roots\n'.encode())
    (real_seal if mode == 'kill' else probe_seal)(roots)
    os.write(2, b'PROBE sealed\n')

_native.seal_macos_decoder = seal
sys.argv = [entry, '--confined-posix', str(os.getppid()), *libraries]
runpy.run_path(entry, run_name='__main__')
'''


def rust_string(literal: str) -> str:
    return re.sub(r'\\\n\s*', '', literal).replace('\\"', '"')


def profile_template() -> tuple[str, str, str, str]:
    """The core's profile text with its placeholders, the readable folders, the helper device and the quiet reads."""
    source = PROFILE_SOURCE.read_text(encoding='utf-8')
    readable = re.search(r'let mut readable = String::from\(\s*"(.*?)",?\s*\);', source, re.S)
    helper = re.search(r'let helper = "(.*?)";', source)
    quiet = re.search(r'let quiet = "(.*?)";', source)
    template = re.search(r'format!\(\s*"(\(version 1\).*?)"\s*\)\)', source, re.S)
    if not (readable and helper and quiet and template) or KILL not in template.group(1):
        raise SystemExit(f'{PROFILE_SOURCE} no longer holds the profile this probe expects')
    return (rust_string(template.group(1)), rust_string(readable.group(1)), rust_string(helper.group(1)),
            rust_string(quiet.group(1)))


def pieces(template: str) -> str:
    _, readable, helper, quiet = profile_template()
    return json.dumps({'template': template, 'readable': readable, 'helper': helper, 'quiet': quiet})


def reporting(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith('(deny ') and KILL in line:
            line = '(allow ' + line[len('(deny '):].replace(KILL, '(with report)')
        lines.append(line)
    return '\n'.join(lines) + '\n'


def requests(folder: Path) -> bytes:
    stream = io.BytesIO()
    for n, suffix in enumerate(('pdf', 'html', 'docx', 'pptx'), 1):
        data = getattr(extracted_documents, suffix)(folder / f'guide.{suffix}').read_bytes()
        frames.send(stream, f'.{suffix}'.encode(), n, data)
    with ZipFile(ENTRY.with_name('warmup.zip')) as samples:
        frames.send(stream, b'.docx', 5, samples.read('sample.docx'))
    return stream.getvalue()


def dispositions(output: bytes) -> str:
    wire, seen = io.BytesIO(output), []
    try:
        frames.receive(wire, frames.READY, 0)
        seen.append('ready')
        for n in range(1, 6):
            seen.append(json.loads(frames.receive(wire, frames.RESULT, n))['disposition'])
    except Exception as exc:  # noqa: BLE001 - the frames end where the decoder stopped
        seen.append(f'then {type(exc).__name__}')
    return ', '.join(seen)


def sandbox_lines(pid: int) -> list[str]:
    time.sleep(3)  # The log may take a moment to hold the last lines.
    shown = subprocess.run(['log', 'show', '--last', '4m', '--style', 'compact', '--predicate',
                            'eventMessage CONTAINS "Sandbox: "'], capture_output=True, text=True, timeout=120)
    unique = {}
    for line in shown.stdout.splitlines():
        match = re.search(rf'\({pid}\) (\w+\(\d+\)|\w+) (\S+) ?(.*)$', line)
        if match:
            unique.setdefault((match.group(1), match.group(2), match.group(3)), 0)
            unique[(match.group(1), match.group(2), match.group(3))] += 1
    return [f'{verdict} {operation} {target} (x{count})' for (verdict, operation, target), count in unique.items()]


def run(label: str, mode: str, text: str, child: Path, libraries: list[str], stream: bytes, *,
        cwd: Path = ENTRY.parent) -> None:
    base = str(Path(sys._base_executable).resolve())
    command = [base, '-I', '-B', '-S', '-u', str(child), mode, text, str(ENTRY), *libraries]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               cwd=cwd, env={})
    try:
        output, errors = process.communicate(stream, timeout=300)
    except subprocess.TimeoutExpired:
        process.kill()
        output, errors = process.communicate()
    print(f'===== {label}: decoder exit {process.returncode}; frames: {dispositions(output)}')
    print('--- end of stderr ---')
    print(errors.decode('utf-8', 'replace')[-1500:].strip() or '(none)')
    lines = sandbox_lines(process.pid)
    print(f'--- sandbox lines for this process: {len(lines)} distinct ---')
    for line in lines[:120]:
        print('  ', line[:300])


def main() -> None:
    if sys.platform != 'darwin':
        raise SystemExit('the macOS decoder probe runs on macOS only')
    import daecore_core

    # As the tests give them: the compiled core's folder first, then this environment's packages.
    libraries = list(dict.fromkeys(str(path) for path in (
        Path(daecore_core.__file__).resolve().parents[1], Path(sysconfig.get_path('purelib')),
        Path(sysconfig.get_path('platlib')))))
    with tempfile.TemporaryDirectory() as folder:
        child = Path(folder) / 'probe_child.py'
        child.write_text(CHILD, encoding='utf-8')
        stream = requests(Path(folder))
        template = profile_template()[0]
        variants = (
            ('kill (the core seal)', 'kill', pieces(template)),
            ('mirror', 'probe', pieces(template)),
            ('refuse', 'probe', pieces(template.replace(f' {KILL}', ''))),
            ('report', 'probe', pieces(reporting(template))),
        )
        for label, mode, text in variants:
            run(label, mode, text, child, libraries, stream)
        # The launcher tests keep their program in a temporary folder, which becomes the decoder's working
        # folder, outside every sealed folder; in Daecore the working folder is the reader program's own.
        run('report, working folder outside the sealed folders', 'probe', pieces(reporting(template)), child,
            libraries, stream, cwd=Path(folder))
    kill_timing(libraries)


KILL_CHILD = r'''
import os, socket, sys, time
from pathlib import Path

operation, target, program, *libraries = sys.argv[1:]
sys.path.extend(libraries)
from daecore_core import _native

# The roots the decoder seals: its interpreter's paths, the selected packages, its program and interpreter.
roots = sorted({Path(path).resolve() for path in sys.path} | {Path(program), Path(sys.executable).resolve()})
_native.seal_macos_decoder(roots)
start = time.monotonic()

def say(text):
    os.write(1, f'{time.monotonic() - start:.3f} {text}\n'.encode())

say('sealed')
try:
    if operation == 'read':
        os.close(os.open(target, os.O_RDONLY))
    elif operation == 'write':
        os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    elif operation == 'network':
        socket.create_connection(('127.0.0.1', int(target)), timeout=2).close()
    elif operation == 'fork':
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
    say('succeeded')
except OSError as exc:
    say(f'refused, errno {exc.errno}')
for _ in range(12):
    time.sleep(0.25)
    say('alive')
say('survived')
'''


def kill_timing(libraries: list[str]) -> None:
    """Per operation, ten sealed children each try it once, catch the refusal and stay alive three seconds."""
    import secrets
    import socket

    base = str(Path(sys._base_executable).resolve())
    program = str(ENTRY.parents[1])
    print('===== does a refused operation kill the sealed process, and when? (core seal, ten runs each)')
    with tempfile.TemporaryDirectory() as folder:
        child = Path(folder) / 'kill_child.py'
        child.write_text(KILL_CHILD, encoding='utf-8')
        for operation in ('read', 'write', 'network', 'fork'):
            outcomes = []
            for repeat in range(10):
                target = Path(folder) / secrets.token_hex(8)
                listener = None
                if operation == 'read':
                    target.write_text('secret', encoding='ascii')
                argument = str(target)
                if operation == 'network':
                    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    listener.bind(('127.0.0.1', 0))
                    listener.listen(1)
                    argument = str(listener.getsockname()[1])
                process = subprocess.Popen([base, '-I', '-B', '-S', '-u', str(child), operation, argument, program,
                                            *libraries], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           cwd=ENTRY.parent, env={})
                try:
                    output, errors = process.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, errors = process.communicate()
                finally:
                    if listener is not None:
                        listener.close()
                lines = output.decode('utf-8', 'replace').split('\n')
                said = [line for line in lines if line]
                attempt = next((line for line in said if 'refused' in line or 'succeeded' in line), 'no attempt')
                last = said[-1] if said else '(nothing)'
                outcomes.append(f'exit {process.returncode}; {attempt}; last: {last}')
                if repeat == 0:
                    tail = errors.decode('utf-8', 'replace').strip().splitlines()[-2:]
                    print(f'  {operation}, first run, stderr: {tail or "(none)"}')
                    for line in sandbox_lines(process.pid)[:12]:
                        print('    ', line[:260])
            for outcome in outcomes:
                print(f'  {operation}: {outcome}')

main()
