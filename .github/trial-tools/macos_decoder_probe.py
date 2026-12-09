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
  + openssl   the copy, also reading OpenSSL's configuration file: the candidate rule.

The ctypes seal loads ctypes before the seal, which the decoder does not. After each run the unified log's
sandbox lines for that process follow. It always exits 0 once it has run: it measures.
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
OPENSSL_CONFIG = '(literal "/private/etc/ssl/openssl.cnf")'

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
    text = pieces['template'].replace('{readable}', readable + pieces['extra']).replace('{helper}', pieces['helper'])
    parameters = []
    for index, root in enumerate(roots):
        parameters += [f'R{index}'.encode(), os.fsencode(root)]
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


def profile_template() -> tuple[str, str, str]:
    """The core's profile text with its two placeholders, the readable folders and the helper device."""
    source = PROFILE_SOURCE.read_text(encoding='utf-8')
    readable = re.search(r'let mut readable = String::from\(\s*"(.*?)",?\s*\);', source, re.S)
    helper = re.search(r'let helper = "(.*?)";', source)
    template = re.search(r'format!\(\s*"(\(version 1\).*?)"\s*\)\)', source, re.S)
    if not (readable and helper and template) or KILL not in template.group(1):
        raise SystemExit(f'{PROFILE_SOURCE} no longer holds the profile this probe expects')
    return rust_string(template.group(1)), rust_string(readable.group(1)), rust_string(helper.group(1))


def pieces(template: str, *, extra: str = '') -> str:
    _, readable, helper = profile_template()
    return json.dumps({'template': template, 'readable': readable, 'helper': helper, 'extra': extra})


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


def run(label: str, mode: str, text: str, child: Path, libraries: list[str], stream: bytes) -> None:
    base = str(Path(sys._base_executable).resolve())
    command = [base, '-I', '-B', '-S', '-u', str(child), mode, text, str(ENTRY), *libraries]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               cwd=ENTRY.parent, env={})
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
            ('+ openssl configuration', 'probe', pieces(template, extra=f' {OPENSSL_CONFIG}')),
        )
        for label, mode, text in variants:
            run(label, mode, text, child, libraries, stream)


main()
