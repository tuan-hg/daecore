"""Trial tool, removed with trials.yml: show what the confined macOS decoder does just before it is killed.

The decoder's Seatbelt profile kills the process on any refused operation, which leaves no traceback and,
on the hosted Macs, no report in the unified log either. This tool starts the decoder as Daecore does (same
interpreter, flags, empty environment, working folder and entry), several times:

  kill       the core's own seal, wrapped only to mark when it applies; an audit hook prints every file
             open, import and library load after that mark, so the last lines before the kill locate the
             refusal;
  refuse     the same profile without its kill, so a refusal Python can see becomes a traceback;
  + <class>  the killing profile plus one broad allowance. A refusal Python never sees, such as the loader's
             own path lookups, still ends in the kill unless its class is allowed, so the runs that reach
             their end name the class. These seal through ctypes, which loads ctypes before the seal:
             `+ nothing` adds no rule and tells that difference apart from the rules.

It also prints what the interpreter and the readers' native modules link to. It always exits 0 once it has
run: it measures.
"""
from __future__ import annotations

import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'src' / 'daecore' / 'document_extraction' / 'entry.py'
PROFILE_SOURCE = ROOT / 'core' / 'src' / 'decoder_macos.rs'
KILLING_DEFAULT = '(deny default (with send-signal SIGKILL))'
# A rule that fails to compile makes its run report the sandbox's refusal: that run measured nothing.
ALLOWANCES = (
    ('nothing', ''),
    ('file metadata', '(allow file-read-metadata)'),
    ('file reads', '(allow file-read*)'),
    ('library maps', '(allow file-read* file-map-executable)'),
    ('file writes', '(allow file-write*)'),
    ('mach lookups', '(allow mach-lookup)'),
    ('shared memory', '(allow ipc-posix-shm*)'),
    ('devices', '(allow file-read* file-write-data file-ioctl (subpath "/dev"))'),
    ('iokit', '(allow iokit-open)'),
    ('preferences', '(allow user-preference-read)'),
    ('processes', '(allow process-exec* process-fork)'),
    ('network', '(allow network* system-socket)'),
    ('everything', '(allow default)'),
)

CHILD = r'''
import os, runpy, sys

mode, profile, entry, *libraries = sys.argv[1:]
sys.path.extend(libraries)
from daecore_core import _native

sealed = False
real_seal = _native.seal_macos_decoder

def profile_seal(roots):
    import ctypes  # only in these modes: the real decoder first imports ctypes after its seal
    text, parameters = profile, []
    for index, root in enumerate(roots):
        text += f'(allow file-read* file-map-executable (subpath (param "R{index}")))\n'
        parameters += [f'R{index}'.encode(), os.fsencode(root)]
    init = ctypes.CDLL('/usr/lib/libsandbox.1.dylib').sandbox_init_with_parameters
    init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p),
                     ctypes.POINTER(ctypes.c_char_p)]
    array = (ctypes.c_char_p * (len(parameters) + 1))(*parameters, None)
    error = ctypes.c_char_p()
    if init(text.encode(), 0, array, ctypes.byref(error)) != 0:
        raise OSError(f'sandbox refused: {error.value!r}')

def seal(roots):
    global sealed
    (real_seal if mode == 'kill' else profile_seal)(roots)
    sealed = True
    print('PROBE sealed; roots:', *map(str, roots), file=sys.stderr, flush=True)

_native.seal_macos_decoder = seal

def audit(event, args):
    if sealed and mode != 'allowance' and event in {
            'open', 'os.listdir', 'os.scandir', 'os.chdir', 'ctypes.dlopen', 'import', 'subprocess.Popen',
            'os.posix_spawn', 'os.exec', 'os.fork', 'socket.connect', 'os.system', 'sys._getframe'}:
        print('PROBE', event, repr(args)[:400], file=sys.stderr, flush=True)

sys.addaudithook(audit)
sys.argv = [entry, '--confined-posix', str(os.getppid()), *libraries]
try:
    runpy.run_path(entry, run_name='__main__')
except BaseException:
    import traceback
    print('PROBE raised:', file=sys.stderr, flush=True)
    traceback.print_exc()
    raise
'''


def killing_profile() -> str:
    source = PROFILE_SOURCE.read_text(encoding='utf-8')
    match = re.search(r'String::from\("(.*?)"\);', source, re.S)
    if match is None or KILLING_DEFAULT not in match.group(1):
        raise SystemExit(f'{PROFILE_SOURCE} no longer holds the profile this probe expects')
    return match.group(1).replace('\\"', '"')


def run(label: str, mode: str, profile: str, child: Path, libraries: list[str], keep: int) -> None:
    command = [sys._base_executable, '-I', '-B', '-S', '-u', str(child), mode, profile, str(ENTRY), *libraries]
    done = subprocess.run(command, input=b'', capture_output=True, timeout=180, cwd=ENTRY.parent, env={})
    print(f'===== {label}: decoder exit {done.returncode}')
    print('--- stdout (frames) ---')
    print(done.stdout[:keep // 15])
    print('--- stderr ---')
    print(done.stderr.decode('utf-8', 'replace')[-keep:])


def linked_libraries(libraries: list[str]) -> None:
    dynload = Path(sysconfig.get_path('platstdlib')) / 'lib-dynload'
    files = [Path(sys._base_executable).resolve()]
    for pattern in ('_ctypes*.so', 'pyexpat*.so', '_elementtree*.so', 'zlib*.so', '_struct*.so'):
        files += sorted(dynload.glob(pattern))
    for root in map(Path, libraries):
        for pattern in ('pypdfium2_raw/*.dylib', 'lxml/etree*.so', 'daecore_core/*.so'):
            files += sorted(root.glob(pattern))
    for path in files:
        done = subprocess.run(['otool', '-L', str(path)], capture_output=True, text=True)
        print(done.stdout or done.stderr)


def main() -> None:
    if sys.platform != 'darwin':
        raise SystemExit('the macOS decoder probe runs on macOS only')
    libraries = list(dict.fromkeys(sysconfig.get_path(name) for name in ('purelib', 'platlib')))
    killing = killing_profile()
    linked_libraries(libraries)
    with tempfile.TemporaryDirectory() as folder:
        child = Path(folder) / 'probe_child.py'
        child.write_text(CHILD, encoding='utf-8')
        run('kill', 'kill', killing, child, libraries, 60000)
        run('refuse', 'refuse', killing.replace(KILLING_DEFAULT, '(deny default)'), child, libraries, 60000)
        for name, rule in ALLOWANCES:
            run(f'+ {name}', 'allowance', f'{killing}{rule}\n', child, libraries, 3000)


main()
