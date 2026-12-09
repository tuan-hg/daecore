"""Trial tool, removed with trials.yml: find which refusals kill the confined macOS decoder.

The decoder's Seatbelt profile kills the process on any refused operation, which leaves no traceback. This
tool starts the decoder as Daecore does (same interpreter, flags, empty environment, working folder and
entry), several times. Each run writes raw markers just before and just after its seal.

  kill         the core's own seal, wrapped only to write the markers;
  refuse       the same profile without its kill, with every file open and import after the seal printed;
               the unified log then names each refused operation;
  + <rules>    the killing profile plus candidate rules for the refusals the log named;
  only <op>    everything allowed except one class of operation, which still kills outside what the real
               profile allows: the runs that die name every class the decoder needs.

The rule runs seal through ctypes, which loads ctypes before the seal. A rule that fails to compile makes
its run report the sandbox's refusal: that run measured nothing. It always exits 0 once it has run.
"""
from __future__ import annotations

import os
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
DTRACE = '(allow file-read* file-write-data file-ioctl (literal "/dev/dtracehelper"))'
CANDIDATES = (
    ('dtrace helper', DTRACE),
    ('metadata', '(allow file-read-metadata)'),
    ('dtrace helper, metadata', f'{DTRACE}\n(allow file-read-metadata)'),
    ('dtrace helper, metadata of ancestors', f'{DTRACE}\nANCESTORS'),
)
CLASSES = ('file-read-data', 'file-read-metadata', 'file-read-xattr', 'file-ioctl', 'file-write*',
           'file-map-executable', 'file-test-existence', 'mach*', 'ipc*', 'iokit*', 'process-info*',
           'process-exec*', 'process-fork', 'signal', 'sysctl*', 'system*', 'network*', 'user-preference*',
           'dynamic-code-generation', 'pseudo-tty', 'nvram*')

CHILD = r'''
import os, runpy, sys
from pathlib import Path

mode, profile, entry, *libraries = sys.argv[1:]
sys.path.extend(libraries)
from daecore_core import _native

sealed = False
real_seal = _native.seal_macos_decoder

def ancestors(roots):
    # Metadata only, for each root and the executable as spelled and as resolved, and every folder above.
    paths = set()
    for path in map(Path, (*roots, sys.executable, sys._base_executable)):
        for spelling in (path, path.resolve()):
            paths.update(map(str, (spelling, *spelling.parents)))
    return '(allow file-read-metadata ' + ' '.join(f'(literal "{path}")' for path in sorted(paths)) + ')'

def profile_seal(roots):
    import ctypes  # only in these modes: the real decoder first imports ctypes after its seal
    text, parameters = profile.replace('ANCESTORS', ancestors(roots)), []
    for index, root in enumerate(roots):
        text += f'(allow file-read* file-map-executable (subpath (param "R{index}")))\n'
        parameters += [f'R{index}'.encode(), os.fsencode(root)]
    init = ctypes.CDLL('/usr/lib/libsandbox.1.dylib').sandbox_init_with_parameters
    init.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_char_p),
                     ctypes.POINTER(ctypes.c_char_p)]
    array = (ctypes.c_char_p * (len(parameters) + 1))(*parameters, None)
    error = ctypes.c_char_p()
    status = init(text.encode(), 0, array, ctypes.byref(error))
    os.write(2, b'PROBE init returned\n')
    if status != 0:
        raise OSError(f'sandbox refused: {error.value!r}')

def seal(roots):
    global sealed
    os.write(2, b'PROBE before seal\n')
    (real_seal if mode == 'kill' else profile_seal)(roots)
    os.write(2, b'PROBE after seal\n')
    sealed = True
    print('PROBE sealed; roots:', *map(str, roots), file=sys.stderr, flush=True)

_native.seal_macos_decoder = seal

def audit(event, args):
    if sealed and mode == 'refuse' and event in {
            'open', 'os.listdir', 'os.scandir', 'os.chdir', 'ctypes.dlopen', 'import', 'subprocess.Popen',
            'os.posix_spawn', 'os.exec', 'os.fork', 'socket.connect', 'os.system', 'sys._getframe'}:
        print('PROBE', event, repr(args)[:300], file=sys.stderr, flush=True)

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
    print(done.stdout[:200])
    print('--- stderr ---')
    print(done.stderr.decode('utf-8', 'replace')[-keep:])


def paths() -> None:
    base = Path(sys._base_executable)
    print('base executable:', base, '->', base.resolve())
    for folder in (base, *base.parents):
        if folder.is_symlink():
            print('  link:', folder, '->', os.readlink(folder))


def main() -> None:
    if sys.platform != 'darwin':
        raise SystemExit('the macOS decoder probe runs on macOS only')
    libraries = list(dict.fromkeys(sysconfig.get_path(name) for name in ('purelib', 'platlib')))
    killing = killing_profile()
    paths()
    with tempfile.TemporaryDirectory() as folder:
        child = Path(folder) / 'probe_child.py'
        child.write_text(CHILD, encoding='utf-8')
        run('kill', 'kill', killing, child, libraries, 4000)
        run('refuse', 'refuse', killing.replace(KILLING_DEFAULT, '(deny default)'), child, libraries, 6000)
        for name, rules in CANDIDATES:
            run(f'+ {name}', 'allowance', f'{killing}{rules}\n', child, libraries, 2000)
        for operation in CLASSES:
            only = killing.replace(KILLING_DEFAULT, f'(allow default)\n(deny {operation} (with send-signal SIGKILL))')
            run(f'only {operation}', 'allowance', only, child, libraries, 1000)


main()
