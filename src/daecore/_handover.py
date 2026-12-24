"""The file a launcher runs to give a release control of an install, update or repair.

The launcher stages a release and runs this file on its own Python, so every install meets
the newest release's code before anything it already holds. Its request is one JSON file,
and that request and the exit codes are a contract with launchers already on machines:
a later release may add fields and may not remove or rename one. Exit 0 means finished,
exit 1 means failed with the reason printed, and any other code passes through.

This is the only part of a release that runs on a launcher's Python, which can be any
version from 3.12 up and holds nothing but uv, so it imports the standard library alone and
stays valid on 3.12. It fetches the uv and the exact Python this release locks, makes a
small environment on that Python, and continues there. Nothing it does depends on a runtime
or a managed Python already being healthy, so it can repair the loss of either.

It also owns the install screen: what a person sees before the release's own renderer
exists. ``release_install`` draws through the same code, and a test keeps it matching
``daecore.term``.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

_LISTS = Path(__file__).resolve().parent / '_release'
_CONTINUE = (
    'import sys; sys.path.insert(0, sys.argv[1]); from daecore import release_install; '
    'sys.exit(release_install.main(sys.argv[2]))'
)

#: The platforms this release's locked lists cover, by uv's name for each, as a person reads them.
#: ``scripts/lock_runtime.py`` locks exactly these.
PLATFORMS = {
    'x86_64-pc-windows-msvc': 'Windows on x64',
    'x86_64-unknown-linux-gnu': 'Linux on x64 with glibc',
    'aarch64-apple-darwin': 'macOS 15 or later on Apple silicon',
}
#: The oldest macOS the locked lists run on.
MACOS_FLOOR = (15, 0)


class _Failed(RuntimeError):
    """A step failed; its message says what happened."""


# --- The install screen --------------------------------------------------------------------
# The look of ``daecore.term``, drawn with the standard library: a bold title, the shared loader
# beside the work, quiet settled rows, problems with their reasons, and a verdict. These values
# are copies of the terminal package's; tests/term/test_install_screen.py keeps them equal.

DELAY = 1.0
"""Seconds a wait runs before any loader appears."""
FRAME_SECONDS = 0.15
LABEL_COLUMN = 4
_TEXT = ' ' * LABEL_COLUMN
_FRAMES = ('⠐⠔', '⠐⠅', '⠐⠑', '⠀⠕')
_ASCII = {'✗': 'x', '‒': '-', '·': '-', '—': '--'}
_CODES = {'bold': '1', 'dim': '2', 'italic': '3', 'red': '31', 'yellow': '33'}
# Each ending's mark, the styles of its mark and the styles of its words.
_VERDICTS = {
    'failed': ('✗', ('bold', 'red'), ('bold', 'red')),
    'interrupted': ('‒', ('yellow',), ('bold',)),
}
# How an install that stopped ends, by its mode, and what stands now.
_STOPPED = {
    'provision': ('Setup did not finish', 'Nothing was installed'),
    'recover': ('Update failed', 'The interrupted update can still be finished'),
    'update': ('Update failed', 'Nothing changed'),
}
_ANSI = re.compile('\x1b\\[[0-9;]*m')
_BACKTICKED = re.compile(r'`([^`\n]+)`')


def fmt_secs(seconds: float) -> str:
    """How long something took, as every screen shows it: ``4.2s``, ``23s`` or ``1m 04s``."""
    if round(seconds, 1) < 10:
        return f'{seconds:.1f}s'
    minutes, rest = divmod(round(seconds), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def fmt_clock(seconds: float) -> str:
    """The time of work that still runs: whole seconds, so its row holds still between them."""
    minutes, rest = divmod(int(max(0.0, seconds)), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def version(value: str) -> str:
    """A version as every screen shows it: ``v0.3.1``."""
    return value if value.startswith('v') else f'v{value}'


def _isatty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is not a terminal
        return False


def _color(stream) -> bool:
    if os.environ.get('NO_COLOR'):
        return False
    return os.environ.get('FORCE_COLOR', '').strip().lower() in {'1', 'true', 'yes', 'on'} or _isatty(stream)


def _unicode(stream) -> bool:
    return 'utf' in (getattr(stream, 'encoding', '') or '').lower()


def _glyph(char: str, stream) -> str:
    return char if _unicode(stream) else _ASCII.get(char, char)


def _style(text: str, *names: str, stream) -> str:
    if not names or not _color(stream):
        return text
    return f'\x1b[{";".join(_CODES[name] for name in names)}m{text}\x1b[0m'


def _marked(text: str, stream) -> str:
    """Copy with each backticked command bold; without colour the backticks are its mark."""
    if '`' not in text or not _color(stream):
        return text
    return ''.join(_style(part, 'bold', stream=stream) if index % 2 else part
                   for index, part in enumerate(_BACKTICKED.split(text)) if part)


def _fix(action: str, stream) -> str:
    """A fix's text: a lone ``daecore`` command is bold, as a person types it."""
    if action.startswith('daecore ') and not re.search(r'[,;`]|\. |\.$', action):
        return _style(action, 'bold', stream=stream)
    return _marked(action, stream)


def _noted(note: str, stream) -> str:
    """A reason or a note as it stands beside other words, set back after a dash."""
    return _style(f'{_glyph("—", stream)} ', 'dim', stream=stream) + _style(note, 'dim', stream=stream)


def _width(stream) -> int:
    try:
        columns = os.get_terminal_size(stream.fileno()).columns
    except (AttributeError, OSError, ValueError):
        columns = 80
    return max(24, columns) - 2


def _enable_vt() -> None:
    """Let a Windows console read the escape codes the loader repaints with."""
    if os.name != 'nt':
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        for handle_id in (-11, -12):  # stdout, stderr
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:  # noqa: BLE001 - colour is cosmetic; the words still print
        pass


class Screen:
    """The install code's screen: one title, the loader beside the work, then settled rows.

    A colour UTF-8 terminal animates the loader on one row. A terminal without animation
    gets one line for a step that runs past its first second; a pipe gets only the rows that
    stay. ``started`` is the command's start, as ``time.time()``, so a later process continues
    the same clock. Drawing never fails the install: a stream that breaks only loses its words.
    """

    def __init__(self, stream=None, *, errors=None, started: float | None = None, titled: bool = False,
                 continued: tuple[str, bool, float | None] | None = None) -> None:
        self.stream = sys.stdout if stream is None else stream
        self.errors = sys.stderr if errors is None else errors
        self.started = time.time() if started is None else float(started)
        self.titled = titled
        # A step an earlier process began: its label, whether its plain line is written, and
        # its start, or None when it began with the command, as the launcher's loader does.
        self._continued = continued
        tty = _isatty(self.stream)
        self.live = tty and _color(self.stream) and _unicode(self.stream)
        self.plain_tty = tty and not self.live
        self._lock = threading.Lock()
        self._step: tuple[str, float] | None = None
        self._written = False
        self._drawn = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._timer: threading.Timer | None = None
        if tty and _color(self.stream):
            _enable_vt()

    @classmethod
    def resume(cls, state: dict | None) -> Screen:
        """The screen an earlier process handed over: the launcher's loader, or the handover's screen."""
        state = state if isinstance(state, dict) else {}
        started, label, since = state.get('started'), state.get('label'), state.get('since')
        return cls(started=started if isinstance(started, (int, float)) else None,
                   titled=state.get('titled') is True,
                   continued=(label, state.get('written') is True,
                              since if isinstance(since, (int, float)) else None)
                   if isinstance(label, str) else None)

    def state(self) -> dict:
        """What the next stage needs to continue this screen: the command's start, whether the
        title shows, and the work in progress with its own start and whether its line is written."""
        state = {'started': self.started, 'titled': self.titled}
        with self._lock:
            if self._step is not None:
                label, since = self._step
                state.update(label=label, since=since, written=self._written)
        return state

    def _write(self, stream, text: str) -> None:
        try:
            stream.write(text)
            stream.flush()
        except (OSError, ValueError, UnicodeError):
            pass

    def _elapsed(self, since: float | None = None) -> str:
        return fmt_secs(max(0.0, time.time() - (self.started if since is None else since)))

    # The title and the work in progress.

    def title(self, text: str) -> None:
        """Open the screen with its bold title, once."""
        if self.titled:
            return
        self.clear()
        self.titled = True
        self._write(self.stream, _style(text, 'bold', stream=self.stream) + '\n')

    def work(self, label: str) -> None:
        """Show ``label`` as the work in progress, after the command's first second.

        The step an earlier process began keeps its clock, and its line is never written twice.
        """
        self.clear()
        continued, self._continued = self._continued, None
        same = continued is not None and continued[0] == label
        since = (self.started if continued[2] is None else continued[2]) if same else time.time()
        with self._lock:
            self._step = (label, since)
            self._written = same and continued[1]
            self._stop = threading.Event()
        if self.live:
            self._thread = threading.Thread(target=self._animate, args=(self._stop,), daemon=True)
            self._thread.start()
        elif self.plain_tty and not self._written:
            # A terminal without animation gets one line, once this step passes its own first second.
            delay = max(0.0, self._step[1] + DELAY - time.time())
            self._timer = threading.Timer(delay, self._plain_line, args=(label,))
            self._timer.daemon = True
            self._timer.start()

    def _working(self, label: str) -> str:
        return label if label.endswith('...') else label + '...'

    def _plain_line(self, label: str) -> None:
        with self._lock:
            if self._step is None or self._step[0] != label:
                return
            self._write(self.stream, _TEXT + self._working(label) + '\n')
            self._written = True

    def _row(self, now: float) -> str:
        label, since = self._step
        frame = _FRAMES[int(max(0.0, now - (self.started + DELAY)) / FRAME_SECONDS) % len(_FRAMES)]
        lead = ' ' * (LABEL_COLUMN - len(frame) - 1)
        timing = f' {_glyph("·", self.stream)} {fmt_clock(now - since)}'
        row = (lead + _style(frame, 'bold', stream=self.stream) + ' ' + self._working(label)
               + _style(timing, 'dim', stream=self.stream))
        width = _width(self.stream)
        if len(_ANSI.sub('', row)) > width:
            # A wrapped row could not be repainted in place.
            row = lead + frame + ' ' + (self._working(label) + timing)[:max(1, width - LABEL_COLUMN)]
        return row

    def _animate(self, stop: threading.Event) -> None:
        while not stop.is_set():
            now = time.time()
            if now >= self.started + DELAY:
                with self._lock:
                    if stop.is_set() or self._step is None:
                        return
                    self._write(self.stream, '\r' + self._row(now) + '\x1b[K')
                    self._drawn = True
            stop.wait(FRAME_SECONDS)

    def clear(self) -> None:
        """End the work in progress and leave no trace of its row."""
        timer, thread = self._timer, self._thread
        self._timer = self._thread = None
        if timer is not None:
            timer.cancel()
        with self._lock:
            self._stop.set()
            self._step = None
            if self._drawn:
                self._write(self.stream, '\r\x1b[K')
                self._drawn = False
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    def done(self, label: str) -> None:
        """Settle the work in progress as one quiet row with its time."""
        since = self._step[1] if self._step is not None else self.started
        self.clear()
        timing = _style(f' {_glyph("·", self.stream)} {self._elapsed(since)}', 'dim', stream=self.stream)
        self._write(self.stream, _TEXT + label + timing + '\n')

    # Endings.

    def problem(self, text: str, reason: str | None = None, *, fix: str | None = None) -> None:
        """One problem row: its mark and words, how long its work ran, why it stopped and how to fix it. A reason that
        does not fit beside the words goes beneath them."""
        since = self._step[1] if self._step is not None else None
        self.clear()
        stream = self.errors
        row = f'  {_style(_glyph("✗", stream), "red", stream=stream)} {text}'
        if since is not None:
            row += _style(f' {_glyph("·", stream)} {self._elapsed(since)}', 'dim', stream=stream)
        reasons = (reason or '').strip().splitlines()
        beside = f'{row} {_noted(reasons[0], stream)}' if len(reasons) == 1 else ''
        if beside and (not _isatty(stream) or len(_ANSI.sub('', beside)) <= _width(stream)):
            row, reasons = beside, []
        lines = [row, *(_TEXT + '  ' + line.rstrip() for line in reasons)]
        if fix:
            lines.append(_TEXT + _style('fix:', 'italic', stream=stream) + ' ' + _fix(fix, stream))
        self._write(stream, '\n'.join(lines) + '\n')

    def _verdict(self, status: str, words: str) -> str:
        stream = self.errors
        mark, mark_styles, word_styles = _VERDICTS[status]
        return (_style(_glyph(mark, stream), *mark_styles, stream=stream) + ' '
                + _style(words, *word_styles, stream=stream)
                + _style(f' {_glyph("·", stream)} {self._elapsed()}', 'dim', stream=stream))

    def failed(self, request: dict, reason: str, *, server: str | None = None, fix: str | None = None) -> None:
        """What ended the install, then, when a title opened the screen, the command's result and what stands now.
        ``server`` is one that could not be reached."""
        text, why, what_to_do = failure_words(request.get('mode'), request['argv'], reason, server, fix)
        self.problem(text, why, fix=what_to_do)
        if self.titled:
            title, now = _STOPPED.get(request.get('mode'), _STOPPED['update'])
            now = _style(now, 'dim', stream=self.errors)
            self._write(self.errors, f'\n{self._verdict("failed", title)}\n  {now}\n')

    def cancelled(self, note: str) -> None:
        """Ctrl-C ended the install's own work: one line saying what survived."""
        self.clear()
        self._write(self.errors, f'\n{self._verdict("interrupted", "Cancelled")} {_noted(note, self.errors)}\n')


# --- Why an install stopped ------------------------------------------------------------------
# ``_daecore_entry`` keeps a copy of these two; tests/term/test_install_screen.py keeps them equal.

_SERVER = re.compile(r'https?://(?:[^/\s@]*@)?([^/:\s)`]+)')
_LOST = re.compile(r'error sending request|(?:dns|tcp connect) error|connection (?:refused|reset|closed|timed out)|'
                   r'failed to lookup address|network is unreachable|operation timed out|error reading a body from connection')


def unreachable_server(output: str) -> str | None:
    """The server that a lost connection kept uv from, or ``None`` when something else stopped it.

    Only uv's last error counts: an earlier warning can name a server that answered later.
    """
    error = re.split(r'(?m)^(?:error: |\s*× )', output)[-1]
    if not _LOST.search(error.lower()):
        return None
    return next(iter(_SERVER.findall(error)), 'the package index')


def failure_words(mode: str | None, argv: list[str], reason: str, server: str | None,
                  fix: str | None = None) -> tuple[str, str, str]:
    """An install that stopped, in words: what is missing now, why, and what to do about it."""
    what = 'Daecore' if mode == 'provision' else 'New version'
    again = ' '.join(['daecore', *(f'"{word}"' if ' ' in word else word for word in argv)])
    if server is not None:
        return (f'{what} not downloaded', f'{server} could not be reached',
                f'check the internet connection, then run `{again}`')
    return f'{what} not installed', reason, fix or again


# --- What to install, and where it can run --------------------------------------------------

def install_title(request: dict, release: str | None = None) -> str:
    """The title an install opens with, which the new version's own screen continues.

    It is the one place an install names the version it brings; its rows do not repeat it.
    """
    if request.get('mode') == 'provision':
        return f'Setting up {request["home"]}'
    artifact = request.get('artifact') or {}
    if artifact.get('kind') == 'source':
        return f'Updating from {artifact["tree"]}'
    return f'Updating to {version(release)}'


def this_platform() -> tuple[str, str]:
    """This machine as uv names a platform, and as a person reads it."""
    machine = platform.machine().lower()
    arch = {'amd64': 'x86_64', 'x86_64': 'x86_64', 'arm64': 'aarch64', 'aarch64': 'aarch64'}.get(machine, machine)
    chip = {'x86_64': 'x64', 'aarch64': 'Arm'}.get(arch, machine or 'an unknown processor')
    if sys.platform == 'win32':
        return f'{arch}-pc-windows-msvc', f'Windows on {chip}'
    if sys.platform == 'darwin':
        return f'{arch}-apple-darwin', 'macOS on Apple silicon' if arch == 'aarch64' else 'macOS on Intel'
    if sys.platform.startswith('linux'):
        glibc = platform.libc_ver()[0] == 'glibc'
        return (f'{arch}-unknown-linux-{"gnu" if glibc else "musl"}',
                f'Linux on {chip} with {"glibc" if glibc else "musl or another C library"}')
    return f'{arch}-{sys.platform}', f'{sys.platform} on {chip}'


def platform_refusal() -> tuple[str, str] | None:
    """Why this release cannot install on this machine, as a problem and its reason, or ``None``."""
    name, described = this_platform()
    where = ', '.join(PLATFORMS.values())
    if name not in PLATFORMS:
        return f'Daecore has no build for {described}', f'It installs on {where}.'
    if sys.platform == 'darwin':
        release = platform.mac_ver()[0]
        try:
            numbers = tuple(int(part) for part in release.split('.')[:2])
        except ValueError:
            numbers = ()
        if numbers and numbers < MACOS_FLOOR:
            return (f"Daecore needs macOS {MACOS_FLOOR[0]} or later",
                    f'This Mac runs macOS {release}.')
    return None


# --- Preparing the install ------------------------------------------------------------------

def _uv(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    """Run one uv step quietly; its output is shown only when it fails."""
    done = subprocess.run(
        command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8',
        errors='replace', check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if done.returncode:
        raise _Failed(done.stderr.strip() or done.stdout.strip() or f'uv {command[1]} exited {done.returncode}')
    return done.stdout


def _private_folder(staging: Path) -> Path:
    """An empty folder to run uv from, so no project's settings around the caller can redirect it."""
    folder = staging / 'handover'
    folder.mkdir()
    (folder / 'uv.toml').write_text('', encoding='utf-8')
    (folder / 'pyproject.toml').write_text(
        '[project]\nname = "daecore-handover"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n', encoding='utf-8',
    )
    return folder


def _locked_uv(request: dict, staging: Path, folder: Path) -> str:
    """The uv this release was tested with, fetched by whichever uv the launcher holds.

    uv's list of Python versions is frozen per uv release, so the launcher's uv only ever
    has to fetch this one, which knows the Python the lock names.
    """
    tools = staging / 'tools'
    _uv([request['uv'], 'pip', 'install', '--python', request['launcher_python'], '--no-deps', '--require-hashes',
         '--only-binary', ':all:', '--target', str(tools), '-r', str(_LISTS / 'tools.lock')], cwd=folder)
    return str(tools / 'bin' / ('uv.exe' if os.name == 'nt' else 'uv'))


def _managed_python(uv: str, root: Path, folder: Path) -> str:
    """Install the exact Python the lock names, in a folder only Daecore uses."""
    wanted = (_LISTS / 'python-version').read_text(encoding='utf-8').strip()
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'UV_PYTHON_INSTALL_DIR': str(root)}
    _uv([uv, 'python', 'install', wanted, '--no-bin', '--no-registry'], cwd=folder, env=env)
    return _uv([uv, 'python', 'find', '--python-preference', 'only-managed', '--no-project', wanted],
               cwd=folder, env=env).strip()


def _small_environment(uv: str, python: str, staging: Path, folder: Path) -> str:
    """An environment on the managed Python holding what the rest of the install imports."""
    environment = staging / 'environment'
    _uv([uv, 'venv', '--no-python-downloads', '--python', python, str(environment)], cwd=folder)
    interpreter = str(environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    _uv([uv, 'pip', 'install', '--python', interpreter, '--no-deps', '--require-hashes', '--only-binary', ':all:',
         '-r', str(_LISTS / 'handover.lock')], cwd=folder)
    return interpreter


def console_handoff_kwargs() -> dict:
    """Keep the next stage on this console, or on a windowless host's pipes."""
    if os.name != 'nt':
        return {}
    import ctypes

    console_window = ctypes.windll.kernel32.GetConsoleWindow
    console_window.restype = ctypes.c_void_p
    if console_window():
        return {'creationflags': 0}
    kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW}
    for name in ('stdin', 'stdout', 'stderr'):
        stream = getattr(sys, name, None)
        try:
            os.fstat(stream.fileno())
        except (AttributeError, OSError, TypeError, ValueError):
            stream = subprocess.DEVNULL
        kwargs[name] = stream
    return kwargs


def _wait_for_child(command: list[str], **options) -> int:
    """Run the next stage on this terminal and return its exit code; an interrupt is the child's to handle.

    The launcher's ``wait_for_child`` does the same. This file cannot import it, because it
    also runs from a recovery kit under whatever launcher is on the machine.
    """
    with subprocess.Popen(command, **console_handoff_kwargs(), **options) as child:
        while True:
            try:
                return child.wait()
            except KeyboardInterrupt:
                continue


def _surviving_candidate() -> str | None:
    """The interpreter of the update this recovery kit belongs to, if it is still there.

    Recovery needs nothing fetched then, which is how a machine with no network finishes.
    """
    try:
        request = json.loads((Path(__file__).resolve().parents[2] / 'request.json').read_text(encoding='utf-8'))
        interpreter = Path(request['candidate']) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(interpreter) if interpreter.is_file() else None


def install_rows(request: dict) -> tuple[str, str]:
    """The install row's words while it works and once it is done.

    First run builds only the runtime at this point: setup still has to prepare the models and
    connect the agents, so its row says "runtime" and cannot read as a finished installation.
    """
    if request.get('mode') == 'provision':
        return 'Installing the runtime', 'Runtime installed'
    return 'Installing', 'Installed'


def _opening(screen: Screen, request: dict) -> None:
    """What the screen shows while the install is prepared.

    First run always installs, so it opens with its title. An update shows the loader alone
    until the next stage knows whether there is anything to install.
    """
    mode = request['mode']
    if mode == 'provision':
        screen.title(install_title(request))
        screen.work(install_rows(request)[0])
    elif mode == 'recover':
        screen.work('Finishing the interrupted update')
    else:
        screen.work('Checking for updates')


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    request = json.loads(Path(arguments[0]).read_text(encoding='utf-8'))
    staging = Path(request['staging'])
    screen = Screen.resume(request.get('screen'))
    refusal = platform_refusal()
    if refusal is not None:
        screen.problem(*refusal)
        return 1
    interpreter = _surviving_candidate() if request['mode'] == 'recover' else None
    if interpreter is None:
        if not request.get('uv'):
            # Only a recovery kit is run by a launcher that has lost its uv, and its candidate is gone too.
            screen.problem('The uv Daecore installs with is missing', fix='reinstall the Daecore command')
            return 1
        try:
            _opening(screen, request)
            folder = _private_folder(staging)
            uv = _locked_uv(request, staging, folder)
            python = _managed_python(uv, Path(request['python_root']), folder)
            interpreter = _small_environment(uv, python, staging, folder)
        except (_Failed, OSError) as exc:
            screen.failed(request, str(exc), server=unreachable_server(str(exc)))
            return 1
        except KeyboardInterrupt:
            screen.cancelled('nothing was installed' if request['mode'] == 'provision' else 'nothing changed')
            return 130
        request = {**request, 'uv': uv, 'python': python}
    # The next stage takes over the row, with its clock and line; its loader returns at once,
    # since a second has passed.
    state = screen.state()
    screen.clear()
    continued = staging / 'install-request.json'
    continued.write_text(json.dumps({**request, 'screen': state}), encoding='utf-8')
    package_parent = str(Path(__file__).resolve().parent.parent)
    return _wait_for_child([interpreter, '-I', '-c', _CONTINUE, package_parent, str(continued)])


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Interrupted before the screen existed, or after the next stage had the terminal.
        raise SystemExit(130) from None
