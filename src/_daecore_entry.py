"""Shared entry stub for the ``daecore`` and ``daecore-mcp`` commands.

The pipx/uv-installed ``daecore`` console script targets this module instead
of the real CLI package directly. ``daecore update`` installs new versions
side by side under ``~/.daecore/runtime/daecore-<version>/`` and flips a
pointer at ``~/.daecore/runtime/current`` to whichever one is active -- a
real symlink on platforms that support it, and on Windows (where creating a
symlink needs a privilege most installs do not have) a small text file
whose body is the target path. The original tool environment location never
changes, so without a redirect step every invocation would keep running
the originally installed version, no matter how many updates ran
since.

This module stays free of any import from the ``daecore`` package at
module scope, and the functions below do not touch it either until the
very last step: the stub must decide which installed version handles the
command using this venv's standard library alone, so its behavior can
never depend on the package bytes it exists to route around. The real CLI
is imported lazily, on the one path where redirection is ruled out.
``python -m daecore`` shares this exact authority — ``daecore.__main__``
delegates to :func:`main` — so both public spellings select the same
runtime. ``daecore-mcp`` uses the same selector before importing its launcher.
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace


def suppress_windows_error_dialogs() -> None:
    """Set the process policy before child creation; descendants inherit it."""
    if os.name != 'nt':
        return
    import ctypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetErrorMode.restype = ctypes.c_uint
    kernel.SetErrorMode.argtypes = [ctypes.c_uint]
    kernel.SetErrorMode.restype = ctypes.c_uint
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX.
    required = 0x0001 | 0x0002 | 0x8000
    mode = kernel.GetErrorMode()
    if mode & required != required:
        kernel.SetErrorMode(mode | required)


suppress_windows_error_dialogs()

# Updated independently inside the tool seed by ``daecore update``.  The seed
# is a stable handoff point, not a second Daecore runtime; this integer lets the
# managed runtime verify that the handoff logic understands its current
# protocol without importing the full package from the seed.
LAUNCHER_PROTOCOL_VERSION = 6

# BEGIN GENERATED FILESYSTEM OBSERVATION
def path_stat(path: str | os.PathLike, *, follow_symlinks: bool = True) -> os.stat_result | None:
    """Inspect a path, returning None only when the OS confirms it is missing."""
    try:
        return Path(path).stat(follow_symlinks=follow_symlinks)
    except FileNotFoundError:
        return None

def path_exists(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test presence; non-following probes count a dangling link as present."""
    return path_stat(path, follow_symlinks=follow_symlinks) is not None

def path_is_file(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test regular-file type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISREG(info.st_mode)

def path_is_dir(path: str | os.PathLike, *, follow_symlinks: bool = True) -> bool:
    """Test directory type without suppressing inspection errors."""
    info = path_stat(path, follow_symlinks=follow_symlinks)
    return info is not None and stat.S_ISDIR(info.st_mode)

def path_is_symlink(path: str | os.PathLike) -> bool:
    """Inspect the directory entry itself; an unreadable link is not a plain file."""
    info = path_stat(path, follow_symlinks=False)
    return info is not None and stat.S_ISLNK(info.st_mode)

file_probe = SimpleNamespace(
    path_stat=path_stat,
    path_exists=path_exists,
    path_is_file=path_is_file,
    path_is_dir=path_is_dir,
    path_is_symlink=path_is_symlink,
)
# END GENERATED FILESYSTEM OBSERVATION

# BEGIN GENERATED HANDOFF ENVIRONMENT
HANDOFF_ENV_VARS = frozenset({
    'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME',
    'DAECORE_INSTALL_TRANSACTION_ID', 'DAECORE_UPDATE_CONVERGENCE',
    'DAECORE_SEED_VENV', 'DAECORE_WMI_SPAWN_COMMAND',
})

_CAPTURED_HANDOFFS = None

def capture_handoffs(source=None) -> None:
    """Move entry-time handoffs out of the environment before starting work.

    The seed stub can transfer its capture directly when it enters the package
    in the same process. Repeated entry calls cannot replace or revive values.
    """
    global _CAPTURED_HANDOFFS
    source = os.environ if source is None else source
    if _CAPTURED_HANDOFFS is None:
        _CAPTURED_HANDOFFS = {name: source[name] for name in HANDOFF_ENV_VARS if name in source}
    for name in tuple(source):
        if name.upper() in HANDOFF_ENV_VARS:
            source.pop(name)

def handoff_value(name: str, *, consume: bool = False) -> str | None:
    """Read captured transport evidence; the receiver must still validate it."""
    if _CAPTURED_HANDOFFS is None:
        return None
    return _CAPTURED_HANDOFFS.pop(name, None) if consume else _CAPTURED_HANDOFFS.get(name)

def child_environment(environ=None, *, handoff=None) -> dict[str, str]:
    """Copy ordinary configuration; forward only explicitly selected handoffs.

    Receivers still validate their evidence. Host configuration and the test
    lease are not handoffs and keep their existing inheritance.
    """
    env = {name: value for name, value in (os.environ if environ is None else environ).items()
           if name.upper() not in HANDOFF_ENV_VARS}
    if handoff:
        env.update(handoff)
    return env
# END GENERATED HANDOFF ENVIRONMENT

# Set on the child: the venv this stub is running from (the tool seed).
# The redirected runtime compares the seed's installed version against its
# own to detect an external `pipx upgrade`/reinstall that the pointer
# redirect would otherwise hide forever (see
# ``daecore.daemon.runtime.detect_seed_drift``). Exporting one env var
# leaves version comparison and reporting in the real CLI.
_SEED_ENV_VAR = "DAECORE_SEED_VENV"


def _exception_reason(exc: BaseException) -> str:
    """An exception's own words for a problem, never its class name: the
    system's text for an OS error, else the message."""
    return (getattr(exc, "strerror", None) or " ".join(str(exc).split())
            or "no further detail was reported")


def seed_manager(venv: Path) -> str | None:
    """Identify a persistent tool environment from its installer's receipt.

    A directory name or an environment hint alone cannot make a development
    environment a launcher seed. Conflicting or malformed receipts prove no owner.
    This reader also runs before the Daecore package can be imported.
    """
    if not venv.is_absolute():
        return None
    try:
        pipx = venv / 'pipx_metadata.json'
        uv = venv / 'uv-receipt.toml'
        if file_probe.path_exists(pipx) == file_probe.path_exists(uv):
            return None
        if file_probe.path_exists(pipx):
            apps = json.loads(pipx.read_text(encoding='utf-8'))['main_package']['apps']
            return 'pipx' if isinstance(apps, list) and any(
                isinstance(app, str) and app.lower() in {'daecore', 'daecore.exe'}
                for app in apps
            ) else None
        tool = tomllib.loads(uv.read_text(encoding='utf-8'))['tool']
        requirements, entrypoints = tool['requirements'], tool['entrypoints']
        if not isinstance(requirements, list) or not isinstance(entrypoints, list):
            return None
        # uv defines the first requirement as the tool target; later rows
        # are --with dependencies and do not own the environment's uninstall.
        owns_package = bool(requirements) and isinstance(requirements[0], dict) and requirements[0].get('name') == 'daecore'
        owns_command = any(
            isinstance(row, dict) and row.get('name') in {'daecore', 'daecore.exe'}
            and row.get('from', 'daecore') == 'daecore'
            and isinstance(row.get('install-path'), str)
            and Path(row['install-path']).is_absolute()
            for row in entrypoints
        )
        return 'uv' if owns_package and owns_command else None
    except (KeyError, TypeError, ValueError, OSError, RecursionError, RuntimeError):
        return None


def _managed_seed_venv(venv: Path) -> Path | None:
    return venv if seed_manager(venv) is not None else None


def _daecore_home() -> Path:
    """Return the Daecore home directory, resolved identically to
    ``daecore.paths.home()`` but without importing the ``daecore`` package.

    A ``DAECORE_HOME`` value wins only when it is non-empty after stripping
    whitespace, and is then expanded (``~``) and resolved to an absolute
    path; a whitespace-only value falls through to ``~/.daecore``. This must
    match ``daecore.paths.home()`` byte for byte: the daemon and MCP launcher
    locate ``runtime/current`` through that helper, so any divergence here
    would send the stub looking in a different directory and silently fall
    back to the stale pipx runtime -- the exact failure this stub prevents.
    """
    override = os.environ.get("DAECORE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


def _resolve_pointer(link: Path) -> Path | None:
    """Read ``runtime/current``: a symlink (POSIX) or a UTF-8 text marker (Windows).

    A broken symlink still yields its dead target so a caller can classify the
    install as broken rather than absent. An empty marker, a directory, or an
    unreadable file is ``None``. Relative symlinks are relative to the pointer's
    parent; text markers must contain an absolute path.
    """
    try:
        if file_probe.path_is_symlink(link):
            target = Path(os.readlink(link))
            return target if target.is_absolute() else link.parent / target
        if file_probe.path_is_file(link):
            text = link.read_text(encoding="utf-8").strip()
            target = Path(text) if text else None
            return target if target is not None and target.is_absolute() else None
    except (OSError, ValueError):
        return None
    return None


def _installed_sites(root: Path) -> list[Path]:
    """Venv layouts, without hiding an unreadable directory as an empty one."""
    sites = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        try:
            children = list((root / base).iterdir())
        except FileNotFoundError:
            continue
        sites.extend(
            path / "site-packages" for path in sorted(children)
            if path.name.startswith("python") and file_probe.path_is_dir(path)
        )
    return sites


def installed_package_root(runtime_root: Path) -> Path | None:
    """The one installed ``daecore`` package tree under a runtime, found without
    trusting distribution metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
        sites = list(dict.fromkeys(
            site.resolve() for site in _installed_sites(root)
            if file_probe.path_is_file(site / 'daecore' / '__init__.py')
        ))
        if len(sites) != 1:
            return None
        package = (sites[0] / "daecore").resolve()
        return package if package.is_relative_to(root) else None
    except (OSError, ValueError, RuntimeError):
        return None


def installed_distribution_evidence(runtime_root: Path) -> tuple[Path, str, str] | None:
    """``(package_root, version, RECORD)`` for the single complete Daecore
    distribution under a runtime, or ``None``."""
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        dist_dirs = [
            path for path in package_root.parent.iterdir()
            if path.name.startswith("daecore-") and path.name.endswith(".dist-info") and file_probe.path_is_dir(path)
        ]
        if len(dist_dirs) != 1 or not dist_dirs[0].resolve().is_relative_to(runtime_root.resolve()):
            return None
        metadata_text = (dist_dirs[0] / "METADATA").read_text(encoding="utf-8")
        record = (dist_dirs[0] / "RECORD").read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
        return None
    version = next(
        (
            line.partition(":")[2].strip()
            for line in metadata_text.splitlines()
            if line.lower().startswith("version:")
        ),
        "",
    )
    if not version:
        return None
    return package_root, version, record


# BEGIN GENERATED BASE INTERPRETER
def venv_base_python(runtime_root: Path) -> Path | None:
    """Read the venv's base interpreter without executing a redirector."""
    try:
        entries = dict(
            (key.strip().lower(), value.strip())
            for line in (runtime_root / 'pyvenv.cfg').read_text(encoding='utf-8').splitlines()
            for key, sep, value in (line.partition('='),) if sep
        )
        home = Path(entries.get('home', ''))
        if not home.is_absolute():
            return None
        version = entries.get('version_info') or entries.get('version', '')
        parts = version.split('.')
        versioned = (f'python{parts[0]}.{parts[1]}',) if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]) else ()
        names = ('python.exe',) if os.name == 'nt' else (*versioned, 'python', 'python3')
        for name in names:
            candidate = home / name
            if file_probe.path_is_file(candidate):
                base = candidate.resolve()
                if not file_probe.path_exists(base.parent / 'pyvenv.cfg') and not file_probe.path_exists(base.parent.parent / 'pyvenv.cfg'):
                    return base
    except (OSError, ValueError, RuntimeError, UnicodeError):
        pass
    return None
# END GENERATED BASE INTERPRETER


def runtime_target_problem(target: Path, runtime_root: Path) -> str | None:
    """The structural launch predicate; None means an intact, anchored runtime.

    This stdlib rule mirrors daecore.relay without importing it. Shared fixture tests bind the
    two implementations; neither imports or executes a candidate's package.
    """
    try:
        if not target.is_absolute():
            return "target path is not absolute"
        if target.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        # Resolve the home, but do not allow a runtime-directory junction to
        # move the authority boundary outside it.
        root = runtime_root.parent.resolve() / runtime_root.name
        resolved = target.resolve()
        if resolved.parent != root or not resolved.name.startswith("daecore-"):
            return "target is not an immediate managed runtime child"
        if resolved.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        if not file_probe.path_is_dir(resolved):
            return "target directory is missing"
        binaries = (
            ("Scripts/python.exe", "Scripts/daecore.exe", "Scripts/daecore-mcp.exe")
            if os.name == "nt" else ("bin/python", "bin/daecore", "bin/daecore-mcp")
        )
        missing = [name for name in binaries if not file_probe.path_is_file(resolved / name)]
        if missing:
            return "missing " + ", ".join(missing)
        if venv_base_python(resolved) is None:
            return "pyvenv.cfg does not name an available base interpreter"
        evidence = installed_distribution_evidence(resolved)
        if evidence is None:
            return "installed package or unique versioned distribution metadata is unavailable"
        if not evidence[2].strip():
            return "distribution RECORD is empty"
    except (OSError, ValueError, RuntimeError) as exc:
        return f"target cannot be inspected ({_exception_reason(exc)})"
    return None


def _names_runtime_entry(target: Path, runtime_root: Path) -> bool:
    """Whether a recorded update target is an entry of this home's runtime directory.

    A relative or uninspectable path counts as one, so damaged evidence is
    never read as a fresh install.
    """
    try:
        if not target.is_absolute():
            return True
        # Evidence is what the receipt names, even when that entry is now
        # an escaping link. Launch validity is a separate resolved-path check.
        if target.parent == runtime_root:
            return True
        root = runtime_root.parent.resolve() / runtime_root.name
        return target.parent.resolve() == root or target.resolve().parent == root
    except (OSError, ValueError, RuntimeError):
        return True


def _managed_evidence_mtime(home: Path) -> int | None:
    """Newest surviving managed evidence, or None when ordering is unprovable."""
    root = home / "runtime"
    timestamps: list[int] = []
    root_present = False
    try:
        for path in (root, root / "current", home / "update-state.json"):
            try:
                stamp = path.lstat().st_mtime_ns
            except FileNotFoundError:
                continue
            timestamps.append(stamp)
            if path == root:
                root_present = True
        try:
            entries = list(root.iterdir())
        except FileNotFoundError:
            if root_present:
                return None  # a broken directory link or a concurrent removal
            entries = []
        timestamps.extend(
            path.lstat().st_mtime_ns for path in entries
            if path.name.startswith("daecore-")
        )
    except OSError:
        return None
    return max(timestamps, default=None)


class DaemonRuntimeError(RuntimeError):
    """A managed installation cannot safely select its serving runtime."""


class RuntimeSelection:
    """One observation: a managed target, a fresh install, or a refusal."""

    def __init__(
        self, target: Path | None, managed: bool, problems: tuple[str, ...] = (),
        evidence_mtime: int | None = None,
    ):
        self.target = target
        self.managed = managed
        self.problems = problems
        self.evidence_mtime = evidence_mtime

    def require_target(self) -> Path | None:
        """Return the serving target, or None only for an unmanaged install."""
        if self.target is None and self.managed:
            raise DaemonRuntimeError(
                self.refusal() + ". To repair, restore access to unreadable managed state, "
                "reinstall the Daecore launcher from a valid package source, then run `daecore update`."
            )
        return self.target

    def refusal(self) -> str:
        return "No intact managed runtime is available: " + "; ".join(self.problems)


def select_runtime(home: Path, *, skip_current: bool = False) -> RuntimeSelection:
    """Select current, the committed update target, then newest intact runtime.

    An existing current entry, a named update target, or unreadable managed
    state commits this installation to managed code. With no such evidence,
    stray candidate directories belong to an uncommitted first update and
    cannot displace the seed. Mtime orders the final scan; names break ties
    in ascending order. Custody skips current when looking for its repair.
    """
    root = home / "runtime"
    current = root / "current"
    problems: list[str] = []
    managed = False
    try:
        current.lstat()
    except FileNotFoundError:
        problems.append("runtime/current: missing")
    except OSError as exc:
        managed = True
        problems.append(f"runtime/current: unreadable ({_exception_reason(exc)})")
    else:
        managed = True
        if not skip_current:
            target = _resolve_pointer(current)
            problem = runtime_target_problem(target, root) if target is not None else "unreadable or invalid pointer"
            if problem is None:
                return RuntimeSelection(target.resolve(), True)
            problems.append(f"runtime/current: {problem}")

    update_target = None
    try:
        payload = json.loads((home / "update-state.json").read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("not a JSON object")
        raw = payload.get("runtime_target")
        if raw is not None and not isinstance(raw, str):
            raise ValueError("runtime_target is not a path")
        # Every installation's release check records the interpreter it runs
        # from here, managed or not. Only an entry of this home's runtime
        # directory commits the installation to managed code.
        if raw and raw.strip() and _names_runtime_entry(Path(raw), root):
            update_target = Path(raw)
            managed = True
    except FileNotFoundError:
        # A dangling receipt link is damaged evidence, not a fresh install.
        try:
            (home / "update-state.json").lstat()
        except FileNotFoundError:
            problems.append("update-state.json: missing")
        except OSError as exc:
            managed = True
            problems.append(f"update-state.json: unreadable ({_exception_reason(exc)})")
        else:
            managed = True
            problems.append("update-state.json: broken link")
    except (OSError, ValueError) as exc:
        managed = True
        problems.append(f"update-state.json: unreadable or malformed ({_exception_reason(exc)})")
    if update_target is not None:
        problem = runtime_target_problem(update_target, root)
        if problem is None:
            return RuntimeSelection(update_target.resolve(), True)
        problems.append(f"update-state.json runtime_target: {problem}")

    try:
        entries = [path for path in root.iterdir() if path.name.startswith("daecore-")]
    except FileNotFoundError:
        entries = []
        try:
            root.lstat()
        except FileNotFoundError:
            pass
        except OSError:
            managed = True
        else:
            managed = True
    except OSError as exc:
        managed = True
        problems.append(f"runtime/daecore-*: directory unreadable ({_exception_reason(exc)})")
        return RuntimeSelection(None, managed, tuple(problems), _managed_evidence_mtime(home))
    if not managed:
        return RuntimeSelection(None, False)
    candidates = []
    for path in entries:
        try:
            candidates.append((-path.lstat().st_mtime_ns, path.name, path))
        except OSError as exc:
            problems.append(f"runtime/{path.name}: unreadable ({_exception_reason(exc)})")
    for _mtime, _name, target in sorted(candidates):
        problem = runtime_target_problem(target, root)
        if problem is None:
            return RuntimeSelection(target.resolve(), True)
        problems.append(f"runtime/{target.name}: {problem}")
    problems.append("runtime/daecore-*: no intact candidate")
    return RuntimeSelection(None, True, tuple(problems), _managed_evidence_mtime(home))


def _seed_reinstalled_after_evidence(seed: Path, evidence_mtime: int | None) -> bool:
    """Permit recovery only from a demonstrably reinstalled tool seed.

    The selector includes runtime entries, the directory, current, and the
    update state. Missing or unreadable proof cannot establish ordering.
    """
    if evidence_mtime is None or _managed_seed_venv(seed) is None:
        return False
    try:
        distributions = []
        # POSIX venvs commonly expose the same site through lib and lib64.
        for site in dict.fromkeys(path.resolve() for path in _installed_sites(seed)):
            try:
                children = list(site.iterdir())
            except FileNotFoundError:
                continue
            distributions.extend(
                path for path in children if path.name.startswith("daecore-")
                and path.name.endswith(".dist-info") and file_probe.path_is_dir(path)
            )
        if len(distributions) != 1 or not distributions[0].resolve().is_relative_to(seed.resolve()):
            return False
        installed_at = distributions[0].stat().st_mtime_ns
        return installed_at > evidence_mtime
    except (OSError, ValueError, RuntimeError):
        return False


def _reexec_target(home: Path, *, selection: RuntimeSelection | None = None) -> Path | None:
    """Select an isolated managed handoff, allow the seed, or refuse.

    Even the selected venv can import a foreign package through PYTHONPATH.
    Enter its package directly with isolated imports, without revisiting this
    stub. Broken managed evidence never silently runs the seed; a later package
    reinstall is the explicit recovery exception.
    """
    if selection is None:
        selection = select_runtime(home)
    if selection.target is not None:
        return selection.target
    own_venv = Path(sys.prefix).resolve()
    if not selection.managed or _seed_reinstalled_after_evidence(own_venv, selection.evidence_mtime):
        return None
    raise RuntimeError(
        selection.refusal() + ". To repair, restore access to unreadable managed state, "
        "reinstall the Daecore launcher "
        "from a valid package source, then run `daecore update`. The seed's "
        "Daecore distribution must be newer than all committed managed evidence."
    )


def _run_real_cli() -> int | None:
    """Fall through to the real CLI once redirection is no longer in play.

    This is the only place this module ever imports the ``daecore``
    package, and it happens lazily, right here, rather than at module
    scope. ``daecore.cli.main`` already calls ``sys.exit`` on every path
    through it, so this simply lets that propagate; wrapping it in
    ``sys.exit`` again is a harmless no-op unless that contract ever
    changes to a plain return value.
    """
    from daecore.cli import main as _cli_main
    sys.exit(_cli_main())


def _run_real_mcp() -> None:
    """Import the MCP launcher only after selecting its runtime."""
    from daecore.scripts.mcp_launcher import main as mcp_main

    mcp_main()


def main() -> None:
    """Entry point for both public console scripts, selected by executable name.

    Select before importing package code. Every managed target receives an
    isolated handoff with the original arguments and console. The handoff
    enters the package directly, so it does not invoke this stub again.
    Windows waits for the child so Ctrl-C, pipes and its exit code keep
    reaching the invoking terminal. POSIX replaces the process image.
    """
    command = "daecore-mcp" if Path(sys.argv[0]).stem.lower() == "daecore-mcp" else "daecore"
    run = _run_real_mcp if command == "daecore-mcp" else _run_real_cli
    try:
        home = _daecore_home()
        selection = select_runtime(home)
        target = _reexec_target(home, selection=selection)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"daecore: {exc}", file=sys.stderr)
        sys.exit(1)
    if target is None:
        # This stub is refreshed independently of the seed's package. Leave
        # handoffs for that package's entry without requiring newer modules.
        return run()

    target_python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # A retained runtime can have an older stub that trusts raw current and
    # redirects straight back to the target we rejected. Enter its installed
    # package directly, with isolated imports, after making our one selection.
    # These are the same public entry functions used by the console scripts.
    module = "daecore.scripts.mcp_launcher" if command == "daecore-mcp" else "daecore.cli"
    bootstrap = (
        f"import sys; sys.argv[0] = {command!r}; from {module} import main; "
        + ("main()" if command == "daecore-mcp" else "sys.exit(main())")
    )
    own_venv = Path(sys.prefix).resolve()
    # Redirect the same logical command. The selected package validates
    # attempts, install journals and update ownership before using them.
    forwarded = {}
    if command == 'daecore':
        forwarded = {name: value for name in (
            'DAECORE_SERVE_HANDOFF', 'DAECORE_SPAWN_OUTCOME', 'DAECORE_INSTALL_TRANSACTION_ID',
            'DAECORE_UPDATE_CONVERGENCE',
        ) if (value := os.environ.get(name)) is not None}
    env = child_environment(handoff=forwarded)
    if (seed := _managed_seed_venv(own_venv)) is not None:
        env[_SEED_ENV_VAR] = str(seed)
    elif runtime_target_problem(own_venv, home / 'runtime') is None:
        # An update candidate's wrapper may redirect once more. Preserve its
        # seed hint only for the final package's full provenance check.
        raw_seed = os.environ.get(_SEED_ENV_VAR)
        if raw_seed and (seed := _managed_seed_venv(Path(raw_seed))) is not None:
            env[_SEED_ENV_VAR] = str(seed)
    argv = [str(target_python), "-I", "-c", bootstrap, *sys.argv[1:]]

    if os.name == "nt":
        import ctypes
        import subprocess

        kwargs = {}
        console_window = ctypes.windll.kernel32.GetConsoleWindow
        console_window.restype = ctypes.c_void_p
        if not console_window():
            # A host without a console still owns MCP pipes. Pass its usable
            # descriptors explicitly; missing streams must never allocate one.
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
            for name in ('stdin', 'stdout', 'stderr'):
                stream = getattr(sys, name, None)
                try:
                    os.fstat(stream.fileno())
                except (AttributeError, OSError, TypeError, ValueError):
                    stream = subprocess.DEVNULL
                kwargs[name] = stream
        try:
            proc = subprocess.run(argv, env=env, **kwargs)
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(proc.returncode)
    else:
        os.execve(str(target_python), argv, env)
