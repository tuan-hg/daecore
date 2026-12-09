"""Structural installed-runtime fixtures for pointer and custody tests."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock


def site_packages(target: Path) -> Path:
    """The folder this system's installer gives a runtime's packages, for the running Python."""
    if sys.platform == "win32":
        return target / "Lib" / "site-packages"
    return target / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"


def write_installed_package(target: Path) -> None:
    """Lay out the files a runtime's installed release holds."""
    site = site_packages(target)
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "_handover.py").write_text("")
    (site / "_daecore_entry.py").write_text("")
    dist = site / "daecore-1.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: daecore\nVersion: 1.0.0\n")
    (dist / "RECORD").write_text("daecore/__init__.py,,\n")


def make_runtime_target(home_dir: Path, name: str = "daecore-1.0.0", *, verified: bool = True) -> Path:
    """Materialise a tracked runtime; ordinary fixtures represent verified installs."""
    target = home_dir / "runtime" / name
    py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
    py_dir.mkdir(parents=True)
    base = Path(getattr(sys, '_base_executable', sys.executable)).resolve().parent
    (target / 'pyvenv.cfg').write_text(f'home = {base}\ninclude-system-site-packages = false\n')
    programs = ("python.exe", "pythonw.exe", "daecore.exe", "daecore-mcp.exe") if sys.platform == "win32" else (
        "python", "daecore", "daecore-mcp",
    )
    for program in programs:
        (py_dir / program).write_text("")
    write_installed_package(target)
    from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome

    enroll_runtime(target)
    if verified:
        record_runtime_outcome(target, verified=True)
    return target


def entry_python(target: Path) -> str:
    """The interpreter the console stub hands a selected runtime to."""
    return str(target / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))


def run_entry(entry, *argv: str) -> tuple[str, object]:
    """Run the console stub's main once without leaving the test process.

    Returns ``("exec", interpreter)`` for a handoff to a selected runtime,
    ``("run", "cli" | "mcp")`` when it falls through to this package's entry,
    or ``("refused", exit code)`` when selection refuses.
    """
    ran: list[str] = []
    with mock.patch("sys.argv", list(argv or ("daecore",))), \
         mock.patch("daecore.cli.main", side_effect=lambda: ran.append("cli") or 0), \
         mock.patch("daecore.scripts.mcp_launcher.main", side_effect=lambda: ran.append("mcp")), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)) as child, \
         mock.patch("os.execve") as execve:
        try:
            entry.main()
            code = None
        except SystemExit as stopped:
            code = stopped.code
    if child.called:
        return "exec", child.call_args.args[0][0]
    if execve.called:
        return "exec", execve.call_args.args[0]
    if ran:
        return "run", ran[0]
    return "refused", code
