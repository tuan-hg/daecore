"""Select and inspect managed runtimes before importing candidate package code.

The seed launcher and standalone relay embed these same standard-library rules.
Managed evidence and launch eligibility remain separate decisions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.relay_support import diagnostics


def read_runtime_pointer(link: Path, *, max_bytes: int | None = None) -> Path | None:
    """Read ``runtime/current``: a symlink (POSIX) or a UTF-8 text marker (Windows).

    A broken symlink still yields its dead target so a caller can classify the
    install as broken rather than absent. An empty marker, a directory, or an
    unreadable file is ``None``. Relative symlinks are relative to the pointer's
    parent; text markers must contain an absolute path.
    """
    try:
        if file_probe.path_is_symlink(link):
            value = os.readlink(link)
            if max_bytes is not None and len(value.encode('utf-8')) > max_bytes:
                return None
            target = Path(value)
            return target if target.is_absolute() else link.parent / target
        if file_probe.path_is_file(link):
            if max_bytes is None:
                text = link.read_text(encoding="utf-8").strip()
            else:
                with link.open('rb') as handle:
                    raw = handle.read(max_bytes + 1)
                if len(raw) > max_bytes:
                    return None
                text = raw.decode('utf-8').strip()
            target = Path(text) if text else None
            return target if target is not None and target.is_absolute() else None
    except (OSError, ValueError):
        return None
    return None


def installed_sites(root: Path) -> list[Path]:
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
            site.resolve() for site in installed_sites(root)
            if file_probe.path_is_file(site / "daecore" / "__init__.py")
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


def runtime_target_problem(target: Path, runtime_root: Path) -> str | None:
    """The structural launch predicate; None means an intact, anchored runtime.

    The standalone entry and relay embed this same source; checking a target
    never imports or executes its package.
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
        return _runtime_files_problem(resolved)
    except (OSError, ValueError, RuntimeError) as exc:
        return f"target cannot be inspected ({diagnostics.exception_reason(exc)})"


def _runtime_files_problem(resolved: Path) -> str | None:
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
    """Select current, the committed update target, then newest verified eligible runtime.

    An existing current entry, a named update target, or unreadable managed
    state commits this installation to managed code. With no such evidence,
    stray candidate directories belong to an uncommitted first update and
    cannot displace the seed. Mtime orders the final scan; names break ties
    in ascending order. Custody skips current when looking for its repair.
    """
    return _RuntimeSelector(home).select(skip_current=skip_current)


class _RuntimeSelector:
    """Keep one ordered observation of managed evidence and eligible targets."""

    def __init__(self, home: Path):
        self.home = home
        self.root = home / 'runtime'
        self.current = self.root / 'current'
        self.problems: list[str] = []
        self.managed = False

    def select(self, *, skip_current: bool) -> RuntimeSelection:
        current = self._from_current(skip_current)
        if current is not None:
            return current
        recorded = self._from_receipt()
        if recorded is not None:
            return recorded
        return self._from_fallback()

    def _from_current(self, skip_current: bool) -> RuntimeSelection | None:
        try:
            self.current.lstat()
        except FileNotFoundError:
            self.problems.append("runtime/current: missing")
        except OSError as exc:
            self.managed = True
            self.problems.append(f"runtime/current: unreadable ({diagnostics.exception_reason(exc)})")
        else:
            self.managed = True
            if not skip_current:
                target = read_runtime_pointer(self.current)
                problem = runtime_target_problem(target, self.root) if target is not None else "unreadable or invalid pointer"
                if problem is None:
                    return RuntimeSelection(target.resolve(), True)
                self.problems.append(f"runtime/current: {problem}")
        return None

    def _receipt_target(self) -> Path | None:
        update_target = None
        try:
            payload = json.loads((self.home / "update-state.json").read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("not a JSON object")
            raw = payload.get("runtime_target")
            if raw is not None and not isinstance(raw, str):
                raise ValueError("runtime_target is not a path")
            # Every installation's release check records the interpreter it runs
            # from here, managed or not. Only an entry of this home's runtime
            # directory commits the installation to managed code.
            if raw and raw.strip() and _names_runtime_entry(Path(raw), self.root):
                update_target = Path(raw)
                self.managed = True
        except FileNotFoundError:
            # A dangling receipt link is damaged evidence, not a fresh install.
            try:
                (self.home / "update-state.json").lstat()
            except FileNotFoundError:
                self.problems.append("update-state.json: missing")
            except OSError as exc:
                self.managed = True
                self.problems.append(f"update-state.json: unreadable ({diagnostics.exception_reason(exc)})")
            else:
                self.managed = True
                self.problems.append("update-state.json: broken link")
        except (OSError, ValueError) as exc:
            self.managed = True
            self.problems.append(f"update-state.json: unreadable or malformed ({diagnostics.exception_reason(exc)})")
        return update_target

    def _from_receipt(self) -> RuntimeSelection | None:
        update_target = self._receipt_target()
        if update_target is not None:
            problem = runtime_target_problem(update_target, self.root) or runtime_use.runtime_fallback_problem(update_target)
            if problem is None:
                return RuntimeSelection(update_target.resolve(), True)
            self.problems.append(f"update-state.json runtime_target: {problem}")
        return None

    def _ordered_targets(self, entries):
        candidates = []
        for path in entries:
            try:
                candidates.append((-path.lstat().st_mtime_ns, path.name, path))
            except OSError as exc:
                self.problems.append(f"runtime/{path.name}: unreadable ({diagnostics.exception_reason(exc)})")
        return sorted(candidates)

    def _from_fallback(self) -> RuntimeSelection:
        try:
            entries = [path for path in self.root.iterdir() if path.name.startswith("daecore-")]
        except FileNotFoundError:
            entries = []
            try:
                self.root.lstat()
            except FileNotFoundError:
                pass
            except OSError:
                self.managed = True
            else:
                self.managed = True
        except OSError as exc:
            self.managed = True
            self.problems.append(f"runtime/daecore-*: directory unreadable ({diagnostics.exception_reason(exc)})")
            return RuntimeSelection(None, self.managed, tuple(self.problems), _managed_evidence_mtime(self.home))
        if not self.managed:
            return RuntimeSelection(None, False)
        for _mtime, _name, target in self._ordered_targets(entries):
            problem = runtime_target_problem(target, self.root) or runtime_use.runtime_fallback_problem(target)
            if problem is None:
                return RuntimeSelection(target.resolve(), True)
            self.problems.append(f"runtime/{target.name}: {problem}")
        self.problems.append("runtime/daecore-*: no verified eligible candidate")
        return RuntimeSelection(None, True, tuple(self.problems), _managed_evidence_mtime(self.home))


def runtime_python(selection: RuntimeSelection) -> Path | None:
    """Select the managed interpreter; only a seed-only install returns None.

    Broken or unreadable managed state is never permission to run the seed's
    package. Runtime selection and its repair policy have this single owner.
    """
    target = selection.require_target()
    return target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python') if target else None
