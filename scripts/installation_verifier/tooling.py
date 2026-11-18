"""Persistent verifier tooling and content-addressed model-blob reuse.

Run state remains disposable.  Only two installation-independent inputs are
kept between runs: a pinned pipx interpreter and Daecore's immutable verified
model blobs.  Both live under a sentinel-owned verifier root, never under the
operator's Daecore home, model cache, Python user site, or host profile.

The blob cache is an optimization, not evidence.  A run links or copies blobs
into its own model home and the installed candidate re-verifies them through
the normal model-serving boundary.  Release profiles deliberately bypass it
and prove anonymous cold acquisition instead.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid
import venv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from installation_verifier import sandbox

PIPX_VERSION = "1.12.0"
MODEL_CACHE_MAX_BYTES = 12 * 1024**3
SENTINEL_NAME = ".daecore-verifier-tooling.json"
SENTINEL_SCHEMA = "daecore.installation-verifier-tooling.v1"
DEFAULT_ROOT = sandbox.VERIFIER_STATE_ROOT / "tooling"
_BLOB_RE = re.compile(r"^[0-9a-f]{64}$")


class ToolingError(RuntimeError):
    """Verifier tooling is unavailable or cannot be trusted."""


class ToolingCustodyError(ToolingError):
    """Other accounts can open or change the verifier's tooling folder."""

    def __init__(self, path: Path) -> None:
        super().__init__(f'verifier tooling root is not private to its owner: {path}')
        self.path = str(path)


@dataclass(frozen=True)
class InstallerRuntime:
    python: Path
    version: str
    python_version: str
    managed: bool


@contextlib.contextmanager
def ensure_installer(installer: str, root: Path, explicit: Path | None = None) -> Iterator[InstallerRuntime]:
    """Use pinned pipx or the verifier interpreter's installed uv package."""
    if installer == 'pipx':
        with ensure_pipx(root, explicit) as runtime:
            yield runtime
        return
    if installer != 'uv' or explicit is not None:
        raise ToolingError('uv uses the verifier interpreter; --pipx-python applies only to pipx')
    from importlib.metadata import PackageNotFoundError, version

    try:
        uv_version = version('uv')
        import uv

        executable = Path(uv.find_uv_bin())
        if not executable.is_file():
            raise ToolingError('the verifier interpreter has no usable uv executable')
    except PackageNotFoundError as exc:
        raise ToolingError('install uv in the verifier development environment first') from exc
    yield InstallerRuntime(Path(sys.executable), uv_version,
                           '.'.join(str(part) for part in sys.version_info[:3]), False)


@dataclass(frozen=True)
class BlobTransfer:
    files: int = 0
    bytes: int = 0
    linked: int = 0
    copied: int = 0
    rejected: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "files": self.files,
            "bytes": self.bytes,
            "linked": self.linked,
            "copied": self.copied,
            "rejected": self.rejected,
        }


def _python_in(venv_root: Path) -> Path:
    if os.name == "nt":
        return venv_root / "Scripts" / "python.exe"
    return venv_root / "bin" / "python"


def _sentinel_payload(root: Path) -> dict[str, object]:
    return {
        "schema": SENTINEL_SCHEMA,
        "canonical_path": str(root.resolve()),
        "created_by_pid": os.getpid(),
    }


def ensure_root(path: Path | None = None) -> Path:
    """Create or validate the persistent verifier-owned root."""
    root = Path(path or DEFAULT_ROOT).absolute()
    sentinel = root / SENTINEL_NAME
    created = False
    try:
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        created = True
    except FileExistsError:
        pass
    if not created and os.name != 'nt' and stat.S_ISDIR(root.lstat().st_mode):
        # Name the folder and its fix before holding it refuses group or
        # world write there as an untrusted directory; links stay with the walk.
        _require_root_custody(root, None)
    with _held_directory(root):
        user_sid = sandbox._windows_user_sid() if os.name == 'nt' else None
        if created and user_sid is not None:
            if sandbox._windows_path_security(root).get('owner_sid') != user_sid:
                raise ToolingError(f'verifier tooling root has a foreign owner: {root}')
            sandbox._restrict_windows_base(root, user_sid)
        _require_root_custody(root, user_sid)
        if created:
            staged = root / f".{SENTINEL_NAME}.{uuid.uuid4().hex}.staged"
            staged.write_text(
                json.dumps(_sentinel_payload(root), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(staged, sentinel)
        elif root.is_dir() and not sentinel.is_file():
            # A peer may have created the directory but not yet published its
            # sentinel. A crashed or foreign creator remains untrusted after this
            # bounded wait; existence alone never adopts the root.
            deadline = time.monotonic() + 2.0
            while not sentinel.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
        if not root.is_dir() or not sentinel.is_file():
            raise ToolingError(
                f"refusing an existing verifier tooling root without its sentinel: {root}"
            )
        try:
            info = sentinel.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 65536):
                raise ToolingError('verifier tooling sentinel has unsafe custody or size')
            payload = json.loads(sentinel.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ToolingError(f"verifier tooling sentinel is unreadable: {root}") from exc
        # The held walk above refused every link and junction, so resolving
        # here only spells out the same folder, such as a short 8.3 name.
        if (
            not isinstance(payload, dict) or payload.get("schema") != SENTINEL_SCHEMA
            or Path(str(payload.get("canonical_path", ""))) != root.resolve()
        ):
            raise ToolingError(f"verifier tooling sentinel does not own {root}")
        return root


@contextlib.contextmanager
def _held_directory(path: Path):
    """Keep executable-cache ancestors physical and stable while using them."""
    with contextlib.ExitStack() as held:
        for directory in (*reversed(path.parents), path):
            if os.name == 'nt':
                import _winapi

                handle = _winapi.CreateFile(str(directory), 1, 3, 0, 3, 0x02200000, 0)
                held.callback(_winapi.CloseHandle, handle)
            info = directory.lstat()
            if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                    or os.name != 'nt' and (info.st_uid not in {0, os.getuid()}
                        or info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX)):
                raise ToolingError(f'verifier tooling has an untrusted directory: {directory}')
        yield


def _require_root_custody(root: Path, user_sid: str | None) -> None:
    if user_sid is not None:
        if not sandbox._windows_base_acl_is_private(sandbox._windows_path_security(root), user_sid):
            raise ToolingCustodyError(root)
    else:
        info = root.lstat()
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ToolingCustodyError(root)


def _restrict_staged_tree(root: Path) -> None:
    """Drop group and other write from code this verifier just staged itself.

    The stdlib venv copies its templates' modes and pip honours the caller's
    umask, so a group-writable Python installation or a 002 umask would
    otherwise leave the verifier's own cache untrusted. The staged tree sits
    inside the private tooling root, so no other user can change it first.
    Links are never followed; Windows custody is governed by ACLs instead.
    """
    if os.name == 'nt':
        return
    for directory, dirs, files in os.walk(root, followlinks=False):
        for path in (Path(directory), *(Path(directory) / name for name in (*dirs, *files))):
            info = path.lstat()
            if not stat.S_ISLNK(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o022:
                os.chmod(path, stat.S_IMODE(info.st_mode) & ~0o022)


def _require_executable_tree(root: Path, *, descendants: bool = True) -> None:
    """Refuse unsafe cached code before asking that code to report its identity."""
    if os.name == 'nt':
        owner = sandbox._windows_user_sid()
        allowed = {owner, 'S-1-5-18', 'S-1-5-32-544'}
        # File write/append, directory delete-child, delete, ownership/DACL
        # changes and generic write/all. Read-only sandbox grants are harmless.
        writes = 0x40000000 | 0x10000000 | 0xD0046
        records = (sandbox._windows_path_security(root, descendants=True) if descendants
                   else [sandbox._windows_path_security(root)])
        for security in records:
            if security.get('owner_sid') not in allowed or security.get('dacl_present') is not True:
                raise ToolingError('verifier executable cache has a foreign owner')
            for rule in security['rules']:
                if (rule['type'] == 'Allow'
                        and rule['rights'] & writes and rule['sid'] not in allowed | {'S-1-3-4'}):
                    raise ToolingError(f'verifier executable cache permits an untrusted writer: {security.get("path", root)}')
    tree = os.walk(root, followlinks=False) if descendants else ((root, (), ()),)
    for directory, dirs, files in tree:
        for path in (Path(directory), *(Path(directory) / name for name in (*dirs, *files))):
            info = path.lstat()
            # CPython's venv producer creates this exact internal alias on
            # 64-bit Linux, even when interpreter symlinks are disabled.
            if (os.name != 'nt' and path == root / 'lib64' and stat.S_ISLNK(info.st_mode)
                    and info.st_uid == os.getuid() and os.readlink(path) == 'lib'
                    and (root / 'lib').is_dir() and not (root / 'lib').is_symlink()):
                continue
            if (not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
                    or getattr(info, 'st_file_attributes', 0) & 0x400
                    or stat.S_ISREG(info.st_mode) and info.st_nlink != 1
                    or os.name != 'nt' and (info.st_uid != os.getuid() or info.st_mode & 0o022)):
                raise ToolingError(f'verifier executable cache has unsafe custody: {path}')


def _inside(root: Path, candidate: Path) -> Path:
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ToolingError(f"tooling path escapes its owned root: {resolved}") from exc
    return resolved


def _remove_owned(root: Path, target: Path) -> None:
    resolved = _inside(root, target)
    if resolved == root.resolve():
        raise ToolingError("refusing to remove the verifier tooling root")
    if resolved.exists():
        shutil.rmtree(resolved)


@contextlib.contextmanager
def _exclusive_lock(
    root: Path,
    *,
    timeout: float = 300.0,
    name: str = ".tooling.lock",
) -> Iterator[IO[bytes]]:
    """Hold one cross-process byte-range lock for tooling mutations."""
    with _held_directory(root):
        _require_root_custody(root, sandbox._windows_user_sid() if os.name == 'nt' else None)
        if Path(name).name != name or not name:
            raise ToolingError("verifier tooling lock name must be one filename")
        path = root / name
        handle = path.open("a+b")
        info = os.fstat(handle.fileno())
        named = path.lstat()
        if (not stat.S_ISREG(named.st_mode) or getattr(named, 'st_file_attributes', 0) & 0x400
                or info.st_nlink != 1 or (info.st_dev, info.st_ino) != (named.st_dev, named.st_ino)):
            handle.close()
            raise ToolingError('verifier tooling lock is not a single regular file')
        # A Windows byte-range lock also blocks reading that byte. Inspect the
        # length without reading it, then let the acquisition loop handle a busy
        # owner. Append mode safely initializes an empty file before locking.
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        deadline = time.monotonic() + timeout
        locked = False
        try:
            while True:
                try:
                    if os.name == "nt":
                        import msvcrt

                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise ToolingError("verifier tooling lock timed out") from exc
                    time.sleep(0.1)
            yield handle
        finally:
            try:
                if not locked:
                    pass
                elif os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()


def _pipx_version(python: Path) -> str:
    try:
        done = subprocess.run(
            [str(python), "-I", "-X", "utf8", "-m", "pipx", "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolingError(f"pipx interpreter could not run: {python}") from exc
    version = done.stdout.strip()
    if done.returncode != 0 or not version:
        raise ToolingError(f"interpreter does not provide pipx: {python}")
    return version


def _python_version(python: Path) -> str:
    try:
        done = subprocess.run(
            [
                str(python),
                "-I", "-X", "utf8",
                "-c",
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolingError(f"pipx interpreter could not report Python: {python}") from exc
    version = done.stdout.strip()
    if done.returncode != 0 or not re.fullmatch(r"\d+\.\d+", version):
        raise ToolingError(f"pipx interpreter has no usable Python identity: {python}")
    return version


@contextlib.contextmanager
def ensure_pipx(root: Path, explicit: Path | None = None) -> Iterator[InstallerRuntime]:
    """Keep a managed interpreter's directory authority through its last use."""
    if explicit is not None:
        yield _prepare_pipx(root, explicit)
        return
    root = ensure_root(root)
    parent = root / 'pipx' / f'python-{sys.version_info.major}.{sys.version_info.minor}'
    with contextlib.ExitStack() as held:
        held.enter_context(_held_directory(root))
        _require_root_custody(root, sandbox._windows_user_sid() if os.name == 'nt' else None)
        for directory in (parent.parent, parent):
            # Owner-only, as the custody check below requires under any umask.
            directory.mkdir(mode=0o700, exist_ok=True)
            held.enter_context(_held_directory(directory))
            _require_executable_tree(directory, descendants=False)
        runtime = _prepare_pipx(root)
        held.enter_context(_held_directory(runtime.python.parent))
        yield runtime


def _prepare_pipx(root: Path, explicit: Path | None = None) -> InstallerRuntime:
    """Resolve an explicit pipx interpreter or provision the pinned one once."""
    if explicit is not None:
        python = Path(explicit).resolve()
        if not python.is_file():
            raise ToolingError(f"pipx interpreter does not exist: {python}")
        return InstallerRuntime(
            python=python,
            version=_pipx_version(python),
            python_version=_python_version(python),
            managed=False,
        )

    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    target = root / "pipx" / f"python-{expected_python}" / PIPX_VERSION
    python = _python_in(target)
    parent = target.parent
    # The version lock is process-owned and survives only while provisioning.
    # It may legitimately guard a 900-second network install, so waiters use a
    # longer bound. The general tooling lock remains available to receipts,
    # caches, and other verifier runs throughout this slow section.
    lock_name = f".pipx-{expected_python}-{PIPX_VERSION}.lock"
    with _exclusive_lock(root, timeout=1200.0, name=lock_name):
        if os.path.lexists(target):
            _require_executable_tree(target)
        # A killed owner releases the OS lock but leaves its unique staged venv.
        # Once this lock is held, no same-version provisioner can still own one.
        for orphan in parent.glob(f".{PIPX_VERSION}-*.staged"):
            _remove_owned(root, orphan)
        if python.is_file():
            # Another run may still be using this interpreter. A failed probe
            # or mismatched identity does not authorize deleting its code.
            version = _pipx_version(python)
            actual_python = _python_version(python)
            if version != PIPX_VERSION or actual_python != expected_python:
                raise ToolingError('cached pipx identity differs from its pin; use a new tooling root')
            return InstallerRuntime(
                python=python, version=version, python_version=actual_python, managed=True,
            )
        elif target.exists():
            _remove_owned(root, target)

        staged = parent / f".{PIPX_VERSION}-{uuid.uuid4().hex}.staged"
        _inside(root, staged)
        try:
            venv.EnvBuilder(with_pip=True, clear=False).create(staged)
            _restrict_staged_tree(staged)
            _require_executable_tree(staged)
            staged_python = _python_in(staged)
            env = {
                name: os.environ[name]
                for name in (
                    "SystemRoot", "windir", "ComSpec", "PATHEXT", "PATH",
                    "HOME", "TMPDIR", "TEMP", "TMP",
                )
                if name in os.environ
            }
            env.update({
                "PIP_CONFIG_FILE": os.devnull,
                "PIP_NO_CACHE_DIR": "1",
                "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                "PYTHONNOUSERSITE": "1",
            })
            done = subprocess.run(
                [
                    str(staged_python), "-I", "-X", "utf8", "-m", "pip", "install",
                    "--no-input", f"pipx=={PIPX_VERSION}",
                ],
                env=env,
                cwd=str(staged),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=900,
            )
            if done.returncode != 0:
                raise ToolingError(
                    "could not provision the pinned verifier pipx; "
                    f"pip exited {done.returncode}"
                )
            # Later runs refuse a cached tree with group-writable files.
            _restrict_staged_tree(staged)
            _require_executable_tree(staged)
            if _pipx_version(staged_python) != PIPX_VERSION:
                raise ToolingError("provisioned pipx did not match its pin")
            os.replace(staged, target)
        except BaseException:
            _remove_owned(root, staged)
            raise
    return InstallerRuntime(
        python=python,
        version=PIPX_VERSION,
        python_version=expected_python,
        managed=True,
    )


def diagnostic_path(root: Path, run_id: str) -> Path:
    """One run-owned local transcript outside the release-artifact directory."""
    if re.fullmatch(r"[0-9a-f]{12}", run_id) is None:
        raise ToolingError("verifier diagnostic run id is invalid")
    root = ensure_root(root)
    diagnostics = _inside(root, root / "diagnostics")
    # Diagnostics must not wait behind model-cache hashing or pipx
    # provisioning during finalization. They have their own short lock, and
    # the caller still seals a failed receipt if this best-effort aid cannot
    # be allocated.
    with _exclusive_lock(root, timeout=2.0, name=".diagnostics.lock"):
        diagnostics.mkdir(parents=True, exist_ok=True)
        # Diagnostics are local troubleshooting aids, not durable release
        # evidence. Keep a bounded recent set and never let failures accrete.
        files = sorted(
            diagnostics.glob("*.transcript.txt"),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        # Leave room for the path returned below; after its caller writes, the
        # directory still contains at most 20 transcripts.
        for stale in files[19:]:
            with contextlib.suppress(OSError):
                stale.unlink()
    return diagnostics / f"{run_id}.transcript.txt"


def receipt_lock_path(root: Path, receipt_path: Path) -> Path:
    """Stable tooling-owned lock for one operator-selected receipt path.

    Default receipts are run-id unique and need no lock. An explicit path is
    reusable, so its lock is keyed by canonical destination under the bounded
    verifier tooling root instead of leaving ``*.lock`` files in ``dist/``.
    """
    root = ensure_root(root)
    canonical = str(Path(receipt_path).resolve(strict=False))
    key = hashlib.sha256(
        os.path.normcase(canonical).encode("utf-8", errors="surrogatepass")
    ).hexdigest()
    locks = _inside(root, root / "receipt-locks")
    locks.mkdir(parents=True, exist_ok=True)
    return locks / f"{key}.lock"


def _iter_blobs(root: Path) -> Iterator[tuple[str, Path]]:
    if not root.is_dir():
        return
    for prefix in sorted(root.iterdir()):
        if not prefix.is_dir() or len(prefix.name) != 2:
            continue
        for path in sorted(prefix.iterdir()):
            if not path.is_file() or not _BLOB_RE.fullmatch(path.name):
                continue
            yield path.name, path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prune_model_blobs_locked(
    cache_root: Path,
    *,
    max_bytes: int = MODEL_CACHE_MAX_BYTES,
) -> tuple[int, int]:
    """Bound persistent model bytes while the tooling lock is held."""
    if max_bytes < 0:
        raise ToolingError("model cache byte limit must be non-negative")
    entries = []
    total = 0
    for digest, path in _iter_blobs(cache_root):
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((stat.st_mtime_ns, digest, path, stat.st_size))
        total += stat.st_size
    removed_files = removed_bytes = 0
    for _mtime, _digest, path, size in sorted(entries):
        if total <= max_bytes:
            break
        try:
            path.unlink()
        except OSError:
            continue
        total -= size
        removed_files += 1
        removed_bytes += size
        with contextlib.suppress(OSError):
            path.parent.rmdir()
    return removed_files, removed_bytes


def _transfer(source: Path, target: Path) -> tuple[int, int]:
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".{target.name}.{uuid.uuid4().hex}.staged")
    linked = 0
    try:
        try:
            os.link(source, staged)
            linked = 1
        except OSError:
            shutil.copy2(source, staged)
        os.replace(staged, target)
    finally:
        with contextlib.suppress(OSError):
            staged.unlink()
    return source.stat().st_size, linked


def seed_model_blobs(root: Path, models_home: Path) -> BlobTransfer:
    """Materialize verified blob bytes."""
    root = ensure_root(root)
    source_root = root / "model-blobs" / "sha256"
    target_root = Path(models_home) / "blobs" / "sha256"
    files = size = linked = copied = rejected = 0
    with _exclusive_lock(root):
        _prune_model_blobs_locked(source_root)
        for digest, source in _iter_blobs(source_root):
            if _sha256_file(source) != digest:
                rejected += 1
                with contextlib.suppress(OSError):
                    source.unlink()
                continue
            target = target_root / digest[:2] / digest
            blob_size, was_linked = _transfer(source, target)
            files += 1
            size += blob_size
            linked += was_linked
            copied += 1 - was_linked
    return BlobTransfer(
        files=files, bytes=size, linked=linked, copied=copied, rejected=rejected,
    )


def publish_model_blobs(root: Path, models_home: Path) -> BlobTransfer:
    """Publish digest-verified blobs after the candidate daemon has stopped."""
    root = ensure_root(root)
    source_root = Path(models_home) / "blobs" / "sha256"
    target_root = root / "model-blobs" / "sha256"
    files = size = linked = copied = rejected = 0
    with _exclusive_lock(root):
        for digest, source in _iter_blobs(source_root):
            if _sha256_file(source) != digest:
                rejected += 1
                continue
            target = target_root / digest[:2] / digest
            blob_size, was_linked = _transfer(source, target)
            if _sha256_file(target) != digest:
                rejected += 1
                with contextlib.suppress(OSError):
                    target.unlink()
                continue
            files += 1
            size += blob_size
            linked += was_linked
            copied += 1 - was_linked
        _prune_model_blobs_locked(target_root)
    return BlobTransfer(
        files=files, bytes=size, linked=linked, copied=copied, rejected=rejected,
    )


__all__ = [
    "BlobTransfer",
    "DEFAULT_ROOT",
    "MODEL_CACHE_MAX_BYTES",
    "PIPX_VERSION",
    "InstallerRuntime",
    "ToolingCustodyError",
    "ToolingError",
    "ensure_pipx",
    "ensure_installer",
    "ensure_root",
    "diagnostic_path",
    "publish_model_blobs",
    "seed_model_blobs",
]
