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


@dataclass(frozen=True)
class PipxRuntime:
    python: Path
    version: str
    python_version: str
    managed: bool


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
    root = Path(path or DEFAULT_ROOT).resolve()
    sentinel = root / SENTINEL_NAME
    created = False
    try:
        root.mkdir(parents=True, exist_ok=False)
        created = True
    except FileExistsError:
        pass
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
        payload = json.loads(sentinel.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ToolingError(f"verifier tooling sentinel is unreadable: {root}") from exc
    if (
        payload.get("schema") != SENTINEL_SCHEMA
        or Path(str(payload.get("canonical_path", ""))) != root
    ):
        raise ToolingError(f"verifier tooling sentinel does not own {root}")
    return root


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
    if Path(name).name != name or not name:
        raise ToolingError("verifier tooling lock name must be one filename")
    path = root / name
    handle = path.open("a+b")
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
            [str(python), "-m", "pipx", "--version"],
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


def ensure_pipx(root: Path, explicit: Path | None = None) -> PipxRuntime:
    """Resolve an explicit pipx interpreter or provision the pinned one once."""
    if explicit is not None:
        python = Path(explicit).resolve()
        if not python.is_file():
            raise ToolingError(f"pipx interpreter does not exist: {python}")
        return PipxRuntime(
            python=python,
            version=_pipx_version(python),
            python_version=_python_version(python),
            managed=False,
        )

    root = ensure_root(root)
    expected_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    target = root / "pipx" / f"python-{expected_python}" / PIPX_VERSION
    python = _python_in(target)
    parent = target.parent
    with _exclusive_lock(root):
        parent.mkdir(parents=True, exist_ok=True)

    # The version lock is process-owned and survives only while provisioning.
    # It may legitimately guard a 900-second network install, so waiters use a
    # longer bound. The general tooling lock remains available to receipts,
    # caches, and other verifier runs throughout this slow section.
    lock_name = f".pipx-{expected_python}-{PIPX_VERSION}.lock"
    with _exclusive_lock(root, timeout=1200.0, name=lock_name):
        # A killed owner releases the OS lock but leaves its unique staged venv.
        # Once this lock is held, no same-version provisioner can still own one.
        for orphan in parent.glob(f".{PIPX_VERSION}-*.staged"):
            _remove_owned(root, orphan)
        if python.is_file():
            try:
                version = _pipx_version(python)
                actual_python = _python_version(python)
            except ToolingError:
                _remove_owned(root, target)
            else:
                if version == PIPX_VERSION and actual_python == expected_python:
                    return PipxRuntime(
                        python=python,
                        version=version,
                        python_version=actual_python,
                        managed=True,
                    )
                _remove_owned(root, target)
        elif target.exists():
            _remove_owned(root, target)

        staged = parent / f".{PIPX_VERSION}-{uuid.uuid4().hex}.staged"
        _inside(root, staged)
        try:
            venv.EnvBuilder(with_pip=True, clear=False).create(staged)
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
                    str(staged_python), "-m", "pip", "install",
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
            if _pipx_version(staged_python) != PIPX_VERSION:
                raise ToolingError("provisioned pipx did not match its pin")
            os.replace(staged, target)
        except BaseException:
            _remove_owned(root, staged)
            raise
    return PipxRuntime(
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


def _remove_product_receipts(root: Path) -> None:
    """Retire receipts whose inode stamps must never cross run boundaries."""
    if not root.is_dir():
        return
    for receipt in root.rglob("*.verified.json"):
        with contextlib.suppress(OSError):
            receipt.unlink()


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
    """Materialize verified blob bytes, never product verification receipts."""
    root = ensure_root(root)
    source_root = root / "model-blobs" / "sha256"
    target_root = Path(models_home) / "blobs" / "sha256"
    files = size = linked = copied = rejected = 0
    with _exclusive_lock(root):
        _remove_product_receipts(source_root)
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
            # Absence is load-bearing: the product must hash these bytes and
            # mint a fresh stamp-bound receipt inside this disposable home.
            with contextlib.suppress(OSError):
                target.with_name(target.name + ".verified.json").unlink()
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
        _remove_product_receipts(target_root)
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
    "PipxRuntime",
    "ToolingError",
    "ensure_pipx",
    "ensure_root",
    "diagnostic_path",
    "publish_model_blobs",
    "seed_model_blobs",
]
