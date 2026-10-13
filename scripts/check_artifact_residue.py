"""Scan the source tree or a built distribution for forbidden residue.

Two residue classes are checked, and both are checked for every target:

* **stale brand strings** — regression-style pattern matches against the text
  of every readable member;
* **forbidden development or private paths** — build exclusions, agent-harness
  workspaces, and the private design canon, matched against member paths.

Default mode scans the in-tree source files that ship in the wheel. `--wheel`
and `--sdist` scan a built distribution directly; those are the release-gate
modes that catch anything the build manifest accidentally pulls in.

A scan that read no text is reported as a failure rather than as a clean
result: an archive whose members all failed to decode carries no evidence
either way.

Exits 0 when clean, 1 when residue is found, 2 on unusable input.

Usage:
    python scripts/check_artifact_residue.py
    python scripts/check_artifact_residue.py --wheel dist/packages/daecore-0.2.0-py3-none-any.whl
    python scripts/check_artifact_residue.py --sdist dist/packages/daecore-0.2.0.tar.gz
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'native'))
from archive_safety import ArchiveLimitError, bounded_tar, bounded_zip, read_member  # noqa: E402

MAX_SCAN_HITS = 1024
# Each entry: (pattern, description). Patterns match against single lines.
OLD_BRAND = "me" + "mex"

# The identifier pattern intentionally catches embedded stale names, not just a
# standalone old-brand token.
FORBIDDEN: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"\b{OLD_BRAND}(?:[_-][A-Za-z0-9_]+)?\b", re.IGNORECASE), "old brand identifier"),
    (re.compile(rf"mcp__{OLD_BRAND}__"), "old MCP FQN namespace"),
    (re.compile(rf"\b{OLD_BRAND}[-_]mcp\b", re.IGNORECASE), "old MCP executable name"),
]

# Forbidden first path segments. Member paths are normalized before matching —
# a source archive is stripped of its generated root — so these anchor at the
# distribution root.
FORBIDDEN_ROOTS: dict[str, str] = {
    "tests": "test suite (build exclusion)",
    "eval": "evaluation surface (build exclusion)",
    ".github": "CI configuration (build exclusion)",
    ".venv": "virtual environment (build exclusion)",
    "attic": "retired source attic (build exclusion)",
    "tools": "repository tooling",
    "models": "private model artifacts",
    ".agent": "agent harness workspace",
    ".claude": "agent harness workspace",
    ".daecore": "local index state",
    ".audit": "private audit artifacts",
}

# Forbidden path prefixes for surfaces nested under an otherwise shippable root.
FORBIDDEN_PREFIXES: dict[str, str] = {
    "docs/master-design/": "private design canon",
}

# Runtime-package paths this source's build leaves out although an earlier
# release shipped them; a predecessor's own archives are not held to them.
LAYOUT_PREFIXES: dict[str, str] = {
    # A wheel holds the package at its root; a source archive under src/.
    "daecore/eval/": "evaluation package (build exclusion)",
    "src/daecore/eval/": "evaluation package (build exclusion)",
}

# Forbidden anywhere in a member path.
FORBIDDEN_PARTS: dict[str, str] = {
    "__pycache__": "bytecode cache (build exclusion)",
    ".git": "version-control state",
    ".pytest_cache": "test cache",
    ".ruff_cache": "lint cache",
    ".mypy_cache": "type-check cache",
    ".hypothesis": "property-test database",
}

FORBIDDEN_SUFFIXES: dict[str, str] = {
    ".pyc": "compiled bytecode (build exclusion)",
    ".pyo": "compiled bytecode (build exclusion)",
}

# Skip non-text formats. Wheels carry no .pyc by default, but package data may
# still include binary model or template assets.
BINARY_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".onnx", ".pt", ".bin", ".safetensors", ".npz", ".npy",
    ".whl", ".gz", ".zip", ".tar",
}

Hit = tuple[str, int, str, str]

# Windows drive prefix in an archive member path.
DRIVE_PREFIX = re.compile(r"^[A-Za-z]:")

# Unix mode bits marking a ZIP entry as a symbolic link (S_IFLNK).
_ZIP_MODE_MASK = 0o170000
_ZIP_SYMLINK_MODE = 0o120000


class ArchiveError(RuntimeError):
    """A distribution archive could not be read as a well-formed release input."""


@dataclass(frozen=True)
class ScanResult:
    """Outcome of one residue scan, including how much was actually read.

    ``text_members`` is the count that makes a clean verdict meaningful: a scan
    that decoded nothing proves nothing, so callers treat zero as a failure
    rather than as an absence of residue.
    """

    target: str
    hits: tuple[Hit, ...]
    members: int
    text_members: int

    @property
    def clean(self) -> bool:
        return not self.hits and self.text_members > 0


def is_binary(path: str) -> bool:
    return Path(path).suffix.lower() in BINARY_SUFFIXES


def validate_member_name(name: str) -> None:
    """Reject an archive member path that is ambiguous or unsafe to interpret.

    One validator serves both archive formats and runs before any member is
    classified, compared, or used as a dictionary key, so no later stage has to
    reason about traversal, platform path syntax, or ambiguous separators.
    """
    if not isinstance(name, str) or not name:
        raise ArchiveError(f'archive member has no usable path: {name!r}')
    if "\x00" in name:
        raise ArchiveError(f'archive member path contains NUL: {name!r}')
    if "\\" in name:
        raise ArchiveError(f'archive member path contains a backslash: {name!r}')
    if name.startswith("/"):
        raise ArchiveError(f'archive member path is absolute: {name!r}')
    if DRIVE_PREFIX.match(name):
        raise ArchiveError(f'archive member path carries a drive letter: {name!r}')
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise ArchiveError(f'archive member path has an empty or relative component: {name!r}')


def forbidden_path_reason(name: str, *, layout: bool = True) -> str | None:
    """Return why a member path is forbidden, or None when it is allowed.

    ``layout`` adds the runtime-package exclusions of this source's build.
    """
    parts = name.split("/")
    root_reason = FORBIDDEN_ROOTS.get(parts[0])
    if root_reason and len(parts) > 1:
        return root_reason
    for part in parts:
        part_reason = FORBIDDEN_PARTS.get(part)
        if part_reason:
            return part_reason
    for prefix, reason in (FORBIDDEN_PREFIXES | (LAYOUT_PREFIXES if layout else {})).items():
        if name.startswith(prefix):
            return reason
    return FORBIDDEN_SUFFIXES.get(Path(name).suffix.lower())


def scan_text(name: str, content: str) -> list[Hit]:
    """Return list of (file, line_no, description, line_snippet) hits."""
    hits: list[Hit] = []
    def lines():
        start = 0
        for end in re.finditer(r'\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]', content):
            yield content[start:end.start()]
            start = end.end()
        if start < len(content):
            yield content[start:]

    for line_no, line in enumerate(lines(), 1):
        for pat, desc in FORBIDDEN:
            if pat.search(line):
                hits.append((name, line_no, desc, line.strip()[:140]))
                if len(hits) > MAX_SCAN_HITS:
                    raise ArchiveError('residue report exceeds its result budget')
                break  # one issue per line is enough
    return hits


def scan_members(
    target: str,
    members: Iterable[tuple[str, bytes]],
    *,
    check_paths: bool = True,
) -> ScanResult:
    """Scan already-read members so a caller that needs the bytes reads once.

    ``check_paths`` applies the forbidden-path rules. They ask whether a member
    belongs in a distribution, so they hold for archives and not for a live
    working tree, where caches and development surfaces are expected.
    """
    hits: list[Hit] = []
    total = 0
    text_members = 0
    for name, data in members:
        total += 1
        reason = forbidden_path_reason(name) if check_paths else None
        if reason:
            hits.append((name, 0, f"forbidden path: {reason}", name))
        if not is_binary(name):
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                pass  # The path result still counts toward the report budget.
            else:
                text_members += 1
                hits.extend(scan_text(name, content))
        if len(hits) > MAX_SCAN_HITS:
            raise ArchiveError('residue report exceeds its result budget')
    return ScanResult(target, tuple(hits), total, text_members)


def sdist_root(names: Sequence[str]) -> str:
    """Return the single generated root directory of a source archive.

    ``names`` covers directories as well as files, so a directory planted
    outside the generated root is caught here rather than after extraction.
    """
    roots = sorted({name.split("/", 1)[0] for name in names})
    if len(roots) != 1:
        raise ArchiveError(
            f"source archive must have exactly one root directory; found {roots}"
        )
    root = roots[0]
    stray = [name for name in names if name != root and not name.startswith(f"{root}/")]
    if stray:
        raise ArchiveError(f"source archive member outside its root directory: {stray[:5]}")
    return root


def _member_names(members: Iterable[tarfile.TarInfo]) -> list[str]:
    return [member.name.rstrip("/") for member in members]


def sdist_archive_root(sdist: Path) -> str:
    """Return the generated root directory name of a source archive."""
    try:
        with bounded_tar(sdist) as tf:
            return sdist_root(_member_names(tf))
    except ArchiveLimitError as exc:
        raise ArchiveError(str(exc)) from exc


def _tar_entry_kind(member: tarfile.TarInfo) -> str:
    if member.issym():
        return "symlink"
    if member.islnk():
        return "hard link"
    if member.ischr():
        return "character device"
    if member.isblk():
        return "block device"
    if member.isfifo():
        return "FIFO"
    return "unsupported entry"


def _zip_is_symlink(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & _ZIP_MODE_MASK == _ZIP_SYMLINK_MODE


def wheel_members(wheel: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (member path, bytes) for every validated file in a wheel."""
    seen: set[str] = set()
    try:
        with bounded_zip(wheel) as zf:
            for info in zf.infolist():
                name = info.filename
                if info.is_dir():
                    validate_member_name(name.rstrip("/"))
                    continue
                if _zip_is_symlink(info):
                    raise ArchiveError(f"wheel member is a symlink: {name!r}")
                validate_member_name(name)
                if name in seen:
                    raise ArchiveError(f"duplicate wheel member: {name!r}")
                seen.add(name)
                with zf.open(info) as stream:
                    yield name, read_member(stream, info.file_size)
    except ArchiveLimitError as exc:
        raise ArchiveError(str(exc)) from exc


def sdist_members(sdist: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (root-relative member path, bytes) for every validated file."""
    try:
        with bounded_tar(sdist) as tf:
            prefix = None
            seen: set[str] = set()
            for member in tf:
                if not (member.isfile() or member.isdir()):
                    raise ArchiveError(
                        f"source archive member {member.name!r} is a "
                        f"{_tar_entry_kind(member)}, not a regular file or directory"
                    )
                validate_member_name(member.name.rstrip("/"))
                current = member.name.split('/', 1)[0] + '/'
                if prefix is None:
                    prefix = current
                elif prefix != current:
                    raise ArchiveError('source archive must have exactly one root directory')
                if not member.isfile():
                    continue
                if not member.name.startswith(prefix):
                    raise ArchiveError('source archive file is outside its generated root')
                relative = member.name[len(prefix):]
                if relative in seen:
                    raise ArchiveError(f"duplicate source archive member: {member.name!r}")
                seen.add(relative)
                with tf.extractfile(member) as handle:
                    yield relative, read_member(handle, member.size)
            if prefix is None:
                raise ArchiveError('source archive must have exactly one root directory')
    except ArchiveLimitError as exc:
        raise ArchiveError(str(exc)) from exc


def scan_wheel(wheel: Path) -> ScanResult:
    return scan_members(wheel.name, wheel_members(wheel))


def scan_sdist(sdist: Path) -> ScanResult:
    return scan_members(sdist.name, sdist_members(sdist))


def scan_source_tree(root: Path) -> ScanResult:
    """Scan the in-tree sources for stale brand strings.

    Path rules are not applied here: a working tree legitimately holds bytecode
    caches and development surfaces that only a distribution must exclude.
    """
    def _members() -> Iterator[tuple[str, bytes]]:
        for path in (root / "src").rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            yield path.relative_to(root).as_posix(), path.read_bytes()

    return scan_members(f"source tree under {root}/src/", _members(), check_paths=False)


def report(result: ScanResult) -> int:
    """Print the verdict and return the process exit code."""
    if result.members == 0:
        print(f"FAIL: {result.target} contained no files to scan", file=sys.stderr)
        return 1
    if result.text_members == 0:
        print(
            f"FAIL: {result.target} yielded no readable text "
            f"({result.members} member(s) scanned) - a clean result cannot be claimed",
            file=sys.stderr,
        )
        return 1
    if not result.hits:
        print(
            f"OK: {result.target} carries no forbidden residue "
            f"({result.text_members}/{result.members} member(s) read as text)."
        )
        return 0

    print(f"FAIL: {len(result.hits)} forbidden residue hit(s) in {result.target}", file=sys.stderr)
    for name, line_no, desc, snippet in result.hits[:50]:
        print(f"  {name}:{line_no}: [{desc}] {snippet}", file=sys.stderr)
    if len(result.hits) > 50:
        print(f"  ... and {len(result.hits) - 50} more", file=sys.stderr)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    target = ap.add_mutually_exclusive_group()
    target.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Path to a .whl to scan instead of the source tree.",
    )
    target.add_argument(
        "--sdist",
        type=Path,
        default=None,
        help="Path to a source archive (.tar.gz) to scan instead of the source tree.",
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Source tree root (default: parent of scripts/).",
    )
    args = ap.parse_args()

    archive = args.wheel or args.sdist
    if archive is not None and not archive.exists():
        print(f"artifact not found: {archive}", file=sys.stderr)
        return 2
    if archive is None and not args.root.exists():
        print(f"source root not found: {args.root}", file=sys.stderr)
        return 2

    try:
        if args.wheel:
            result = scan_wheel(args.wheel)
        elif args.sdist:
            result = scan_sdist(args.sdist)
        else:
            result = scan_source_tree(args.root)
    except (ArchiveError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"unreadable artifact {archive}: {exc}", file=sys.stderr)
        return 2

    return report(result)


if __name__ == "__main__":
    sys.exit(main())
