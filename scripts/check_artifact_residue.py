"""Scan the source tree (or a built wheel) for stale pre-rebrand strings.

Default mode scans the in-tree source files that ship in the wheel. Use
`--wheel <path>` to scan the contents of a built `.whl` directly — that
mode is the release-gate check that catches anything Hatch's build
manifest accidentally pulls in.

Exits 0 when clean, 1 when residues found. The list of forbidden
patterns is intentionally small: regression-style checks, not a general
linter.

Usage:
    python scripts/check_artifact_residue.py
    python scripts/check_artifact_residue.py --wheel dist/daecore-0.2.0-py3-none-any.whl
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

# Each entry: (pattern, description). Patterns match against single lines.
OLD_BRAND = "me" + "mex"

# The identifier pattern intentionally catches embedded stale names, not just a
# standalone old-brand token.
FORBIDDEN: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"\b{OLD_BRAND}(?:[_-][A-Za-z0-9_]+)?\b", re.IGNORECASE), "old brand identifier"),
    (re.compile(rf"mcp__{OLD_BRAND}__"), "old MCP FQN namespace"),
    (re.compile(rf"\b{OLD_BRAND}[-_]mcp\b", re.IGNORECASE), "old MCP executable name"),
]

# Skip non-text formats. Wheels carry no .pyc by default but the scan may
# encounter binary assets in src/daecore/ui/static/dist/.
BINARY_SUFFIXES = {
    ".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".onnx", ".pt", ".bin", ".safetensors", ".npz", ".npy",
    ".whl", ".gz", ".zip", ".tar",
}

# Path-fragment skiplist applied to both source-tree and wheel scans.
# `node_modules/` and `.pnpm/` wrapper scripts hardcode old NODE_PATHs
# from pre-rename `pnpm install` runs; they never end up in the wheel
# (hatch ships `ui/static/dist/` only, not the Console source workspace). Excluding them
# here makes the scanner agree with what actually gets distributed.
SKIP_PATH_FRAGMENTS = (
    "/node_modules/",
    "/.pnpm/",
    "ui/console/node_modules",  # leading-segment variant (Windows-style joined)
)


def is_binary(path: str) -> bool:
    return Path(path).suffix.lower() in BINARY_SUFFIXES


def is_skipped_path(path: str) -> bool:
    """Path lives in a tree that doesn't ship in the wheel."""
    posix = path.replace("\\", "/")
    return any(frag in posix for frag in SKIP_PATH_FRAGMENTS)


def scan_text(name: str, content: str) -> list[tuple[str, int, str, str]]:
    """Return list of (file, line_no, description, line_snippet) hits."""
    hits: list[tuple[str, int, str, str]] = []
    for line_no, line in enumerate(content.splitlines(), 1):
        for pat, desc in FORBIDDEN:
            if pat.search(line):
                hits.append((name, line_no, desc, line.strip()[:140]))
                break  # one issue per line is enough
    return hits


def scan_source_tree(root: Path) -> list[tuple[str, int, str, str]]:
    hits: list[tuple[str, int, str, str]] = []
    src_root = root / "src"
    for path in src_root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if is_skipped_path(rel) or is_binary(rel):
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits.extend(scan_text(rel, content))
    return hits


def scan_wheel(wheel: Path) -> list[tuple[str, int, str, str]]:
    hits: list[tuple[str, int, str, str]] = []
    with zipfile.ZipFile(wheel) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if is_skipped_path(info.filename) or is_binary(info.filename):
                continue
            try:
                content = zf.read(info).decode("utf-8")
            except (UnicodeDecodeError, zipfile.BadZipFile):
                continue
            hits.extend(scan_text(info.filename, content))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--wheel",
        type=Path,
        default=None,
        help="Path to a .whl to scan instead of the source tree.",
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Source tree root (default: parent of scripts/).",
    )
    args = ap.parse_args()

    if args.wheel:
        if not args.wheel.exists():
            print(f"wheel not found: {args.wheel}", file=sys.stderr)
            return 2
        hits = scan_wheel(args.wheel)
        target = args.wheel.name
    else:
        if not args.root.exists():
            print(f"source root not found: {args.root}", file=sys.stderr)
            return 2
        hits = scan_source_tree(args.root)
        target = f"source tree under {args.root}/src/"

    if not hits:
        print(f"OK: {target} carries no forbidden brand strings.")
        return 0

    print(f"FAIL: {len(hits)} forbidden brand string(s) in {target}", file=sys.stderr)
    for name, line_no, desc, snippet in hits[:50]:
        print(f"  {name}:{line_no}: [{desc}] {snippet}", file=sys.stderr)
    if len(hits) > 50:
        print(f"  ... and {len(hits) - 50} more", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
