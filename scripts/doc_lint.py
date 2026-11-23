"""Scan Daecore public source/docs for high-signal documentation drift.

This is a regression-style linter, not a prose style checker. It catches drift
classes that have already produced real cleanup work: retired decision labels,
stale model names, template-placeholder leaks, and CSS-token corruption caused
by prose punctuation.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

BINARY_SUFFIXES = {
    '.db', '.gif', '.gz', '.ico', '.jpeg', '.jpg', '.mp4', '.onnx', '.pdf',
    '.png', '.pyc', '.safetensors', '.tar', '.ttf', '.webp', '.whl', '.woff',
    '.woff2', '.zip',
}
SCAN_SUFFIXES = {
    '.cfg', '.cmd', '.html', '.js', '.json', '.md', '.patch', '.py', '.toml',
    '.tmpl', '.txt', '.yaml', '.yml',
}
ROOT_FILES = {'README.md', 'CHANGELOG.md', 'SECURITY.md', 'pyproject.toml'}
SCAN_DIRS = {'changelog.d', 'docs', 'scripts', 'src', 'core'}
SKIP_PARTS = {
    '.git',
    '.mypy_cache',
    '.pytest_cache',
    '.ruff_cache',
    '__pycache__',
    'archive',
    'dist',
    'node_modules',
    'target',
}
SKIP_PATH_FRAGMENTS = (
    'scripts/doc_lint.py',
    # Private, gitignored design canon: historical decision refs, template
    # placeholders, and pre-rebrand model names are expected here (planning /
    # RFC material), exactly as in docs/archive/ — not authoritative prose.
    'docs/master-design/',
    'eval/',
)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    code: str
    message: str
    snippet: str


Rule = tuple[str, re.Pattern[str], str]
RULES: tuple[Rule, ...] = (
    (
        'historical-decision-ref',
        re.compile(r'(?<![A-Za-z0-9_-])D\d+(?:=[A-Z])?(?![A-Za-z0-9_-])'),
        'retired D-number decision reference; use prose plus a current doc pointer',
    ),
    (
        'css-em-dash',
        re.compile(r'[A-Za-z0-9_-]—[A-Za-z0-9_-]'),
        'em dash is adjacent to identifier-like text; likely CSS/code token corruption',
    ),
    (
        'template-placeholder',
        re.compile(r'\{\{step\}\}|\[step\]\s*d:', re.IGNORECASE),
        'template placeholder leaked into checked-in prose',
    ),
    (
        'stale-embedder-name',
        re.compile(r'\b(?:daecore/)?bge-base-legacy-lora\b'),
        'stale pre-rebrand model name; use daecore/bge-base-lora',
    ),
)


def _is_skipped_path(rel: str) -> bool:
    posix = rel.replace('\\', '/')
    parts = set(posix.split('/'))
    if parts & SKIP_PARTS:
        return True
    return any(fragment in posix for fragment in SKIP_PATH_FRAGMENTS)


def _candidate_files(root: Path) -> list[Path]:
    paths: list[Path] = []
    for directory, children, files in os.walk(root):
        parent = Path(directory)
        # Prune before descending: ignored evidence and native build caches
        # can contain millions of paths, none of which this linter owns.
        children[:] = [name for name in children
                       if (parent != root or name in SCAN_DIRS)
                       and not _is_skipped_path((parent / name).relative_to(root).as_posix() + '/')]
        for name in files:
            if parent == root and name not in ROOT_FILES:
                continue
            path = parent / name
            if _is_skipped_path(path.relative_to(root).as_posix()):
                continue
            suffix = path.suffix.lower()
            if suffix not in BINARY_SUFFIXES and suffix in SCAN_SUFFIXES:
                paths.append(path)
    return sorted(paths)


def scan_text(path: str, content: str) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(content.splitlines(), 1):
        for code, pattern, message in RULES:
            if pattern.search(line):
                findings.append(
                    Finding(
                        path=path,
                        line=line_no,
                        code=code,
                        message=message,
                        snippet=line.strip()[:160],
                    )
                )
    return findings


def lint_tree(root: Path) -> list[Finding]:
    findings: list[Finding] = []
    root = root.resolve()
    for path in _candidate_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            content = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        findings.extend(scan_text(rel, content))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--root',
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help='Repository root to lint (default: parent of scripts/).',
    )
    args = parser.parse_args(argv)

    findings = lint_tree(args.root)
    if not findings:
        print(f'OK: {args.root} has no Daecore doc drift findings.')
        return 0

    print(f'FAIL: {len(findings)} Daecore doc drift finding(s)', file=sys.stderr)
    for finding in findings[:80]:
        print(
            f'  {finding.path}:{finding.line}: '
            f'[{finding.code}] {finding.snippet}',
            file=sys.stderr,
        )
    if len(findings) > 80:
        print(f'  ... and {len(findings) - 80} more', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
