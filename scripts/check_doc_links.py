"""Check local file links and heading anchors in public tracked Markdown.

Git supplies the file list without walking directories. Private paths are removed
before any file is opened, including link targets. Positional paths add new pages
to the check before they have been staged. This repository's main-branch URLs
are checked locally; other external URLs are not fetched.
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ('docs/master-design', 'eval/private')
# A backslash only starts an escape, so no text can match two alternatives and
# backtracking stays linear.
INLINE_LINK = re.compile(
    r'!?\[(?:\\.|[^\]\\])*\]\(\s*'
    r'(?P<url><[^>\n]*>|(?:\\.|[^()\s\\]|\([^()\n]*\))+?)'
    r'(?:\s+["\'][^\n]*["\'])?\s*\)'
)
REFERENCE = re.compile(r'^ {0,3}\[([^\]]+)\]:\s*(<[^>]*>|\S+)', re.MULTILINE)
REFERENCE_LINK = re.compile(r'!?\[([^\]\n]+)\](?:\[([^\]\n]*)\])?')
INLINE_CODE = re.compile(r'(`+)(.+?)\1(?!`)', re.DOTALL)


def is_private(path: Path, root: Path) -> bool:
    return any(path.is_relative_to(root / prefix) for prefix in PRIVATE)


def markdown_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ['git', 'ls-files', '-z', '--cached', '--', '*.md'], cwd=root,
        capture_output=True, check=True,
    )
    # No rglob/os.walk: even a tracked private path is never traversed or read.
    return sorted({root / name for name in result.stdout.decode('utf-8').split('\0')
                   if name and not is_private(root / name, root)
                   and (root / name).is_file()})


def is_paragraph_text(line: str) -> bool:
    return bool(line.strip()) and not re.match(
        r' {0,3}(?:#{1,6}(?:[ \t]|$)|>|`{3,}|~{3,}|(?:[-+*]|\d+[.)])[ \t]+'
        r'|(?:-[ \t]*){3,}$|(?:\*[ \t]*){3,}$|(?:_[ \t]*){3,}$)', line,
    )


def without_fences(text: str, *, separate_containers: bool = False) -> str:
    lines = text.splitlines(keepends=True)
    fence = None
    containers = []
    paragraph = False
    for index, line in enumerate(lines):
        content = line
        changed_container = False
        lazy = False
        for depth, (kind, width) in enumerate(containers):
            if kind == 'quote':
                quote = re.match(r' {0,3}>[ \t]?', content)
                if quote:
                    content = content[quote.end():]
                    continue
            elif not content.strip():
                continue
            elif content.startswith(' ' * width):
                content = content[width:]
                continue
            if paragraph and is_paragraph_text(content):
                lazy = True
                break
            del containers[depth:]
            changed_container = True
            fence = None
            paragraph = False
            break
        while not fence and not lazy:
            quote = re.match(r' {0,3}>[ \t]?', content)
            marker = quote or re.match(r' {0,3}(?:[-+*]|\d+[.)])[ \t]+', content)
            if not marker:
                break
            containers.append(('quote' if quote else 'list', marker.end()))
            changed_container = True
            paragraph = False
            content = content[marker.end():]
        match = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', content)
        if fence:
            paragraph = False
            lines[index] = '\n' if line.endswith('\n') else ''
            if (match and match[1][0] == fence[0] and len(match[1]) >= len(fence)
                    and not match[2].strip()):
                fence = None
        elif match:
            fence = match[1]
            paragraph = False
            lines[index] = '\n' if line.endswith('\n') else ''
        elif not paragraph and content.startswith(('    ', '\t')):
            lines[index] = '\n' if line.endswith('\n') else ''
        else:
            underline = re.fullmatch(r' {0,3}(?:=+|-+)\s*', content)
            paragraph = is_paragraph_text(content) and not (paragraph and underline and not lazy)
            # Lazy underlines are paragraph text; link diagnostics keep line numbers.
            separate = separate_containers and (changed_container or (lazy and underline))
            lines[index] = ('\n' if separate else '') + content
    return ''.join(lines)


def heading_anchors(text: str) -> set[str]:
    text = without_fences(text, separate_containers=True)
    anchors = set(re.findall(r'<[^>]+\b(?:id|name)=["\']([^"\']+)["\']',
                             INLINE_CODE.sub('', text)))
    used = set()
    previous = ''
    for line in text.splitlines():
        atx = re.match(r'^ {0,3}#{1,6}(?:\s+(.*?)\s*#*\s*|\s*)$', line)
        heading = atx[1] or '' if atx else None
        if re.fullmatch(r' {0,3}(?:=+|-+)\s*', line) and previous.strip():
            heading = previous.strip()
        previous = line
        if heading is None:
            continue
        heading = re.sub(r'!?\[([^\]]*)\]\([^)]*\)', r'\1', heading)
        heading = html.unescape(re.sub(r'<[^>]*>', '', heading))
        slug = re.sub(r'[^\w\- ]', '', heading.lower()).replace(' ', '-')
        anchor = slug
        suffix = 0
        while anchor in used:
            suffix += 1
            anchor = f'{slug}-{suffix}'
        used.add(anchor)
        anchors.add(anchor)
    return anchors


def links(text: str):
    text = without_fences(text)
    # Preserve line numbers while removing inline examples.
    text = INLINE_CODE.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), text)
    references = {match[1].casefold(): match[2].strip('<>')
                  for match in REFERENCE.finditer(text)}
    for match in INLINE_LINK.finditer(text):
        yield text.count('\n', 0, match.start()) + 1, match['url'].strip('<>')
    for match in REFERENCE_LINK.finditer(text):
        if text[match.end():match.end() + 1] in ('(', ':'):
            continue
        label = (match[2] or match[1]).casefold()
        if label in references:
            yield text.count('\n', 0, match.start()) + 1, references[label]


def check_links(root: Path, paths: list[Path]) -> list[str]:
    root = root.resolve()
    metadata = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))
    repository = urlsplit(metadata['project']['urls']['Repository'].rstrip('/'))
    repository_paths = tuple(f'{repository.path}/{kind}/main/' for kind in ('blob', 'tree'))
    findings = []
    anchors = {}
    for path in sorted(set(paths)):
        path = path.resolve()
        if is_private(path, root):
            continue
        for line, raw in links(path.read_text(encoding='utf-8')):
            url = urlsplit(html.unescape(re.sub(r'\\([\\()])', r'\1', raw)))
            link_path = url.path
            if url.scheme or url.netloc:
                if (url.scheme, url.netloc) != (repository.scheme, repository.netloc):
                    continue
                for prefix in repository_paths:
                    if url.path.startswith(prefix):
                        link_path = '/' + url.path[len(prefix):]
                        break
                else:
                    continue
            target = ((root if link_path.startswith('/') else path.parent) / unquote(link_path).lstrip('/')
                      if link_path else path).resolve()
            where = f'{path.relative_to(root).as_posix()}:{line}: {raw}'
            if not target.is_relative_to(root) or is_private(target, root):
                findings.append(f'{where}: target is outside public repository files')
                continue
            if not target.exists():
                findings.append(f'{where}: missing file')
                continue
            if target.is_dir():
                target = (target / 'README.md').resolve()
                if not target.is_relative_to(root) or is_private(target, root):
                    findings.append(f'{where}: target is outside public repository files')
                    continue
                if not target.is_file():
                    if url.fragment:
                        findings.append(f'{where}: directory has no README for its anchor')
                    continue
            if url.fragment and target.suffix.lower() == '.md':
                if target not in anchors:
                    anchors[target] = heading_anchors(target.read_text(encoding='utf-8'))
                if unquote(url.fragment) not in anchors[target]:
                    findings.append(f'{where}: missing heading anchor')
    return findings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*', help='Additional new Markdown paths, relative to the repository.')
    args = parser.parse_args(argv)
    paths = markdown_files(ROOT) + [ROOT / path for path in args.paths]
    findings = check_links(ROOT, paths)
    for finding in findings:
        print(finding)
    print(f'Checked {len(set(paths))} Markdown files; {len(findings)} broken local links.')
    return int(bool(findings))


if __name__ == '__main__':
    raise SystemExit(main())
