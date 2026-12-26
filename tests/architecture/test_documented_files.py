"""The files page names the files the code keeps in Daecore's folder, and no file the code has dropped.

Two scans find the names: paths joined to the folder, and file names defined as constants. A name built any
other way escapes both."""
import ast
import re
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'src' / 'daecore'
PAGE = ROOT / 'docs/reference/files.md'
# Spellings under which the code holds Daecore's folder.
_FOLDER = {'home', 'daecore_home', 'resolved_home', 'home_dir', 'home_path', 'task_home', 'owner_home',
           'default_home', 'system_home', 'state_home', 'h', '_access_home', '_daecore_home'}
# Here `home` is the user's own home folder.
_USER_HOME = {'source_build.py', 'ignore_policy.py'}
# Only looked for: no public release writes them.
_READ_ONLY = {'backups', 'memory'}
# File names the code defines for other places, so the page has no row for them.
_ELSEWHERE = {
    # Inside a folder that has a row.
    '.daecore-runtime.json', 'decoder-access.json', 'daecore-left-out.json', 'proof.pid', 'install.json',
    '.daecore-bundle.json', '.daecore-verified.json', 'manifest.json', 'home-id.json', 'provider.json',
    'cleanup-cursor.json', 'enrollment.json', 'residency-skip.json', 'control.json',
    '.publication-roots.json', '.publication-owner.json',
    # Inside the control folder.
    'home.json', 'home-rename.json', 'uninstall-transaction.json', 'maintenance-intent.json',
    'maintenance-operation.json', 'model-memory.state',
}
_FILE_NAME = re.compile(r'\.?[\w-]+(\.[\w-]+)*\.(json|jsonl|lock|log|enc|pid|state|sqlite3|toml)(\.[\w-]+)?')


@cache
def _modules() -> dict[str, ast.Module]:
    return {path.relative_to(SOURCE).as_posix(): ast.parse(path.read_text(encoding='utf-8'))
            for path in SOURCE.rglob('*.py')}


@cache
def _constants() -> dict[str, set[str]]:
    """Every module-level name bound to text, with each value it has anywhere."""
    found: dict[str, set[str]] = {}
    for module in _modules().values():
        for node in module.body:
            value = getattr(node, 'value', None)
            if not isinstance(node, ast.Assign | ast.AnnAssign) or not isinstance(value, ast.Constant):
                continue
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name) and isinstance(value.value, str):
                    found.setdefault(target.id, set()).add(value.value)
    return found


def _is_folder(node: ast.expr) -> bool:
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name in _FOLDER
        case ast.IfExp(body=body, orelse=other):
            return _is_folder(body) or _is_folder(other)
        case ast.BoolOp(values=values):
            return any(map(_is_folder, values))
        case ast.Call(func=ast.Attribute(value=ast.Name(id='Path'), attr='home')):
            return False
        case ast.Call(func=ast.Name(id='Path'), args=[path]):
            return _is_folder(path)
        case ast.Call(func=ast.Attribute(value=path, attr='resolve' | 'absolute')):
            return _is_folder(path)
        case ast.Call(func=function):
            return _is_folder(function)
    return False


def _kept_names() -> dict[str, str]:
    """Each name joined to Daecore's folder, with one module that joins it."""
    names: dict[str, str] = {}
    for module, tree in _modules().items():
        if module in _USER_HOME:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div) or not _is_folder(node.left):
                continue
            match node.right:
                case ast.Constant(value=str(name)):
                    names[name.partition('/')[0]] = module
                case ast.Name(id=constant) | ast.Attribute(attr=constant):
                    names.update(dict.fromkeys(_constants().get(constant, ()), module))
    return names


def _defined_names() -> set[str]:
    """Every file name a module defines as a constant. The code can build its path in ways the scan above misses."""
    return {value for name, values in _constants().items() if not name.endswith('_SUFFIX') for value in values
            if _FILE_NAME.fullmatch(value)}


def _documented() -> set[str]:
    """The names in the first column of the page's tables, one for each folder level."""
    rows = re.findall(r'^\| (`[^|]+) \|', PAGE.read_text(encoding='utf-8'), re.MULTILINE)
    return {part for row in rows for name in re.findall(r'`([^`]+)`', row) for part in name.split('/')}


def test_the_page_names_every_file_the_code_keeps():
    kept, documented = _kept_names(), _documented()
    # A scan that stopped finding files would pass for the wrong reason.
    assert {'daecore.toml', 'erasure.enc', 'cli-crash.log', 'queries.jsonl', 'drift-state.json', 'work'} <= set(kept)
    missing = {name: module for name, module in kept.items() if name not in _READ_ONLY | {'index.db'}
               and not any(fnmatchcase(re.sub('-(wal|shm)$', '', name), known) for known in documented)}
    assert not missing, 'docs/reference/files.md does not say what these hold'


def test_every_file_name_the_code_defines_is_placed():
    defined, documented = _defined_names(), _documented()
    unplaced = {name for name in defined - _ELSEWHERE if not any(fnmatchcase(name, known) for known in documented)}
    assert not unplaced, 'add a row to docs/reference/files.md, or list the name in _ELSEWHERE'
    assert defined >= _ELSEWHERE, 'the code no longer defines these'


def test_the_page_names_no_file_the_code_has_dropped():
    literals = [node.value for tree in _modules().values() for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    dropped = {name for name in _documented()
               if not any(name.removeprefix('index.db').strip('*').partition('<')[0].removesuffix('*.enc') in text
                          for text in literals)}
    assert not dropped, 'the code no longer mentions these'
