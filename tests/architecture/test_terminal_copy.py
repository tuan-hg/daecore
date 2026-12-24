"""Terminal copy and output-route guards.

Every command renders through ``daecore.term``. These guards keep later work
from drifting away from the shared design: labels and titles are sentence
case, one-sentence labels carry no trailing period, a row's reason is a
lowercase clause or full sentences, commands in copy use short flags, copy
names Daecore rather than its daemon process, modules that render to the
terminal never format an exception class name into copy, and only the named
data and protocol channels write to standard streams directly.
"""
from __future__ import annotations

import ast
import re
from itertools import pairwise

from tests.architecture import _census

# Calls whose first positional argument is a label or title a person reads.
_TERM_LABEL_CALLS = {'step': 1, 'summary': 0, 'header': 0, 'section': 0, 'panel': 0, 'task': 0,
                     'lifecycle': 0, 'state_notice': 0, 'precondition': 0, 'Progress': 0, 'loading': 0,
                     'waiting': 0}
_FLOW_LABEL_CALLS = {'stage': 1}
# Keyword arguments that carry copy a person reads beside the label.
_COPY_KEYWORDS = {'detail', 'title', 'settled', 'fix'}

# What a running row says Daecore is doing. One act has one word, so a check is never Verifying or Resolving.
_WORKING_WORDS = {
    'Adding', 'Applying', 'Catching', 'Checking', 'Choosing', 'Comparing', 'Connecting', 'Copying', 'Disconnecting',
    'Downloading', 'Finding', 'Finishing', 'Indexing', 'Linking', 'Looking', 'Moving', 'Opening', 'Pausing', 'Planning',
    'Preparing', 'Reading', 'Removing', 'Replacing', 'Restarting', 'Restoring', 'Resuming', 'Running', 'Saving',
    'Starting', 'Stopping', 'Testing', 'Timing', 'Turning', 'Undoing', 'Updating', 'Waiting', 'Writing',
}
# Calls that name a running row, with the place of its label.
_WORKING_CALLS = {'stage': 1, '_stage': 1, 'task': 0, 'waiting': 0, 'loading': 0, 'Progress': 0, 'showing': 0, 'work': 0,
                  'ProgressEvent': 0, '_checking': 0, '_show': 0}
# A step's words, before and after it ran, in setup and in an update.
_STEP_WORDS = {'setup/bootstrap/words.py': 1, 'daemon/update/progress.py': 0}

# Standard-stream writers outside the facade, each a data or protocol channel.
_RAW_OUTPUT_OWNERS = {
    '_handover.py': 'runs on the launcher\'s Python, which cannot import the package terminal renderer',
    'entry.py': 'the answers of the stable entries, read by the runtime that asked',
    'release_install.py': 'runs before this release has a runtime that holds the terminal renderer',
    'runtime_use.py': 'runtime admission can fail before importing the package terminal renderer',
    'cli/data.py': 'the plain data channel for records and search results',
    'cli/machine.py': 'the versioned JSON channel and its error envelope',
    'daemon/spawn_guard.py': 'the spawn handshake read by the parent process',
    'inference/probe.py': 'the probe result protocol read by its parent',
    'relay.py': 'the MCP relay stdio protocol',
    'relay_support/diagnostics.py': 'the relay diagnostics protocol',
    'server/candidate_check.py': 'the candidate check answer read by the updater',
    'transfer/_verify.py': 'the transfer verifier result protocol',
}

# Exception class names belong to the crash frame and the helpers that give
# logs and machine records the type: exception_text, and the stdlib-only
# relay's own copy, which the bundle inlines into relay.py.
_EXCEPTION_NAME_OWNERS = {'exception_text.py', 'relay_support/diagnostics.py', 'relay.py', 'term/_errors.py'}
# Variables that hold an exception by convention, beyond ``except ... as`` names.
_EXCEPTION_VARIABLE = re.compile(r'e|err|exc|error|exception|failure|\w+_(?:error|exc|failure)')

# The process is Daecore to the reader; file names such as daemon.pid and
# DAECORE_DAEMON_* variables are identifiers, not copy. A period that ends a
# sentence is not a file extension, so "the daemon." is still copy.
_DAEMON_WORD = re.compile(r'(?<![\w./\\-])daemons?(?![\w+-]|\.\w)', re.IGNORECASE)

# A number written beside its plural noun by hand; term.count agrees the two.
_HAND_COUNT = re.compile(r'^ (?:[a-z]+ ){0,2}(?:[a-z]+\(s\)|(?:calls|changes|chunks|documents|entries|errors|events|'
                         r'files|items|matches|memories|models|passages|records|results|rows|sessions|sources|'
                         r'tools|vectors|warnings|workspaces)\b)')

# Where one sentence of a reason ends and the next begins.
_SENTENCE_BREAK = re.compile(r'(?<=[.!?]) +(?=[A-Z])')
# Names that keep their own capital letter at the start of a reason.
_NAME_START = re.compile(r"(?:Daecore|Ctrl-C|Claude|Codex|Windows|Git|OneDrive|Dropbox|Google|Gemma|Ettin|"
                         r"Hugging Face|Python|[A-Z][A-Z0-9_]+)\b")
# A daecore command written with the long form of -v.
_LONG_VERBOSE = re.compile(r'\bdaecore(?: [a-z][a-z-]*)+ --verbose\b')

_LEADING_IDENTIFIER = re.compile(r'(?:daecore\b|--|[a-z]+_[a-z0-9_]*\b|[a-z]+:|mem_|imp_|corp_|[./\\~]|\d)')


def _source_files():
    for path in sorted(_census.SRC.rglob('*.py')):
        rel = path.relative_to(_census.SRC).as_posix()
        if rel.startswith('eval/'):
            continue
        yield rel, ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _literal(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return ''.join(part.value if isinstance(part, ast.Constant) else '{}' for part in node.values)
    return None


def _texts(node):
    if isinstance(node, ast.IfExp):
        yield from _texts(node.body)
        yield from _texts(node.orelse)
    else:
        yield _literal(node)


def _labels(tree, *, copy=False):
    """Literal labels and titles; with ``copy``, also their detail text."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == 'notify' and len(node.args) > 1:
            # Uninstall reports its steps through a notify() hook that renders term.step.
            for text in _texts(node.args[1]):
                yield node.lineno, text
        if not isinstance(node.func, ast.Attribute):
            continue
        owner, name = node.func.value, node.func.attr
        index = None
        if isinstance(owner, ast.Name) and owner.id == 'term' and name in _TERM_LABEL_CALLS:
            index = _TERM_LABEL_CALLS[name]
        elif name in _FLOW_LABEL_CALLS and isinstance(owner, ast.Name) and owner.id in {'flow', 'parent'}:
            index = _FLOW_LABEL_CALLS[name]
        if index is not None and len(node.args) > index:
            for text in _texts(node.args[index]):
                yield node.lineno, text
        if copy and (index is not None or name == 'finish'):
            for keyword in node.keywords:
                if keyword.arg in _COPY_KEYWORDS:
                    for text in _texts(keyword.value):
                        yield node.lineno, text
        if name == 'finish':
            for keyword in node.keywords:
                if keyword.arg == 'title':
                    yield node.lineno, _literal(keyword.value)


def _renders_to_terminal(tree) -> bool:
    """Whether the module imports the terminal facade itself."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == 'daecore' and any(
            alias.name == 'term' for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('daecore.term'):
            return True
        if isinstance(node, ast.Import) and any(alias.name.startswith('daecore.term') for alias in node.names):
            return True
    return False


def test_terminal_labels_are_sentence_case_without_a_trailing_period():
    offenders = []
    for rel, tree in _source_files():
        for line, text in _labels(tree):
            if not text or text.startswith('{}'):
                continue
            stripped = text.strip()
            first = stripped[:1]
            if first.isalpha() and first.islower() and not _LEADING_IDENTIFIER.match(stripped):
                offenders.append(f'{rel}:{line} lowercase: {stripped!r}')
            if stripped.endswith('.') and not stripped.endswith('...') and '. ' not in stripped.rstrip('.'):
                offenders.append(f'{rel}:{line} trailing period: {stripped!r}')
    assert offenders == [], '\n'.join(offenders)


def _label_place(rel, name):
    """Which argument of a call to ``name`` a running row shows, if any."""
    if name == 'Step':
        return _STEP_WORDS.get(rel)
    if name in {'report', 'progress'}:
        return 0 if rel.startswith('transfer/') else None
    return _WORKING_CALLS.get(name)


def _working_labels(rel, tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
        index = _label_place(rel, name)
        if index is None or len(node.args) <= index:
            continue
        # A step's own name, such as a mode, starts with a small letter.
        yield from ((node.lineno, text) for text in _texts(node.args[index]) if text and text[0].isupper())


def test_running_rows_share_one_vocabulary():
    rows = [(rel, line, text) for rel, tree in _source_files() if not rel.startswith('term/')
            for line, text in _working_labels(rel, tree)]
    assert not [row for row in rows if row[2].split()[0] not in _WORKING_WORDS]
    assert {text.split()[0] for _rel, _line, text in rows} == _WORKING_WORDS


def _reasons(tree):
    """Literal reasons Daecore writes on a row: a step's detail and every fix."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'term'):
            continue
        if node.func.attr == 'fix_hint' and node.args:
            for text in _texts(node.args[0]):
                yield node.lineno, text
        if node.func.attr in {'step', 'fix_hint'}:
            for keyword in node.keywords:
                if keyword.arg in {'detail', 'fix'}:
                    for text in _texts(keyword.value):
                        yield node.lineno, text


def test_reasons_are_lowercase_clauses_or_full_sentences():
    """A one-clause reason continues its row in lower case without a final period; a
    reason of several sentences is written as sentences. Names keep their capitals."""
    offenders = []
    for rel, tree in _source_files():
        for line, text in _reasons(tree):
            stripped = (text or '').strip()
            if not stripped or stripped.startswith('{}'):
                continue
            sentences = len(_SENTENCE_BREAK.split(stripped.rstrip('.')))
            if sentences > 1:
                if not (stripped[0].isupper() and stripped.endswith('.')):
                    offenders.append(f'{rel}:{line} not written as sentences: {stripped!r}')
                continue
            if stripped[0].isupper() and not _NAME_START.match(stripped):
                offenders.append(f'{rel}:{line} capitalized clause: {stripped!r}')
            if stripped.endswith('.') and not stripped.endswith('...'):
                offenders.append(f'{rel}:{line} trailing period: {stripped!r}')
    assert offenders == [], '\n'.join(offenders)


def test_commands_in_copy_use_short_flags():
    """Every text that names a daecore command spells its flags the short way: ``-v``."""
    offenders = []
    for rel, tree in _source_files():
        for node in ast.walk(tree):
            text = _literal(node)
            if text and _LONG_VERBOSE.search(text):
                offenders.append(f'{rel}:{node.lineno} {text!r}')
    assert offenders == [], '\n'.join(offenders)


def test_terminal_copy_names_daecore_not_its_daemon():
    offenders = []
    for rel, tree in _source_files():
        for line, text in _labels(tree, copy=True):
            if text and _DAEMON_WORD.search(text):
                offenders.append(f'{rel}:{line} {text!r}')
    assert offenders == [], '\n'.join(offenders)


def test_help_text_follows_the_copy_rules():
    """Command and option help reads like the rest of the terminal copy."""
    offenders = []
    for rel, tree in _source_files():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not (
                getattr(node.func, 'attr', None) in {'add_argument', 'add_parser'}
                or getattr(node.func, 'id', None) == 'DesignedVerbParser'
            ):
                continue
            for keyword in node.keywords:
                text = _literal(keyword.value) if keyword.arg in {'help', 'description', 'epilog'} else None
                if not text:
                    continue
                stripped = text.strip()
                first = stripped[:1]
                if first.isalpha() and first.islower() and not _LEADING_IDENTIFIER.match(stripped):
                    offenders.append(f'{rel}:{node.lineno} lowercase {keyword.arg}: {stripped!r}')
                single = '. ' not in stripped.rstrip('.')
                if keyword.arg != 'description' or single:
                    if stripped.endswith('.') and not stripped.endswith('...'):
                        offenders.append(f'{rel}:{node.lineno} trailing period: {stripped!r}')
                if keyword.arg == 'epilog' and 'exit' in stripped.lower() and not stripped.startswith('Exit codes: '):
                    offenders.append(f'{rel}:{node.lineno} exit footer: {stripped!r}')
                if _DAEMON_WORD.search(stripped):
                    offenders.append(f'{rel}:{node.lineno} names the daemon: {stripped!r}')
    assert offenders == [], '\n'.join(offenders)


def test_terminal_copy_counts_through_term_count():
    """A count beside its noun comes from term.count, so one reads "1 file"."""
    offenders = []
    for rel, tree in _source_files():
        if not _renders_to_terminal(tree):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.JoinedStr):
                continue
            for before, part in pairwise(node.values):
                if not (isinstance(before, ast.FormattedValue) and isinstance(part, ast.Constant)
                        and isinstance(part.value, str) and _HAND_COUNT.match(part.value)):
                    continue
                func = getattr(before.value, 'func', None)
                name = getattr(func, 'attr', None) or getattr(func, 'id', None) or ''
                # term.count and the byte formatter already carry their unit.
                if not name.endswith(('count', 'format_bytes')):
                    offenders.append(f'{rel}:{node.lineno} {ast.unparse(node)[:100]}')
    assert offenders == [], '\n'.join(offenders)


def test_exception_class_names_reach_only_logs_and_machine_records():
    """People read an exception's message; its class name is written only
    through ``exception_text.diagnostic_text`` (logs) or ``type_name``
    (fields and codes that key on the type)."""
    offenders = []
    for rel, tree in _source_files():
        if rel in _EXCEPTION_NAME_OWNERS:
            continue
        # Names bound by ``except ... as name`` or named for an exception; a type
        # check on any other value is not copy.
        caught = {node.name for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler) and node.name}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Attribute) and node.attr == '__name__'):
                continue
            owner = node.value
            if isinstance(owner, ast.Call) and getattr(owner.func, 'id', None) == 'type' and owner.args:
                owner = owner.args[0]
            elif isinstance(owner, ast.Attribute) and owner.attr == '__class__':
                owner = owner.value
            elif not (isinstance(owner, ast.Name) and owner.id in {'exc_type', 'error_type'}):
                continue
            if isinstance(owner, ast.Name) and (owner.id in caught | {'exc_type', 'error_type'}
                                                or _EXCEPTION_VARIABLE.fullmatch(owner.id)):
                offenders.append(f'{rel}:{node.lineno}')
    assert offenders == [], 'exception class names outside logs and machine records:\n' + '\n'.join(offenders)


def test_only_named_channels_write_to_standard_streams():
    offenders = []
    for rel, tree in _source_files():
        if rel.startswith('term/') or rel in _RAW_OUTPUT_OWNERS:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            raw_print = isinstance(func, ast.Name) and func.id == 'print'
            raw_write = (isinstance(func, ast.Attribute) and func.attr == 'write'
                         and isinstance(func.value, ast.Attribute) and func.value.attr in {'stdout', 'stderr'}
                         and isinstance(func.value.value, ast.Name) and func.value.value.id == 'sys')
            if raw_print or raw_write:
                offenders.append(f'{rel}:{node.lineno}')
    assert offenders == [], 'raw terminal output bypasses daecore.term:\n' + '\n'.join(offenders)
