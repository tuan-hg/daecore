"""Resource admission before source and parser allocations, shared across stages."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

from daecore import disk_capacity

# Allocation is cumulative work, not a sample of the process's changing RSS.
# Charging before construction also bounds short-lived parser amplification.
PARSE_ALLOCATION_BYTES = 256 * 1024 * 1024
PARSE_WORK_UNITS = 32_000_000
PARSE_OUTPUT_BYTES = 32 * 1024 * 1024
PARSE_OBJECTS = 250_000
PARSE_SECONDS = 60.0
# A complete-list build holds every chunk until publication, so the text it
# retains is bounded apart from each file's own parser budget.
RETAINED_OUTPUT_BYTES = 256 * 1024 * 1024
CAPTURE_BYTES = 32 * 1024 * 1024 * 1024
CAPTURE_SECONDS = 30 * 60.0
JSON_MAX_INPUT_BYTES = 16 * 1024 * 1024
DOCUMENT_INPUT_BYTES = 64 * 1024 * 1024
HTML_INPUT_BYTES = 16 * 1024 * 1024


def document_input_limit(suffix: str) -> int:
    """One raw-byte ceiling shared by capture and the document decoder."""
    return HTML_INPUT_BYTES if suffix.lower() in {'.html', '.htm'} else DOCUMENT_INPUT_BYTES


class InputBudgetExceeded(RuntimeError):
    """An incomplete input must never replace a previously complete index."""


class DocumentLimitExceeded(InputBudgetExceeded):
    """One file is over its own limit; it is left out as unsupported, never truncated."""

    # What stopped the read, kept on the outcome so a failure is classified by its cause, never by its message.
    cause = 'file_limit'

    def __init__(self, source, reason: str):
        super().__init__(f'{source}: {reason}')
        self.reason = reason


class TimeLimitExceeded(DocumentLimitExceeded):
    """A parser's or decoder's deadline passed: how long a read took, which proves nothing about the file."""

    cause = 'time_limit'


class MemoryLimitExceeded(DocumentLimitExceeded):
    """The decoder's memory cap stopped it: the state of that process, which proves nothing about the file alone."""

    cause = 'memory_limit'


@dataclass(frozen=True)
class OverLimitInput:
    """A planned file over its input limit by size alone; it has no copy to read."""

    reason: str


def limit_size(size: int) -> str:
    """A byte limit as configured: whole MiB, otherwise exact bytes."""
    return f'{size >> 20} MiB' if size and not size % (1 << 20) else f'{size:,} bytes'


def _parse_limit(name: str) -> str:
    return {
        'allocation': f'parser allocation limit exceeded ({limit_size(PARSE_ALLOCATION_BYTES)})',
        'work': f'parser work limit exceeded ({PARSE_WORK_UNITS:,} units)',
        'output': f'parser output limit exceeded ({limit_size(PARSE_OUTPUT_BYTES)})',
        'objects': f'parser object limit exceeded ({PARSE_OBJECTS:,} objects)',
        'time': f'parser time limit exceeded ({PARSE_SECONDS:g} seconds)',
    }[name]


@dataclass
class ParseBudget:
    source: str
    allocation: int = field(default_factory=lambda: PARSE_ALLOCATION_BYTES)
    work: int = field(default_factory=lambda: PARSE_WORK_UNITS)
    output: int = field(default_factory=lambda: PARSE_OUTPUT_BYTES)
    objects: int = field(default_factory=lambda: PARSE_OBJECTS)
    deadline: float = field(default_factory=lambda: time.monotonic() + PARSE_SECONDS)

    def spend(self, *, allocation=0, work=0, output=0, objects=0):
        for name, amount in (('allocation', allocation), ('work', work),
                             ('output', output), ('objects', objects)):
            remaining = getattr(self, name) - amount
            if remaining < 0:
                raise DocumentLimitExceeded(self.source, _parse_limit(name))
            setattr(self, name, remaining)
        if time.monotonic() > self.deadline:
            raise TimeLimitExceeded(self.source, _parse_limit('time'))


_CURRENT: ContextVar[ParseBudget | None] = ContextVar('daecore_parse_budget', default=None)


@contextmanager
def parsing_budget(source):
    existing = _CURRENT.get()
    previous_source = existing.source if existing is not None else None
    if existing is not None and hasattr(source, '__fspath__'):
        existing.source = str(source)
    token = _CURRENT.set(existing or ParseBudget(str(source)))
    try:
        yield _CURRENT.get()
    finally:
        if existing is not None:
            existing.source = previous_source
        _CURRENT.reset(token)


def charge(*, allocation=0, work=0, output=0, objects=0):
    budget = _CURRENT.get()
    if budget is not None:
        budget.spend(allocation=allocation, work=work, output=output, objects=objects)


def allocation_remaining():
    budget = _CURRENT.get()
    return budget.allocation if budget is not None else PARSE_ALLOCATION_BYTES


def bounded_text_lines(stream):
    """Never let a newline-free record allocate past the remaining budget."""
    while True:
        limit = min(PARSE_ALLOCATION_BYTES, allocation_remaining()) // 8
        line = stream.readline(limit + 1)
        if not line:
            return
        charge(allocation=len(line) * 8 + 64, work=len(line))
        yield line


def admit_json(text):
    """Charge decoded nodes and nesting before the C JSON decoder allocates."""
    quoted = escaped = False
    depth = nodes = 0
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
            nodes += 1
        elif char in '[{':
            depth += 1
            nodes += 1
            if depth > 128:
                source = _CURRENT.get().source if _CURRENT.get() is not None else '<JSON>'
                raise DocumentLimitExceeded(source, 'JSON nesting limit exceeded (128 levels)')
        elif char in ']}':
            depth -= 1
        elif char in ',:':
            nodes += 1
    charge(allocation=len(text) * 8 + nodes * 256, work=len(text), objects=nodes)


def bounded_parse(function):
    """Give direct parser/splitter consumers the same budget as auto dispatch."""
    @wraps(function)
    def run(source, *args, **kwargs):
        with parsing_budget(source if hasattr(source, '__fspath__') else '<text>'):
            return function(source, *args, **kwargs)
    return run


class CaptureBudget:
    """One thread-safe reservation for all files of a discovery snapshot."""
    def __init__(self, directory=None):
        self.remaining = CAPTURE_BYTES
        self.directory = directory
        self.storage = (disk_capacity.free_bytes(directory) // 4 if directory is not None else 0)
        self.deadline = time.monotonic() + CAPTURE_SECONDS
        self._lock = threading.Lock()

    def reserve(self, size, source, *, copied, timed=True):
        with self._lock:
            if size < 0 or size > self.remaining:
                raise InputBudgetExceeded(f'{source}: snapshot read budget exhausted')
            if copied and (size > self.storage or disk_capacity.free_bytes(self.directory) - size < 256 * 1024 * 1024):
                raise InputBudgetExceeded(f'{source}: snapshot disk budget exhausted')
            self.remaining -= size
            if copied:
                self.storage -= size
        self.check(source, timed=timed)

    def check(self, source, *, timed=True):
        # Capture is timed; files written later in the build, such as document
        # extraction results, keep only the byte and disk limits.
        if timed and time.monotonic() > self.deadline:
            raise InputBudgetExceeded(f'{source}: snapshot time budget exhausted')
        if self.directory is not None and disk_capacity.free_bytes(self.directory) < 256 * 1024 * 1024:
            raise InputBudgetExceeded(f'{source}: snapshot disk reserve exhausted')


__all__ = ['CaptureBudget', 'DocumentLimitExceeded', 'InputBudgetExceeded', 'OverLimitInput', 'admit_json',
           'allocation_remaining', 'bounded_parse', 'bounded_text_lines', 'charge', 'document_input_limit',
           'limit_size', 'parsing_budget']
