"""Resource admission before source and parser allocations, shared across stages."""
from __future__ import annotations

import shutil
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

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
                raise InputBudgetExceeded(f'{self.source}: parser {name} budget exhausted')
            setattr(self, name, remaining)
        if time.monotonic() > self.deadline:
            raise InputBudgetExceeded(f'{self.source}: parser time budget exhausted')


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
                raise InputBudgetExceeded(f'{source}: JSON nesting budget exhausted')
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
        self.storage = (shutil.disk_usage(directory).free // 4 if directory is not None else 0)
        self.deadline = time.monotonic() + CAPTURE_SECONDS
        self._lock = threading.Lock()

    def reserve(self, size, source, *, copied, timed=True):
        with self._lock:
            if size < 0 or size > self.remaining:
                raise InputBudgetExceeded(f'{source}: snapshot read budget exhausted')
            if copied and (size > self.storage or shutil.disk_usage(self.directory).free - size < 256 * 1024 * 1024):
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
        if self.directory is not None and shutil.disk_usage(self.directory).free < 256 * 1024 * 1024:
            raise InputBudgetExceeded(f'{source}: snapshot disk reserve exhausted')


__all__ = ['CaptureBudget', 'InputBudgetExceeded', 'admit_json', 'allocation_remaining',
           'bounded_parse', 'bounded_text_lines', 'charge', 'document_input_limit', 'parsing_budget']
