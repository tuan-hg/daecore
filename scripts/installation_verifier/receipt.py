"""The one receipt every installation-verification lane writes into.

Source/install equivalence, installed-system verification, the service-
performance envelope and the fault drills all report through
``daecore.installation-verification.v1``. One schema rather than three keeps a
later reader from having to reconcile parallel vocabularies, and it makes the
honest states — ``not_run``, ``degraded``, ``failed`` — impossible to omit by
simply not writing a section.

Two properties matter more than the field list:

* **Content-free.** A receipt carries hashes, counts, identities, status and
  timing. It never carries corpus text, queries, secrets, usernames or absolute
  personal paths. Sandbox paths are rewritten to role names, and any surviving
  operator path fails redaction rather than being published.
* **Written even when the run dies.** A partial receipt is the only way to know
  which boundary was last reached, so it is flushed atomically after every step
  rather than assembled at the end.

An open threshold is a first-class value. Where no limit has been approved, the
receipt records the measurement and leaves ``threshold`` null with a stated
reason. Deriving a threshold from the run that just produced the numbers would
turn an observation into a gate that can never fail.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = 'daecore.installation-verification.v1'

# Every obligation this verifier knows how to report on. Naming them up front is
# what makes a skipped scenario visible: anything never recorded is emitted as
# `not_run` with its reason rather than silently absent.
STATUS_PASSED = 'passed'
STATUS_FAILED = 'failed'
STATUS_DEGRADED = 'degraded'
# An obligation this profile drives that did not produce data — a gap in the
# evidence, so it lowers the run's verdict.
STATUS_NOT_RUN = 'not_run'
# An obligation named so the receipt stays complete, which this profile has no
# scenario for. It remains a gap: saying why evidence is absent is honest, but
# it does not satisfy the obligation or permit a clean release verdict.
STATUS_UNDRIVEN = 'undriven'


class ReceiptError(RuntimeError):
    """A durable receipt path cannot be owned safely by this run."""


def _windows_path_aliases(path: Path) -> set[str]:
    aliases = {str(path)}
    if os.name != 'nt':
        return aliases
    try:
        import ctypes

        for api_name in ('GetLongPathNameW', 'GetShortPathNameW'):
            api = getattr(ctypes.windll.kernel32, api_name)
            buffer = ctypes.create_unicode_buffer(32768)
            length = api(str(path), buffer, len(buffer))
            if 0 < length < len(buffer):
                aliases.add(buffer.value)
    except (AttributeError, OSError, ValueError):
        pass
    return aliases


def _path_spellings(path: str | Path) -> tuple[str, ...]:
    # Keep the spelling the caller supplied as well as the resolved target.
    # On POSIX, common roots such as /tmp and /home may be symlinks; retaining
    # only the target would let child output containing the public spelling
    # pass both redaction and leak detection.
    literal = Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
    candidates = {literal, literal.resolve(strict=False)}
    spellings: set[str] = set()
    for candidate in candidates:
        for alias in _windows_path_aliases(candidate):
            variants = {alias, alias.replace('\\', '/')}
            spellings |= variants
            spellings |= {json.dumps(item)[1:-1] for item in variants}
    return tuple(sorted(spellings, key=len, reverse=True))


# A root's name ends at a separator, a quote, whitespace or the end of the text, at a list,
# assignment, redirection or pipe mark, or at closing punctuation that ends a sentence:
# `C:\tmp\x` names `C:\tmp\x\pip`, the root in "failed (C:\tmp\x)." and in
# `PATH=C:\tmp\x;C:\bin`, never the siblings `x-run`, `x.old` or `x+old`. Detection fails
# closed: a POSIX sibling such as `x;old` is reported too, never a leak missed.
_NAME_END = r'(?=$|[\\/"\'\s;=<>|&*?]|[.,:!)\]}]+(?:$|[\\/"\'\s;=<>|&*?]))'
# An exemption asks more: a separator that does not start an escaped character, a Windows
# path-list `;` before another drive, or a space, quote or closing punctuation with no path
# in the word after it, so `...\sandbox old\private.txt` is not inside `...\sandbox`. A
# sibling whose name has further spaces still reads as prose; only path-valued evidence
# could tell them apart.
_TRUSTED_END = (
    r'(?=$|[\\/](?!u[0-9a-fA-F]{4})|;(?=[A-Za-z]:[\\/])'
    r'|(?:[\s"\']|[.,;:!?)\]}>]+(?=$|[\s"\']))(?![^\s\\/"\']*[\\/]))'
)
# A trusted path that steps back out through `..` anywhere covers nothing it names.
_PARENT_STEP = re.compile(r'(?:^|[\\/])\.\.(?=[\\/]|$)')


def _climbs_out(text: str, start: int) -> bool:
    return _PARENT_STEP.search(re.match(r'[^\s"\';]*', text[start:]).group()) is not None


def _path_pattern(spelling: str, end: str = _NAME_END) -> re.Pattern[str]:
    boundary = '' if spelling.endswith(('\\', '/')) else end
    return re.compile(re.escape(spelling) + boundary, re.IGNORECASE if os.name == 'nt' else 0)


def _replace_path(text: str, path: str | Path, replacement: str) -> str:
    for spelling in _path_spellings(path):
        text = _path_pattern(spelling).sub(lambda _match: replacement, text)
    return text


def _operator_surfaces(extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Roots a verification run must never name in its evidence.

    The repository is included alongside the profile: on a host where the
    checkout does not live under the home directory, a child writing into the
    working tree — the escape this scan was added for — would otherwise pass.
    """
    from installation_verifier.sandbox import repository_root  # noqa: PLC0415

    roots = (str(Path.home()), str(repository_root()), *extra)
    unique: dict[str, str] = {}
    for root in roots:
        if not root:
            continue
        literal = os.path.abspath(os.path.expanduser(root))
        key = os.path.normcase(literal)
        unique.setdefault(key, literal)
    return tuple(unique.values())


def _operator_paths_in(
    text: str,
    *,
    roots: tuple[str, ...] | None = None,
    trusted_roots: tuple[str, ...] = (),
) -> set[str]:
    """Every operator root the given text names, in any spelling.

    Both separators and both escapings: a Windows path arrives in JSON with its
    backslashes doubled, so matching only the raw form would report a clean
    receipt for a leaking one.
    """
    # A trusted root exempts only the operator path it covers, and only where its own
    # name plainly ends, so a longer operator path never hides behind it.
    trusted = [
        match.span() for root in trusted_roots for spelling in _path_spellings(root)
        for match in _path_pattern(spelling, _TRUSTED_END).finditer(text)
        if not _climbs_out(text, match.end())
    ]
    found = set()
    for root in roots or _operator_surfaces():
        if root and any(
            not any(start <= match.start() and match.end() <= end for start, end in trusted)
            for spelling in _path_spellings(root)
            for match in _path_pattern(spelling).finditer(text)
        ):
            found.add(root)
    return found


def _redact_operator_paths(
    text: str,
    *,
    roots: tuple[str, ...] | None = None,
) -> str:
    surfaces = roots or _operator_surfaces()
    replacements = {
        root: (
            '<operator_home>' if index == 0
            else '<repository_root>' if index == 1
            else f'<operator_surface_{index - 1}>'
        )
        for index, root in enumerate(surfaces)
    }
    for absolute, role in sorted(
        replacements.items(), key=lambda item: -len(item[0])
    ):
        text = _replace_path(text, absolute, role)
    return text


@dataclass
class Step:
    """One command, probe or measurement and what it proved."""

    name: str
    status: str
    detail: str = ''
    duration_ms: float | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'name': self.name,
            'status': self.status,
        }
        if self.detail:
            payload['detail'] = self.detail
        if self.duration_ms is not None:
            payload['duration_ms'] = round(self.duration_ms, 3)
        if self.data:
            payload['data'] = self.data
        return payload


class Receipt:
    """One run's accumulating, atomically-flushed evidence."""

    def __init__(
        self,
        *,
        path: Path,
        profile: str,
        required_scenarios: tuple[str, ...] = (),
        run_id: str,
        started_at: str,
        roles: dict[str, str],
        operator_roots: tuple[str, ...] = (),
        trusted_roots: tuple[str, ...] = (),
        lock_path: Path | None = None,
        path_is_unique: bool = False,
    ) -> None:
        self._path = Path(path)
        self._roles = dict(roles)
        self._operator_roots = _operator_surfaces(operator_roots)
        self._trusted_roots = tuple(
            os.path.abspath(os.path.expanduser(root)) for root in trusted_roots
        )
        self._lock_path = (
            None
            if path_is_unique
            else Path(lock_path) if lock_path is not None
            else self._path.with_name(self._path.name + '.lock')
        )
        self._lock_handle = None
        self._run_id = run_id
        # Leaks are detected on the raw text at record time, never on the
        # sealed payload: redaction runs first, and one of the roles it
        # rewrites (`sandbox_models`) is operator-supplied — pointing it into
        # the operator's own tree would rewrite exactly the paths the scan
        # exists to find.
        self._leaks: set[str] = set()
        self._payload: dict[str, Any] = {
            'schema': SCHEMA,
            'profile': self.redact(profile),
            'required_scenarios': list(required_scenarios),
            'run_id': run_id,
            'started_at': started_at,
            'finished_at': None,
            'verdict': STATUS_NOT_RUN,
            'host': {
                'system': platform.system(),
                'release': platform.release(),
                'machine': platform.machine(),
                'python': platform.python_version(),
                'executable_is_venv': sys.prefix != sys.base_prefix,
                'cpu_count': os.cpu_count(),
            },
            'artifact': {},
            'environment_policy': {},
            'steps': [],
            'measurements': [],
            'open_claims': [],
        }
        self._acquire_path_lock()
        try:
            self.flush()
        except BaseException:
            self.close()
            raise

    def _acquire_path_lock(self) -> None:
        """Claim one explicit receipt path for this process lifetime."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self._lock_path
        if lock_path is None:
            return
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = lock_path.open('a+b')
        try:
            handle.seek(0)
            if handle.read(1) == b'':
                handle.seek(0)
                handle.write(b'0')
                handle.flush()
        except OSError as exc:
            handle.close()
            raise ReceiptError(
                f'another verifier run owns receipt path {self._path}'
            ) from exc
        try:
            if os.name == 'nt':
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise ReceiptError(
                f'another verifier run owns receipt path {self._path}'
            ) from exc
        self._lock_handle = handle

    def close(self) -> None:
        handle, self._lock_handle = self._lock_handle, None
        if handle is None:
            return
        try:
            if os.name == 'nt':
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    # -- redaction ---------------------------------------------------------

    def redact(self, value: Any) -> Any:
        """Replace sandbox paths with role names and record operator paths.

        Longest path first: ``sandbox_root`` is a prefix of every other role, so
        replacing it first would mask the more specific names.
        """
        if isinstance(value, str):
            text = value
            self._leaks |= _operator_paths_in(
                text,
                roots=self._operator_roots,
                trusted_roots=self._trusted_roots,
            )
            for absolute, role in sorted(
                self._roles.items(), key=lambda item: -len(item[0])
            ):
                text = _replace_path(text, absolute, f'<{role}>')
            return _redact_operator_paths(text, roots=self._operator_roots)
        if isinstance(value, dict):
            return {key: self.redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        return value

    def operator_path_leaks(self) -> list[str]:
        """Every operator-owned path any recorded text named.

        This is the cheap form of the before/after operator-surface census: a
        child that read or wrote an operator-owned path almost always names it
        in its output, and a receipt that names it must not be published. It is
        not a filesystem census — a child that writes outside the run root
        without saying so leaves nothing here to find.
        """
        return sorted(self._leaks)

    # -- accumulation ------------------------------------------------------

    def artifact(self, **fields: Any) -> None:
        self._payload['artifact'].update(self.redact(fields))
        self.flush()

    def environment_policy(self, **fields: Any) -> None:
        self._payload['environment_policy'].update(self.redact(fields))
        self.flush()

    def step(self, step: Step) -> Step:
        self._payload['steps'].append(self.redact(step.as_dict()))
        self.flush()
        return step

    def measure(
        self,
        *,
        name: str,
        unit: str,
        samples: list[float],
        threshold: float | None,
        threshold_source: str,
        cost_class: str,
        notes: str = '',
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one distribution with its threshold disposition.

        ``threshold`` is ``None`` whenever no limit has been approved in advance,
        and ``threshold_source`` then says so explicitly. The verdict for such a
        row is ``open``: measured honestly, not judged.
        """
        row = distribution(samples)
        row.update({
            'name': name,
            'unit': unit,
            'cost_class': cost_class,
            'threshold': threshold,
            'threshold_source': threshold_source,
        })
        if row['p95'] is None:
            # No successful sample. Tested before the threshold, because an
            # unjudged empty row would otherwise read `open` — the same word a
            # clean measurement with no approved limit carries.
            row['verdict'] = STATUS_NOT_RUN
        elif threshold is None:
            row['verdict'] = 'open'
        else:
            row['verdict'] = (
                STATUS_PASSED if row['p95'] <= threshold else STATUS_FAILED
            )
        if notes:
            row['notes'] = notes
        if extra:
            row['extra'] = self.redact(extra)
        self._payload['measurements'].append(row)
        self.flush()
        return row

    def open_claim(self, *, name: str, status: str, reason: str) -> None:
        """Record an obligation this run did not discharge, and why."""
        self._payload['open_claims'].append(self.redact({
            'name': name,
            'status': status,
            'reason': reason,
        }))
        self.flush()

    def finish(self, *, finished_at: str) -> str:
        """Seal the receipt and derive its verdict from everything in it.

        Steps are not the whole record. A measurement that breached a limit
        approved in advance is a failure of the run, and a receipt naming an
        operator path is unpublishable whatever its steps did — deriving the
        verdict from steps alone reported `passed` for both.
        """
        self._payload['finished_at'] = finished_at
        leaks = self.operator_path_leaks()
        self._payload['leaked_operator_paths'] = [
            _redact_operator_paths(path, roots=self._operator_roots)
            for path in leaks
        ]

        statuses = {row['status'] for row in self._payload['steps']}
        required = tuple(self._payload.get('required_scenarios') or ())
        latest_steps = {}
        for row in self._payload['steps']:
            if isinstance(row, dict) and row.get('name'):
                latest_steps.setdefault(row['name'], row)
        missing = [name for name in required if name not in latest_steps]
        unsatisfied = [
            name for name in required
            if name in latest_steps
            and latest_steps[name].get('status') != STATUS_PASSED
        ]
        satisfied = [
            name for name in required
            if name in latest_steps
            and latest_steps[name].get('status') == STATUS_PASSED
        ]
        self._payload['scenario_coverage'] = {
            'complete': not missing and not unsatisfied,
            'satisfied': satisfied,
            'missing': missing,
            'unsatisfied': unsatisfied,
        }
        if missing or unsatisfied:
            statuses.add(STATUS_NOT_RUN)
        # `open` is not a status: an unjudged measurement carries no verdict
        # into the run's own, which is the point of leaving it open. `not_run`
        # does carry — an obligation that produced no data is a gap in the
        # evidence, and a run with gaps is not a run that passed.
        statuses |= {
            row['verdict'] for row in self._payload['measurements']
            if row.get('verdict') in {STATUS_FAILED, STATUS_DEGRADED, STATUS_NOT_RUN}
        }
        statuses |= {
            (
                STATUS_NOT_RUN
                if claim['status'] == STATUS_UNDRIVEN
                else claim['status']
            )
            for claim in self._payload['open_claims']
        }
        if leaks or STATUS_FAILED in statuses:
            verdict = STATUS_FAILED
        elif STATUS_DEGRADED in statuses or STATUS_NOT_RUN in statuses:
            verdict = STATUS_DEGRADED
        elif not statuses:
            verdict = STATUS_NOT_RUN
        else:
            verdict = STATUS_PASSED
        self._payload['verdict'] = verdict
        self.flush()
        return verdict

    @property
    def payload(self) -> dict[str, Any]:
        return self._payload

    def flush(self) -> None:
        """Write the receipt atomically so a killed run still leaves one."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=f'.{self._path.name}.', suffix='.staged', dir=self._path.parent)
        staged = Path(name)
        # This standalone verifier must not import the package under test.
        # Windows readers can briefly deny replacement while polling a receipt.
        with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
            handle.write(json.dumps(self._payload, indent=2, sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(5):
            try:
                os.replace(staged, self._path)
                break
            except PermissionError as exc:
                if attempt == 4 or getattr(exc, 'winerror', None) not in {5, 32, 33}:
                    raise
                time.sleep(0.025 * (attempt + 1))



def percentile(samples: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile.

    Nearest-rank rather than interpolated: every reported value is one measured
    observation, so a p95 can always be traced back to a run that happened.
    """
    if not samples:
        return None
    ordered = sorted(samples)
    rank = max(1, min(len(ordered), int(-(-fraction * len(ordered) // 1))))
    return round(ordered[rank - 1], 3)


def distribution(samples: list[float]) -> dict[str, Any]:
    """Summarize a sample set without hiding its size."""
    return {
        'samples': len(samples),
        'min': round(min(samples), 3) if samples else None,
        'p50': percentile(samples, 0.50),
        'p95': percentile(samples, 0.95),
        'p99': percentile(samples, 0.99),
        'max': round(max(samples), 3) if samples else None,
        'raw': [round(value, 3) for value in samples],
    }


__all__ = [
    'Receipt',
    'ReceiptError',
    'SCHEMA',
    'STATUS_DEGRADED',
    'STATUS_FAILED',
    'STATUS_NOT_RUN',
    'STATUS_PASSED',
    'Step',
    'distribution',
    'percentile',
]
