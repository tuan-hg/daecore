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
import sys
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


def _operator_surfaces() -> tuple[str, ...]:
    """Roots a verification run must never name in its evidence.

    The repository is included alongside the profile: on a host where the
    checkout does not live under the home directory, a child writing into the
    working tree — the escape this scan was added for — would otherwise pass.
    """
    from installation_verifier.sandbox import repository_root  # noqa: PLC0415

    return (str(Path.home()), str(repository_root()))


def _operator_paths_in(text: str) -> set[str]:
    """Every operator root the given text names, in any spelling.

    Both separators and both escapings: a Windows path arrives in JSON with its
    backslashes doubled, so matching only the raw form would report a clean
    receipt for a leaking one.
    """
    found = set()
    for root in _operator_surfaces():
        if not root:
            continue
        spellings = {root, root.replace('\\', '/')}
        spellings |= {json.dumps(item)[1:-1] for item in tuple(spellings)}
        if any(spelling in text for spelling in spellings):
            found.add(root)
    return found


def _redact_operator_paths(text: str) -> str:
    replacements = {
        str(Path.home()): '<operator_home>',
        _operator_surfaces()[1]: '<repository_root>',
    }
    for absolute, role in sorted(
        replacements.items(), key=lambda item: -len(item[0])
    ):
        text = text.replace(absolute, role)
        text = text.replace(absolute.replace('\\', '/'), role)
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
        run_id: str,
        started_at: str,
        roles: dict[str, str],
    ) -> None:
        self._path = Path(path)
        self._roles = dict(roles)
        # Leaks are detected on the raw text at record time, never on the
        # sealed payload: redaction runs first, and one of the roles it
        # rewrites (`sandbox_models`) is operator-supplied — pointing it into
        # the operator's own tree would rewrite exactly the paths the scan
        # exists to find.
        self._leaks: set[str] = set()
        self._payload: dict[str, Any] = {
            'schema': SCHEMA,
            'profile': self.redact(profile),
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
        self.flush()

    # -- redaction ---------------------------------------------------------

    def redact(self, value: Any) -> Any:
        """Replace sandbox paths with role names and record operator paths.

        Longest path first: ``sandbox_root`` is a prefix of every other role, so
        replacing it first would mask the more specific names.
        """
        if isinstance(value, str):
            text = value
            self._leaks |= _operator_paths_in(text)
            for absolute, role in sorted(
                self._roles.items(), key=lambda item: -len(item[0])
            ):
                text = text.replace(absolute, f'<{role}>')
                text = text.replace(absolute.replace('\\', '/'), f'<{role}>')
            return _redact_operator_paths(text)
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
            _redact_operator_paths(path) for path in leaks
        ]

        statuses = {row['status'] for row in self._payload['steps']}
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
        staged = self._path.with_name(self._path.name + '.staged')
        staged.write_text(
            json.dumps(self._payload, indent=2, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        os.replace(staged, self._path)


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
    'SCHEMA',
    'STATUS_DEGRADED',
    'STATUS_FAILED',
    'STATUS_NOT_RUN',
    'STATUS_PASSED',
    'Step',
    'distribution',
    'percentile',
]
