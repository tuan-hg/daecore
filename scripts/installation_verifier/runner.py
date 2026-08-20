"""Scenario execution against a real installed Daecore.

Every step here drives a public console command in a child process and then
proves the result by reading state back. Exit zero alone never completes a
step: an installer that returns success without provisioning a store, or a
recall that returns success with an empty index, both look identical to a
runner that only checks return codes.

Measurements observe; they never steer. Nothing in this module reads a timing
and changes a runtime setting, and no threshold is derived from the numbers the
run just produced. Where a limit was approved in advance it is applied by name;
where none exists the row is recorded with an open verdict.

Cost classes separate the three things that a single wall-clock number would
otherwise blend: ``cold`` is the first operation against fresh state, ``warm``
is steady-state repetition, and ``model`` is time spent loading or running an
embedding model rather than in Daecore's own work.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from installation_verifier import equivalence, sandbox
from installation_verifier.receipt import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    Receipt,
    Step,
)

# Approved in advance, and only these. Everything else this run measures has no
# approved limit, and inventing one after seeing the numbers would convert an
# observation into a gate that cannot fail. Each entry states its own
# provenance, so a reader of the receipt can judge the limit without resolving
# a document they may not have.
APPROVED_THRESHOLDS_MS = {
    'recall_warm': (
        3000.0,
        'canonical recall p95 ceiling, project evaluation reference target',
    ),
    'composed_operation': (
        5000.0,
        'composed-operation budget, operator-set 2026-07-28, provisional',
    ),
}


@dataclass
class Outcome:
    """One child command's result, kept whole for the receipt."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def receipt_evidence(self) -> dict[str, object]:
        """Content-free command and output evidence for the receipt."""
        arguments = self.command[1:]
        encoded_argv = json.dumps(
            arguments,
            ensure_ascii=True,
            separators=(',', ':'),
        ).encode('ascii')
        output = (self.stdout + '\0' + self.stderr).encode(
            'utf-8', errors='replace'
        )
        return {
            'operation': arguments[0] if arguments else '',
            'argument_count': max(0, len(arguments) - 1),
            'argv_sha256': hashlib.sha256(encoded_argv).hexdigest(),
            'returncode': self.returncode,
            'output_sha256': hashlib.sha256(output).hexdigest(),
            'output_chars': len(self.stdout) + len(self.stderr),
        }

    def failure_summary(self) -> str:
        evidence = self.receipt_evidence()
        return (
            f'exit {self.returncode}; output '
            f'{evidence["output_sha256"]} ({evidence["output_chars"]} chars)'
        )


class Runner:
    """Drive one installed Daecore and record what it proved."""

    def __init__(self, box: sandbox.Sandbox, receipt: Receipt) -> None:
        self.box = box
        self.receipt = receipt

    # -- child execution ---------------------------------------------------

    def _launch(
        self,
        command: tuple[str, ...],
        *,
        timeout: float,
        cwd: Path,
    ) -> Outcome:
        """Run one child to completion, converting a hang into an outcome.

        Every child in this module goes through here. A timeout that escaped as
        an exception would abort the run at whatever step it happened to reach,
        which is exactly the case the receipt's flush-after-every-step contract
        exists to keep legible.
        """
        started = time.perf_counter()
        try:
            done = subprocess.run(
                command,
                env=sandbox.child_env(self.box),
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout,
            )
            returncode, out, err = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired as exc:
            # `text=True` means the partial output is already `str`; on Windows
            # `subprocess.run` repopulates it from `communicate()` after the
            # kill, so decoding it here would raise inside the handler.
            returncode = 124
            out = exc.stdout or ''
            err = f'timed out after {timeout}s'
        return Outcome(
            command=command,
            returncode=returncode,
            stdout=out,
            stderr=err,
            duration_ms=(time.perf_counter() - started) * 1000.0,
        )

    def run(self, *args: str, timeout: float = 900.0) -> Outcome:
        """Run one installed console command in the sandbox."""
        return self._launch(
            (str(self.box.daecore_exe), *args),
            timeout=timeout,
            cwd=self.box.workspace,
        )

    def step(
        self,
        name: str,
        outcome: Outcome,
        *,
        required: bool = True,
        proof: str = '',
        data: dict | None = None,
    ) -> Step:
        """Record one command with its own reason for passing or failing."""
        if outcome.ok:
            status = STATUS_PASSED
            detail = proof or 'completed'
        else:
            status = STATUS_FAILED if required else STATUS_DEGRADED
            detail = outcome.failure_summary()
        payload = dict(data or {})
        payload.update(outcome.receipt_evidence())
        return self.receipt.step(
            Step(
                name=name,
                status=status,
                detail=detail,
                duration_ms=outcome.duration_ms,
                data=payload,
            )
        )

    def record(
        self,
        name: str,
        *,
        status: str,
        detail: str,
        data: dict | None = None,
        duration_ms: float | None = None,
    ) -> Step:
        return self.receipt.step(
            Step(
                name=name,
                status=status,
                detail=detail,
                duration_ms=duration_ms,
                data=data or {},
            )
        )

    # -- installation ------------------------------------------------------

    def install_exact_wheel(self, wheel: Path, pipx_python: Path) -> Step:
        """Install the exact wheel into the sandbox's own pipx home.

        A verifier-owned pipx rather than the operator's: pipx normally lives in
        the user site, and redirecting ``APPDATA`` — which the sandbox must do —
        moves the user-site root out from under it. Measured directly: with the
        operator's pipx and a redirected profile, the launcher fails with
        ``No module named 'pipx'`` before it can install anything.
        """
        outcome = self._launch(
            (str(pipx_python), '-m', 'pipx', 'install', '--force', str(wheel)),
            timeout=2400.0,
            cwd=self.box.root,
        )
        # Exit zero is not enough: an install that reports success without
        # laying down the console script leaves every later step running
        # against nothing.
        landed = outcome.ok and self.box.daecore_exe.exists()
        return self.record(
            'install_exact_wheel',
            status=STATUS_PASSED if landed else STATUS_FAILED,
            detail=(
                'exact wheel installed into an isolated pipx home'
                if landed
                else outcome.failure_summary()
            ),
            duration_ms=outcome.duration_ms,
            data={'wheel': wheel.name},
        )

    def prove_not_shadowed(self) -> Step:
        """The exact sandbox venv, not another installation, must import."""
        try:
            report = sandbox.interpreter_report(self.box)
        except sandbox.SandboxError as exc:
            return self.record(
                'installed_import_root',
                status=STATUS_FAILED,
                detail=str(exc),
            )
        root = str(report['package_root'])
        expected_venv = self.box.venv_python.parent.parent
        try:
            Path(root).resolve().relative_to(expected_venv.resolve())
            package_in_venv = True
        except ValueError:
            package_in_venv = False
        executable_matches = (
            Path(str(report.get('executable', ''))).resolve()
            == self.box.venv_python.resolve()
        )
        clean = sandbox.shadow_free(root) and package_in_venv and executable_matches
        checkout_on_path = any(
            str(sandbox.repository_root()) in str(entry)
            for entry in report.get('sys_path', [])
        )
        return self.record(
            'installed_import_root',
            status=STATUS_PASSED if clean and not checkout_on_path else STATUS_FAILED,
            detail=(
                'daecore resolves inside the isolated pipx venv'
                if clean and not checkout_on_path
                else 'daecore did not resolve from this exact sandbox venv'
            ),
            data={
                'version': report.get('version'),
                'package_root': root,
                'checkout_on_sys_path': checkout_on_path,
                'package_in_expected_venv': package_in_venv,
                'executable_matches': executable_matches,
            },
        )

    def verify_installed_distribution(self, *, expected_version: str) -> list[Step]:
        """Run dependency validation and inventory the exact installed venv."""
        dependency = self._launch(
            (str(self.box.venv_python), '-m', 'pip', 'check'),
            timeout=300.0,
            cwd=self.box.workspace,
        )
        steps = [self.step(
            'installed_dependency_check',
            dependency,
            proof='pip reports no broken installed requirements',
        )]

        probe = (
            'import importlib.metadata as md, json; '
            'wanted={"daecore","daecore-mcp"}; '
            'entries={e.name:e for e in md.entry_points(group="console_scripts") '
            'if e.name in wanted}; '
            '[entries[name].load() for name in sorted(entries)]; '
            'print(json.dumps({"distributions":sorted('
            '({"name":str(d.metadata.get("Name") or "").lower(),'
            '"version":str(d.version)} for d in md.distributions()),'
            'key=lambda row:(row["name"],row["version"])), '
            '"entry_points":{name:entries[name].value for name in sorted(entries)}}))'
        )
        inspected = self._launch(
            (str(self.box.venv_python), '-c', probe),
            timeout=300.0,
            cwd=self.box.workspace,
        )
        payload: dict[str, object] | None = None
        if inspected.ok:
            try:
                payload = json.loads(inspected.stdout.strip().splitlines()[-1])
            except (IndexError, TypeError, ValueError):
                payload = None

        distributions = payload.get('distributions') if payload else None
        entry_points = payload.get('entry_points') if payload else None
        daecore_versions = [
            str(row.get('version'))
            for row in distributions or []
            if isinstance(row, dict) and row.get('name') == 'daecore'
        ]
        expected_entries = {'daecore', 'daecore-mcp'}
        valid = (
            inspected.ok
            and isinstance(distributions, list)
            and isinstance(entry_points, dict)
            and daecore_versions == [expected_version]
            and set(entry_points) == expected_entries
            and self.box.daecore_exe.is_file()
            and self.box.mcp_exe.is_file()
        )
        evidence = inspected.receipt_evidence()
        if payload is not None:
            evidence.update({
                'distributions': distributions,
                'entry_points': entry_points,
                'launchers_present': {
                    'daecore': self.box.daecore_exe.is_file(),
                    'daecore-mcp': self.box.mcp_exe.is_file(),
                },
            })
        steps.append(self.record(
            'installed_distribution_inventory',
            status=STATUS_PASSED if valid else STATUS_FAILED,
            detail=(
                'installed version, dependencies, and both entry points agree'
                if valid
                else 'installed version or console entry points do not agree'
            ),
            duration_ms=inspected.duration_ms,
            data=evidence,
        ))
        return steps

    # -- equivalence -------------------------------------------------------

    def prove_payload_equivalence(self, manifest: Path) -> list[Step]:
        """Source, wheel, source archive, and installed bytes are one payload."""
        steps: list[Step] = []
        repo = sandbox.repository_root()
        source = equivalence.source_payload(repo)
        try:
            wheel_members = equivalence.manifest_payload(manifest, 'wheel')
            sdist_members = equivalence.manifest_payload(manifest, 'sdist')
        except (KeyError, OSError, ValueError) as exc:
            steps.append(
                self.record(
                    'payload_equivalence_manifest',
                    status=STATUS_FAILED,
                    detail=f'custody manifest inventory unreadable: {exc}',
                )
            )
            return steps

        for name, right in (
            ('source_vs_wheel', wheel_members),
            ('source_vs_sdist', sdist_members),
        ):
            comparison = equivalence.compare('source', source, name, right)
            steps.append(
                self.record(
                    f'payload_equivalence:{name}',
                    status=(
                        STATUS_PASSED if comparison.identical else STATUS_FAILED
                    ),
                    detail=(
                        f'{len(source)} runtime members identical'
                        if comparison.identical
                        else 'runtime payload differs'
                    ),
                    data=comparison.as_dict(),
                )
            )

        try:
            site = equivalence.site_packages_of(self.box.venv_python)
            installed = equivalence.installed_payload(site)
        except (FileNotFoundError, OSError) as exc:
            steps.append(
                self.record(
                    'payload_equivalence:wheel_vs_installed',
                    status=STATUS_NOT_RUN,
                    detail=f'installed distribution not readable: {exc}',
                )
            )
            return steps

        comparison = equivalence.compare(
            'wheel', wheel_members, 'installed', installed
        )
        steps.append(
            self.record(
                'payload_equivalence:wheel_vs_installed',
                status=STATUS_PASSED if comparison.identical else STATUS_FAILED,
                detail=(
                    f'{len(installed)} installed members match the wheel manifest'
                    if comparison.identical
                    else 'the installed payload differs from the shipped wheel'
                ),
                data=comparison.as_dict(),
            )
        )
        return steps

    # -- reads that establish completion ------------------------------------

    def store_provisioned(self) -> bool:
        return (self.box.home / 'projects').is_dir()

    def assert_names(
        self, name: str, outcome: Outcome, token: str, *, why: str
    ) -> Step | None:
        """Require a command's own output to name what it was asked about.

        Exit zero says the command ran, not that it found anything. A recall
        against an index that never absorbed the workspace, or a listing that
        lost the record just written, both exit zero and would otherwise bank
        a clean timing over an empty result. The tokens searched for are the
        invented vocabulary `workspace_seed` writes, so a hit cannot be
        coincidence and a miss cannot be explained away.
        """
        if not outcome.ok:
            return None
        if token.lower() in (outcome.stdout + outcome.stderr).lower():
            return self.record(
                name,
                status=STATUS_PASSED,
                detail='the output contains the required synthetic marker',
                data=outcome.receipt_evidence(),
            )
        return self.record(
            name,
            status=STATUS_FAILED,
            detail=f'{why}; {outcome.failure_summary()}',
            data=outcome.receipt_evidence(),
        )

    def measure(
        self,
        name: str,
        *,
        args: tuple[str, ...],
        repeats: int,
        cost_class: str,
        notes: str = '',
    ) -> dict:
        """Time one command repeatedly and bank the distribution.

        A failed sample is not silently dropped: the row records how many of the
        attempted runs actually succeeded, so a distribution built from two
        lucky runs out of ten cannot read as a clean result. Any failure also
        records a step, because a distribution row carries a verdict about the
        numbers while a broken command is a fact about the product.
        """
        samples: list[float] = []
        failures = 0
        last: Outcome | None = None
        for _ in range(repeats):
            last = self.run(*args)
            if last.ok:
                samples.append(last.duration_ms)
            else:
                failures += 1
        threshold, source = APPROVED_THRESHOLDS_MS.get(
            name, (None, 'no approved limit; measurement is open')
        )
        row = self.receipt.measure(
            name=name,
            unit='ms',
            samples=samples,
            threshold=threshold,
            threshold_source=source,
            cost_class=cost_class,
            notes=notes,
            extra={
                'operation': args[0] if args else '',
                'argument_count': max(0, len(args) - 1),
                'argv_sha256': hashlib.sha256(
                    json.dumps(
                        args,
                        ensure_ascii=True,
                        separators=(',', ':'),
                    ).encode('ascii')
                ).hexdigest(),
                'attempted': repeats,
                'failed': failures,
                'last_failure_output_sha256': (
                    ''
                    if last is None or last.ok
                    else last.receipt_evidence()['output_sha256']
                ),
            },
        )
        if failures:
            # Every sample failing means the command does not work, which no
            # timing row can express: an unjudged distribution reads `open`,
            # which is indistinguishable from a clean measurement with no
            # approved limit.
            self.record(
                f'measurement:{name}',
                status=STATUS_FAILED if not samples else STATUS_DEGRADED,
                detail=(
                    f'{failures}/{repeats} samples failed; last output '
                    f'{row["extra"]["last_failure_output_sha256"]}'
                ),
            )
        return row


def directory_bytes(root: Path) -> int:
    """Total bytes under a directory, for disk-footprint measurement."""
    total = 0
    for path in root.rglob('*'):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def free_memory_mb() -> float | None:
    """Free physical memory, or ``None`` when it cannot be read.

    Recorded beside every measurement because Daecore's build path refuses to
    run when free memory is below its residency requirement — a refusal that is
    correct behavior but makes an unqualified timing meaningless.
    """
    try:
        import psutil  # noqa: PLC0415
    except ImportError:
        return None
    try:
        return round(psutil.virtual_memory().available / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        return None


def utc_stamp() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def workspace_seed(workspace: Path) -> None:
    """Write two synthetic documents with distinctive, assertable content.

    Invented vocabulary rather than realistic prose: a recall assertion has to
    be able to fail. Words that appear nowhere else on the machine mean a hit
    proves retrieval rather than coincidence, and no operator content is ever
    copied into a run.
    """
    docs = workspace / 'docs'
    docs.mkdir(parents=True, exist_ok=True)
    payloads = {
        'zarvintel-protocol.md': (
            '# Zarvintel Protocol\n\n'
            'The zarvintel handshake reconciles quorum drift between ledger\n'
            'replicas using a three-phase quiesce: fence, attest, and adopt.\n\n'
            '## Failure modes\n\n'
            'A torn attest leaves the replica in `qdrift-pending`, which the\n'
            'adopt phase must refuse rather than accept.\n'
        ),
        'marbeck-index.md': (
            '# Marbeck Index\n\n'
            'The marbeck coefficient measures retrieval spread across shard\n'
            'boundaries. Above 0.82 it signals shard imbalance.\n'
        ),
    }
    for name, body in payloads.items():
        (docs / name).write_text(body, encoding='utf-8')
    (workspace / 'AGENTS.md').write_text(
        '# Synthetic verification workspace\n', encoding='utf-8'
    )


__all__ = [
    'APPROVED_THRESHOLDS_MS',
    'Outcome',
    'Runner',
    'directory_bytes',
    'free_memory_mb',
    'utc_stamp',
    'workspace_seed',
]
