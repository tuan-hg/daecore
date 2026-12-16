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
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from installation_verifier import equivalence, local_index, profiles, sandbox
from installation_verifier.managed_relay import ManagedRelay
from installation_verifier.receipt import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
    Receipt,
    Step,
)

_MCP_PROBE = Path(__file__).with_name("mcp_probe.py")
_ARTIFACT_ROLES = frozenset({'baseline', 'candidate'})
# The launcher probe's internal deadlines: the model-free recent-context read, and
# the release lane's real recall on a cold launcher with no model cache.
PROBE_TIMEOUT_SEC = 180.0
COLD_RECALL_PROBE_TIMEOUT_SEC = 900.0

# The daemon's HTTP surface and what each route must answer to a caller that
# presents no credential: 401 from the authentication gate, 400 from the public
# challenge route when the body carries no nonce, and 200 from the public
# health tier. `tests/server/test_transport_auth.py` pins this table to the
# routes the daemon's admin registration adds and to the streamable-HTTP
# content route enumerated over the verbs that transport answers (GET, POST,
# DELETE for session termination), so a new route or verb cannot ship
# unswept; the installed profiles prove the shipped artifact enforces it.
UNAUTHENTICATED_ROUTE_SWEEP: tuple[tuple[str, str, int], ...] = (
    ('GET', '/mcp', 401),
    ('POST', '/mcp', 401),
    ('DELETE', '/mcp', 401),
    ('POST', '/attach', 401),
    ('POST', '/attach/renew', 401),
    ('POST', '/attach/release', 401),
    ('POST', '/attach/ready', 401),
    ('POST', '/retrieval', 401),
    ('POST', '/admin/replace', 401),
    ('POST', '/admin/exit', 401),
    ('POST', '/admin/maintenance/quiesce', 401),
    ('POST', '/admin/maintenance/reopen', 401),
    ('POST', '/admin/maintenance/read-window', 401),
    ('POST', '/attach/challenge', 400),
    ('GET', '/health', 200),
)


def _artifact_step(name: str, role: str) -> str:
    if role not in _ARTIFACT_ROLES:
        raise ValueError(f'unknown installed artifact role: {role!r}')
    return f'{name}:{role}'


def json_object(outcome: Outcome) -> dict | None:
    """The object a command printed as JSON, never prose or a JSON scalar."""
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _last_json_line(stdout: str) -> dict[str, object] | None:
    """The probe protocol: one JSON object on the child's last stdout line."""
    try:
        candidate = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, TypeError, ValueError):
        return None
    return candidate if isinstance(candidate, dict) else None


@dataclass
class Outcome:
    """One child command's result, kept whole for the receipt."""

    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    accept: tuple[int, ...] = (0,)

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def accepted(self) -> bool:
        """Whether this exit code is the answer the drill asked for.

        Some verbs answer correctly with a non-zero class: a recovery
        preview reports DRIFT precisely because recovery is owed and it
        declined to apply it. Reading those as degraded blames the product
        for doing the right thing. Each drill states its own accepted codes,
        so widening one never widens another.
        """
        return self.returncode in self.accept

    def receipt_evidence(
        self,
        *,
        operation: str | None = None,
    ) -> dict[str, object]:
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
            'operation': operation if operation is not None else (
                arguments[0] if arguments else ''
            ),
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


def check(drive, name: str, holds: object, *, passed: str, failed: str, **evidence) -> bool:
    """Record one verdict with its sentence for each outcome; returns whether it held."""
    holds = bool(holds)
    drive.record(name, status=STATUS_PASSED if holds else STATUS_FAILED, detail=passed if holds else failed, **evidence)
    return holds


class Runner:
    """Drive one installed Daecore and record what it proved."""

    def __init__(
        self,
        box: sandbox.Sandbox,
        receipt: Receipt,
        *,
        allow_weak_encryption: bool = True,
        test_admission: dict[str, str] | None = None,
        managed_relay: ManagedRelay | None = None,
    ) -> None:
        self.box = box
        self._managed_relay = managed_relay
        self._relay_releases = {}
        self._source_config: Path | None = None
        self.receipt = receipt
        self.allow_weak_encryption = allow_weak_encryption
        self.macos_keychain = None
        self.linux_keyring: dict[str, str] | None = None
        self.failure_transcript_path: Path | None = None
        self.test_admission = dict(test_admission or {})
        # Seconds a new service may take to become ready in every child, set only by a run that overrides
        # the product's own budgets to tell a slow first start from a stuck one.
        self.start_budget: int | None = None
        self._dependency_constraint: Path | None = None
        # The ``UV_INDEX`` value every child uses once a profile opens a package index.
        self.package_index: str | None = None
        # Every child that did not exit zero, kept whole. The receipt records
        # a failure as a digest because it is meant to be publishable, which
        # leaves an operator holding proof that something broke and no way to
        # learn what. The transcript is the other half: a local file, written
        # only when there is a failure to explain, that the receipt names.
        self.failures: list[Outcome] = []
        # Files the product itself named as the explanation for a failure.
        # They live in the sandbox, which is removed at teardown, so the
        # transcript is the only chance to keep what they said.
        self.attachments: list[tuple[str, str]] = []

    def bind_releases(self, releases: list[tuple[Path, Path]], *, source_update: bool) -> None:
        """Bind both sides of a switch independently of the command the host saved."""
        from installation_verifier import payload_identity, relay_install

        for wheel, manifest in releases:
            identity = payload_identity.manifest_payload_identity(manifest)
            if not identity:
                raise ValueError('the release has no runtime identity')
            expected = None
            if json.loads(manifest.read_bytes())['manifest_version'] == 2:
                expected = relay_install.RelayWheel.from_bundle(wheel, manifest)
                if source_update and not self._relay_releases:
                    self._source_config = expected.build_settings(self.box.root / 'verified-relay')
            self._relay_releases[identity] = expected

    @property
    def managed_relay(self) -> ManagedRelay | None:
        if not self._relay_releases:
            return self._managed_relay
        from daecore.relay_support.runtime_selection import venv_base_python
        from installation_verifier import payload_identity

        active = self.active_runtime_python()
        identity = payload_identity.installed_payload_identity(active)
        if active is None or identity not in self._relay_releases:
            raise ValueError('the selected runtime is neither verified release')
        wheel = self._relay_releases[identity]
        if wheel is None:
            return None
        base = venv_base_python(active.parent.parent)
        private = sandbox.managed_python_root(self.box)
        if base is None or not base.resolve(strict=True).is_relative_to(private.resolve(strict=True)):
            raise ValueError('the selected interpreter is outside the private installation')
        return ManagedRelay.for_install(wheel, base)

    def open_package_index(self, wheels: list[Path]) -> None:
        """Serve these first-party wheels ahead of PyPI to every later child."""
        self.package_index = local_index.write_index(self.box.root / 'package-index', wheels)
        self.record(
            'package_index_ready', status=STATUS_PASSED,
            detail=f'{len(wheels)} first-party wheels on a local index ahead of PyPI',
            data={'wheels': sorted(wheel.name for wheel in wheels)},
        )

    def bind_dependency_wheels(self, wheels: list[Path], *, artifact_role: str = 'candidate') -> None:
        """Capture exact dependency bytes for one side of an installed update."""
        _artifact_step('dependencies', artifact_role)
        if not wheels:
            self._dependency_constraint = None
            return
        declarations = []
        names = set()
        for path in wheels:
            path = path.resolve(strict=True)
            if path.suffix != '.whl':
                raise ValueError(f'dependency is not a wheel: {path.name}')
            with ZipFile(path) as archive:
                members = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
                if len(members) != 1:
                    raise ValueError(f'dependency has ambiguous package metadata: {path.name}')
                metadata = BytesParser().parsebytes(archive.read(members[0]))
            name, version = metadata.get('Name', ''), metadata.get('Version', '')
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', name):
                raise ValueError(f'dependency has an invalid package name: {path.name}')
            name = re.sub(r'[-_.]+', '-', name).lower()
            pieces = path.name.split('-')
            if len(pieces) < 5 or re.sub(r'[-_.]+', '-', pieces[0]).lower() != name or pieces[1] != version:
                raise ValueError(f'dependency filename differs from its metadata: {path.name}')
            if name == 'daecore' or name in names:
                raise ValueError(f'duplicate or main-package dependency override: {name}')
            names.add(name)
            with path.open('rb') as handle:
                digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            declarations.append((path, name, version, digest))
        target = self.box.root / f'{artifact_role}-dependencies'
        target.mkdir()
        constraints, facts = [], []
        for path, name, version, digest in declarations:
            copied = target / path.name
            shutil.copyfile(path, copied)
            with copied.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
                    raise ValueError(f'dependency changed during capture: {path.name}')
            constraints.append(f'{name} @ {copied.as_uri()}#sha256={digest}')
            facts.append({'name': name, 'version': version, 'wheel': path.name, 'sha256': digest})
        constraint = target / 'constraints.txt'
        constraint.write_text('\n'.join(constraints) + '\n', encoding='utf-8')
        self.receipt.artifact(**{f'{artifact_role}_dependency_wheels': facts})
        self._dependency_constraint = constraint

    # -- child execution ---------------------------------------------------

    def _launch(
        self,
        command: tuple[str, ...],
        *,
        timeout: float,
        cwd: Path,
        crash_at: str | None = None,
        accept: tuple[int, ...] = (0,),
        environment: dict[str, str] | None = None,
        pin_dependencies: bool = True,
    ) -> Outcome:
        """Run one child to completion, converting a hang into an outcome.

        Every child in this module goes through here. A timeout that escaped as
        an exception would abort the run at whatever step it happened to reach,
        which is exactly the case the receipt's flush-after-every-step contract
        exists to keep legible.
        """
        started = time.perf_counter()
        env = self.child_environment(
            crash_at=crash_at, environment=environment,
            pin_dependencies=pin_dependencies,
        )
        try:
            done = subprocess.run(
                command,
                env=env,
                cwd=str(cwd),
                # An unattended command must never wait for an invisible prompt.
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout,
            )
            returncode, out, err = done.returncode, done.stdout, done.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = 124
            out, err = (value.decode('utf-8', errors='replace') if isinstance(value, bytes) else value or ''
                        for value in (exc.stdout, exc.stderr))
            err += f'\ntimed out after {timeout}s'
        outcome = Outcome(
            command=command,
            returncode=returncode,
            stdout=out,
            stderr=err,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            accept=accept,
        )
        if not outcome.accepted:
            self.retain_for_diagnosis(outcome)
        return outcome

    def child_environment(
        self, *, crash_at: str | None = None,
        environment: dict[str, str] | None = None, pin_dependencies: bool = True,
    ) -> dict[str, str]:
        """One isolation and admission policy for every verifier child."""
        env = sandbox.child_env(
            self.box,
            allow_weak_encryption=self.allow_weak_encryption,
        )
        if self.macos_keychain is not None:
            if self.allow_weak_encryption:
                raise RuntimeError('macOS keychain qualification cannot allow weak encryption')
            env['PYTHON_KEYRING_BACKEND'] = self.macos_keychain.child_backend()
        if self.linux_keyring is not None:
            if self.allow_weak_encryption:
                raise RuntimeError('Linux keyring qualification cannot allow weak encryption')
            env.update(self.linux_keyring)
        if pin_dependencies and self._dependency_constraint is not None:
            # File URLs preserve paths containing spaces in both installers.
            constraint = self._dependency_constraint.as_uri()
            env.update(PIP_CONSTRAINT=constraint, UV_CONSTRAINT=constraint)
        if crash_at is not None:
            # The installed package's own fault-injection seam. Killing the
            # child at a named boundary is the only way to observe an
            # interruption rather than the handler that runs when an exception
            # unwinds through the same code.
            env['DAECORE_CRASHPOINT'] = f'drill:{crash_at}'
        if self.package_index is not None:
            env['UV_INDEX'] = self.package_index
        if self.start_budget is not None:
            # The launcher's wait and the service's own wait for its listener; whole seconds, as the
            # service reads the second one as an integer on its restart path.
            env['DAECORE_LAUNCHER_SPAWN_BUDGET_SEC'] = env['DAECORE_SPAWN_TIMEOUT'] = str(self.start_budget)
        env.update(environment or {})
        env.pop('DAECORE_TEST_LAUNCH', None)
        if self.allow_weak_encryption or crash_at is not None:
            env.update(self.test_admission)
        return env

    @contextmanager
    def background_python(self, script: str, *, python: Path, stderr: Path):
        """Keep one isolated child alive; reap it even if its proof fails."""
        started = time.perf_counter()
        executable, environment = python, self.child_environment()
        if os.name == 'nt':
            # The supervisor may use source launch support; the child still
            # loads only its installed runtime. Own the interpreter, not the
            # Windows venv redirector that would leave it alive on terminate.
            from daecore.relay_support.runtime_selection import venv_base_python

            base = venv_base_python(python.parent.parent)
            if base is not None:
                executable = base
                environment['__PYVENV_LAUNCHER__'] = str(python)
            elif python.parent.name.casefold() == 'scripts':
                raise OSError('background interpreter has no verified venv base')
        command = (str(executable), '-c', script)
        with stderr.open('w+', encoding='utf-8') as errors:
            process = subprocess.Popen(
                command, env=environment,
                cwd=str(self.box.workspace), stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=errors,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                if process.returncode != 0:
                    errors.seek(0)
                    self.retain_for_diagnosis(Outcome(
                        command, process.returncode, '', errors.read(65536),
                        (time.perf_counter() - started) * 1000,
                    ))

    def run(
        self,
        *args: str,
        timeout: float = 900.0,
        crash_at: str | None = None,
        accept: tuple[int, ...] = (0,),
        pin_dependencies: bool = True,
        environment: dict[str, str] | None = None,
    ) -> Outcome:
        """Run one installed console command in the sandbox."""
        if args[:2] == ('update', '--source') and self._source_config:
            environment = {**(environment or {}), 'UV_CONFIG_FILE': str(self._source_config)}
        return self._launch(
            (str(self.box.daecore_exe), *args),
            timeout=timeout,
            cwd=self.box.workspace,
            crash_at=crash_at,
            accept=accept,
            environment=environment,
            pin_dependencies=pin_dependencies,
        )

    def probe_python(
        self,
        script: str,
        *,
        timeout: float = 120.0,
        python: Path | None = None,
    ) -> Outcome:
        """Run a content-free capability probe in one installed runtime."""
        return self._launch(
            (str(python or self.active_runtime_python() or self.box.venv_python), '-c', script),
            timeout=timeout,
            cwd=self.box.workspace,
        )

    def probe_mcp(
        self,
        *,
        first_call: str = "recent_context",
        query: str = "",
        timeout: float | None = None,
        spawn_timeout: int | None = None,
        server: tuple[str, ...] | None = None,
        server_env: dict[str, str] | None = None,
    ) -> tuple[Outcome, dict[str, object] | None]:
        """Exercise the installed launcher with one non-retried first call.

        The child runs under the candidate's own interpreter so the official
        MCP client version is the one resolved by the wheel installation.  The
        returned payload contains booleans and counts only; response content
        remains in the local child process and never enters the receipt.
        ``first_call`` names the one tool the probe calls first: the
        model-free recent-context read, or a real ``recall`` over ``query``.
        ``server`` and ``server_env`` launch the command a host is configured
        with instead of the ``daecore-mcp`` launcher; its environment goes
        over the sandbox's. ``spawn_timeout`` then sets how long the relay
        waits for a daemon to come up (``DAECORE_SPAWN_TIMEOUT``), as a host
        with a longer wait would. It is whole seconds: the daemon's own
        restart path reads the variable as an integer and fails on
        ``'1500.0'``.
        """
        if spawn_timeout is not None and type(spawn_timeout) is not int:
            raise TypeError('spawn_timeout is whole seconds')
        executable, *arguments = server or (str(self.box.mcp_exe),)
        # The probe imports its pinned transport from its own package, so the
        # sandbox copy keeps that package layout.
        package = self.box.root / 'probe' / 'installation_verifier'
        package.mkdir(parents=True, exist_ok=True)
        for name in (_MCP_PROBE.name, 'daemon_transport.py'):
            (package / name).write_bytes(_MCP_PROBE.with_name(name).read_bytes())
        probe = package / _MCP_PROBE.name
        command = [
            # The launcher's own environment holds no MCP client.
            str(self.active_runtime_python() or self.box.venv_python),
            str(probe),
            "--server",
            executable,
            # One token each, so an argument starting with a dash stays a value.
            *(f"--server-arg={argument}" for argument in arguments),
            "--cwd",
            str(self.box.workspace),
            "--first-call",
            first_call,
            "--query",
            query,
            "--daemon-port",
            str(self.box.port),
        ]
        for method, path, _expected in UNAUTHENTICATED_ROUTE_SWEEP:
            command += ["--route", f"{method}:{path}"]
        # A model-bearing first call on a cold, cache-free launcher absorbs
        # the daemon spawn and the embedder's residency before the recall
        # itself, so it gets the same allowance as the daemon-backed CLI
        # reads that follow it; the model-free recent-context read stays short.
        # The child's own deadline is the measured one; the subprocess cap
        # only catches a child that never prints its result.
        deadline = timeout or (
            COLD_RECALL_PROBE_TIMEOUT_SEC if first_call == "recall"
            else PROBE_TIMEOUT_SEC
        )
        command += ["--timeout", str(deadline)]
        environment = dict(server_env or {})
        if spawn_timeout is not None:
            environment['DAECORE_SPAWN_TIMEOUT'] = str(spawn_timeout)
        outcome = self._launch(
            tuple(command),
            timeout=deadline + 60.0,
            cwd=self.box.workspace,
            environment=environment or None,
        )
        return outcome, _last_json_line(outcome.stdout)

    def installed_transport_contract(self) -> dict[str, object] | None:
        """Read the installed relay's public health tier and refusal kind.

        The installed relay module owns both contracts, so the route sweep is
        judged against the artifact's own declaration rather than a verifier
        copy that could drift from it.
        """
        probe = (
            'import json; '
            'from daecore.relay import PUBLIC_HEALTH_FIELDS, UNAUTHENTICATED_KIND; '
            'print(json.dumps({"public_health_fields": sorted(PUBLIC_HEALTH_FIELDS), '
            '"unauthenticated_kind": UNAUTHENTICATED_KIND}))'
        )
        outcome = self._launch(
            (str(self.box.venv_python), '-c', probe),
            timeout=120.0,
            cwd=self.box.workspace,
        )
        if not outcome.ok:
            return None
        return _last_json_line(outcome.stdout)

    def probe_key_storage(self) -> tuple[Outcome, dict[str, object] | None]:
        """Read the provisioned backend without minting new key material."""
        probe = (
            'import json; '
            'from daecore.security.key_material import provider_status; '
            'status=provider_status(); '
            'print(json.dumps({"backend":status.provider.value '
            'if status.provider else None,'
            '"key_present":status.available}))'
        )
        outcome = self._launch(
            (str(self.active_runtime_python() or self.box.venv_python), '-c', probe),
            timeout=120.0,
            cwd=self.box.workspace,
        )
        return outcome, _last_json_line(outcome.stdout)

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
        if outcome.accepted:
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

    def install_exact_wheel(
        self, wheel: Path, installer_python: Path, *, artifact_role: str,
        python_request: str | None = None,
    ) -> Step:
        """Install the exact wheel into the sandbox's tool environment.

        A verifier-owned pipx rather than the operator's: pipx normally lives in
        the user site, and redirecting ``APPDATA`` — which the sandbox must do —
        moves the user-site root out from under it. Measured directly: with the
        operator's pipx and a redirected profile, the launcher fails with
        ``No module named 'pipx'`` before it can install anything.
        """
        python_args = ('--python', python_request) if python_request else ()
        command = (
            (str(installer_python), '-m', 'uv', '--no-config', 'tool', 'install', '--force',
             '--python', python_request or str(installer_python), str(wheel))
            if self.box.installer == 'uv' else
            (str(installer_python), '-m', 'pipx', 'install', '--force', *python_args,
             *(('--fetch-python=missing',) if python_request else ()), str(wheel))
        )
        outcome = self._launch(
            command,
            timeout=2400.0,
            cwd=self.box.root,
        )
        # Exit zero is not enough: an install that reports success without
        # laying down the console script leaves every later step running
        # against nothing.
        landed = outcome.ok and self.box.daecore_exe.exists()
        return self.record(
            _artifact_step('install_exact_wheel', artifact_role),
            status=STATUS_PASSED if landed else STATUS_FAILED,
            detail=(
                f'exact wheel installed through {self.box.installer} into an isolated home'
                if landed
                else outcome.failure_summary()
            ),
            duration_ms=outcome.duration_ms,
            data={'wheel': wheel.name, 'installer': self.box.installer},
        )

    def uninstall_package(self, installer_python: Path) -> Outcome:
        """Remove the installed package through the installer that installed it.

        This is the step product uninstall leaves to the user: a running
        interpreter cannot remove its own environment on Windows.
        """
        command = (
            (str(installer_python), '-m', 'uv', '--no-config', 'tool', 'uninstall', 'daecore')
            if self.box.installer == 'uv' else
            (str(installer_python), '-m', 'pipx', 'uninstall', 'daecore')
        )
        return self._launch(command, timeout=600.0, cwd=self.box.root)

    def prove_not_shadowed(
        self, *, artifact_role: str, python: Path | None = None,
        expected_python: str | None = None,
    ) -> Step:
        """The exact sandbox venv, not another installation, must import."""
        selected_python = Path(python or self.box.venv_python)
        try:
            report = (
                sandbox.interpreter_report(self.box)
                if python is None
                else sandbox.interpreter_report(self.box, python=selected_python)
            )
        except sandbox.SandboxError as exc:
            return self.record(
                _artifact_step('installed_import_root', artifact_role),
                status=STATUS_FAILED,
                detail=(
                    f'interpreter probe failed ({type(exc).__name__}); '
                    f'message_sha256={hashlib.sha256(str(exc).encode()).hexdigest()}'
                ),
            )
        root = str(report['package_root'])
        expected_venv = selected_python.parent.parent
        try:
            Path(root).resolve().relative_to(expected_venv.resolve())
            package_in_venv = True
        except ValueError:
            package_in_venv = False
        executable_matches = (
            Path(str(report.get('executable', ''))).resolve()
            == selected_python.resolve()
        )
        python_matches = (expected_python is None or
                          str(report.get('python_version', '')).startswith(expected_python + '.'))
        clean = sandbox.shadow_free(root) and package_in_venv and executable_matches and python_matches
        checkout_on_path = any(
            str(sandbox.repository_root()) in str(entry)
            for entry in report.get('sys_path', [])
        )
        return self.record(
            _artifact_step('installed_import_root', artifact_role),
            status=STATUS_PASSED if clean and not checkout_on_path else STATUS_FAILED,
            detail=(
                'daecore resolves inside the isolated tool environment'
                if clean and not checkout_on_path
                else 'daecore did not resolve from this exact sandbox venv'
            ),
            data={
                'version': report.get('version'),
                'python_version': report.get('python_version'),
                'requested_python_matches': python_matches,
                'package_root': root,
                'checkout_on_sys_path': checkout_on_path,
                'package_in_expected_venv': package_in_venv,
                'executable_matches': executable_matches,
            },
        )

    def verify_installed_distribution(
        self,
        *,
        artifact_role: str,
        expected_version: str,
        python: Path | None = None,
    ) -> list[Step]:
        """Run dependency validation and inventory the exact installed venv."""
        selected_python = Path(python or self.box.venv_python)
        # A runtime carries no pip; the uv it ships checks it, reading no uv
        # configuration that could replace installed metadata.
        dependency = self._launch(
            (
                str(selected_python.with_name('uv.exe' if os.name == 'nt' else 'uv')),
                'pip', 'check', '--no-config', '--python', str(selected_python),
            ),
            timeout=300.0,
            cwd=self.box.workspace,
            pin_dependencies=False,
        )
        steps = [self.step(
            _artifact_step('installed_dependency_check', artifact_role),
            dependency,
            proof='uv reports no broken installed requirements',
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
            (str(selected_python), '-c', probe),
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
            _artifact_step('installed_distribution_inventory', artifact_role),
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

    def prove_payload_equivalence(
        self,
        manifest: Path,
        *,
        artifact_role: str,
        python: Path | None = None,
        compare_source: bool = True,
        source_root: Path | None = None,
    ) -> list[Step]:
        """Source, wheel, source archive, and installed bytes are one payload."""
        steps: list[Step] = []
        if compare_source and source_root is None:
            raise ValueError('source_root is required when source comparison is enabled')
        source = (
            equivalence.source_payload(Path(source_root).resolve())
            if compare_source
            else {}
        )
        try:
            wheel_members = equivalence.manifest_payload(manifest, 'wheel')
            shared = equivalence.common_payload(manifest, wheel_members)
            sdist_members = equivalence.manifest_payload(manifest, 'sdist')
        except (KeyError, OSError, ValueError) as exc:
            steps.append(
                self.record(
                    _artifact_step('payload_equivalence_manifest', artifact_role),
                    status=STATUS_FAILED,
                    detail=f'custody manifest inventory unreadable: {exc}',
                )
            )
            return steps

        import relay_wheel

        comparisons = (
            (
                ('source', relay_wheel.platform_payload(source), 'source_vs_wheel', shared),
                ('source', source, 'source_vs_sdist', sdist_members),
            )
            if compare_source
            else (('wheel', shared, 'wheel_vs_sdist', relay_wheel.platform_payload(sdist_members)),)
        )
        for left_name, left, name, right in comparisons:
            comparison = equivalence.compare(left_name, left, name, right)
            steps.append(
                self.record(
                    _artifact_step(f'payload_equivalence:{name}', artifact_role),
                    status=(
                        STATUS_PASSED if comparison.identical else STATUS_FAILED
                    ),
                    detail=(
                        f'{len(left)} runtime members identical'
                        if comparison.identical
                        else 'runtime payload differs'
                    ),
                    data=comparison.as_dict(),
                )
            )

        try:
            site = equivalence.site_packages_of(Path(python or self.box.venv_python))
            installed = equivalence.installed_payload(site)
        except (FileNotFoundError, OSError) as exc:
            steps.append(
                self.record(
                    _artifact_step(
                        'payload_equivalence:wheel_vs_installed', artifact_role,
                    ),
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
                _artifact_step(
                    'payload_equivalence:wheel_vs_installed', artifact_role,
                ),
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

    def active_runtime_python(self) -> Path | None:
        """Read the managed-runtime target through the installed topology owner."""
        probe = (
            'import json; from daecore.daemon.runtime import current_target; '
            'p=current_target(); print(json.dumps({"target":str(p) if p else None}))'
        )
        outcome = self._launch(
            (str(self.box.venv_python), '-c', probe),
            timeout=120.0,
            cwd=self.box.workspace,
        )
        if not outcome.ok:
            return None
        try:
            target = json.loads(outcome.stdout.strip().splitlines()[-1]).get('target')
        except (AttributeError, IndexError, TypeError, ValueError):
            return None
        if not target:
            return None
        root = Path(str(target))
        if os.name == 'nt':
            python = root / 'Scripts' / 'python.exe'
        else:
            python = root / 'bin' / 'python'
        return python if python.is_file() else None

    # -- reads that establish completion ------------------------------------

    def store_provisioned(self) -> bool:
        return (self.box.home / 'projects').is_dir()

    def retain_for_diagnosis(self, outcome: Outcome) -> None:
        """Keep an acceptable exit whose content failed a stronger assertion.

        ``_launch`` retains unacceptable exit codes automatically. Some public
        commands correctly exit zero (or a drill-approved non-zero code) yet
        return the wrong state or malformed output. Those failures need the
        same local transcript, without duplicating outcomes already retained.
        """
        if outcome not in self.failures:
            self.failures.append(outcome)
        if self.failure_transcript_path is not None:
            self.write_failure_transcript(self.failure_transcript_path)

    def assert_names(
        self,
        name: str,
        outcome: Outcome,
        token: str,
        *,
        why: str,
        data: dict[str, object] | None = None,
    ) -> Step:
        """Require a command's own output to name what it was asked about.

        Exit zero says the command ran, not that it found anything. A recall
        against an index that never absorbed the workspace, or a listing that
        lost the record just written, both exit zero and would otherwise bank
        a clean timing over an empty result. The tokens searched for are the
        invented vocabulary `workspace_seed` writes, so a hit cannot be
        coincidence and a miss cannot be explained away.

        A command that did not run cannot answer the question either, and
        returning quietly there would drop the claim from the receipt
        entirely — leaving a reader to infer from an absent row that nobody
        asked. It is recorded as failed, which is what it is.
        """
        evidence = {**outcome.receipt_evidence(), **(data or {})}
        if not outcome.accepted:
            return self.record(
                name,
                status=STATUS_FAILED,
                detail=f'{why}; the command did not answer acceptably: '
                       f'{outcome.failure_summary()}',
                data=evidence,
            )
        if token.lower() in (outcome.stdout + outcome.stderr).lower():
            return self.record(
                name,
                status=STATUS_PASSED,
                detail='the output contains the required synthetic marker',
                data=evidence,
            )
        # Exited zero, so `_launch` kept nothing: an output that is wrong
        # rather than absent is exactly the case a reader needs to see.
        self.retain_for_diagnosis(outcome)
        return self.record(
            name,
            status=STATUS_FAILED,
            detail=f'{why}; {outcome.failure_summary()}',
            data=evidence,
        )

    def attach_diagnosis(self, label: str, source: Path) -> bool:
        """Keep a file the product named as the reason for a failure.

        Returns whether there was anything to keep. Unreadable is not an
        error here: the point is to preserve an explanation when one exists,
        not to invent a second failure when it does not.
        """
        try:
            text = source.read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            return False
        if not text:
            return False
        self.attachments.append((label, text))
        if self.failure_transcript_path is not None:
            self.write_failure_transcript(self.failure_transcript_path)
        return True

    def write_failure_transcript(self, path: Path) -> str | None:
        """Write every failing child's own words beside the receipt.

        Returns the digest of what was written, or ``None`` when the run had
        nothing to explain. The digest goes in the receipt so the transcript is
        bound to the run that produced it; the text stays out of the receipt,
        which has to remain publishable.
        """
        if not self.failures and not self.attachments:
            return None
        sections = []
        for label, text in self.attachments:
            sections.append(
                '\n'.join(('=' * 72, f'file    : {label}', '', text, ''))
            )
        for outcome in self.failures:
            sections.append(
                '\n'.join((
                    '=' * 72,
                    f'command : {" ".join(outcome.command)}',
                    f'exit    : {outcome.returncode}',
                    f'argv    : {outcome.receipt_evidence()["argv_sha256"]}',
                    '--- stdout ---',
                    outcome.stdout.rstrip(),
                    '--- stderr ---',
                    outcome.stderr.rstrip(),
                    '',
                ))
            )
        body = (
            'Failing children from one installed-runtime verification run.\n'
            'Local diagnosis only: this names sandbox and interpreter paths '
            'and is not the publishable receipt.\n\n'
        ) + '\n'.join(sections)
        encoded = body.encode('utf-8', errors='replace')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded)
        return hashlib.sha256(encoded).hexdigest()

    def measure(
        self,
        name: str,
        *,
        args: tuple[str, ...] | Callable[[int], tuple[str, ...]],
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
        last_failure = ''
        commands: list[tuple[str, ...]] = []
        for index in range(repeats):
            command = args(index) if callable(args) else args
            if not command or not all(isinstance(part, str) for part in command):
                raise ValueError("measurement command must be non-empty strings")
            commands.append(command)
            outcome = self.run(*command)
            if outcome.ok:
                samples.append(outcome.duration_ms)
            else:
                failures += 1
                last_failure = outcome.receipt_evidence()['output_sha256']
        threshold, source = profiles.measurement_limit(name)
        row = self.receipt.measure(
            name=name,
            unit='ms',
            samples=samples,
            threshold=threshold,
            threshold_source=source,
            cost_class=cost_class,
            notes=notes,
            extra={
                'operation': commands[0][0],
                'argument_count': max(0, len(commands[0]) - 1),
                'argv_sha256': hashlib.sha256(
                    json.dumps(
                        commands[0],
                        ensure_ascii=True,
                        separators=(',', ':'),
                    ).encode('ascii')
                ).hexdigest(),
                'attempted': repeats,
                'failed': failures,
                'last_failure_output_sha256': last_failure,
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
                    f'{failures}/{repeats} samples failed; last failed output '
                    f'{row["extra"]["last_failure_output_sha256"]}'
                ),
            )
        return row

    def measure_outcome(
        self,
        name: str,
        outcome: Outcome,
        *,
        valid: bool,
        cost_class: str,
        notes: str = '',
    ) -> dict:
        """Bank one already-observed call, including its correctness verdict."""
        threshold, source = profiles.measurement_limit(name)
        samples = [outcome.duration_ms] if outcome.ok and valid else []
        row = self.receipt.measure(
            name=name,
            unit='ms',
            samples=samples,
            threshold=threshold,
            threshold_source=source,
            cost_class=cost_class,
            notes=notes,
            extra={**outcome.receipt_evidence(), 'attempted': 1},
        )
        if not samples:
            self.record(
                f'measurement:{name}',
                status=STATUS_FAILED,
                detail='the observed call failed or did not pass its readback',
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
    except Exception:  # noqa: BLE001 - free memory is optional evidence; None reads unknown
        return None


def utc_stamp() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


# The query every recall measurement asks over the seeded workspace, so the
# cold relay recall and the warm CLI recall compare like with like.
SEEDED_RECALL_QUERY = 'zarvintel handshake quorum drift'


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
    'Outcome',
    'Runner',
    'directory_bytes',
    'free_memory_mb',
    'utc_stamp',
    'workspace_seed',
]
