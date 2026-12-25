"""What becomes of the memory once the rest of Daecore is gone: a purge deletes it, any other uninstall keeps it."""
from __future__ import annotations

from dataclasses import dataclass

from daecore import file_probe
from daecore.term import reason


@dataclass(frozen=True)
class _Stopped:
    """Where a purge stopped: its row, and the verdict of the whole removal."""

    label: str
    detail: str
    verdict: str


_PAYLOAD_STAYS = _Stopped(
    'Encrypted payload',
    'purge stopped before key deletion; key material was retained so any surviving encrypted data remains readable',
    'purge incomplete — encrypted payload could not be fully removed')
_HOME_STAYS = _Stopped(
    'Home cleanup',
    'memory payload and planned keys were removed, but non-content home residue remains; retry cleanup',
    'purge incomplete — non-content home residue remains')


def _keys_stay(outcomes: dict[str, str]) -> _Stopped:
    failed = sorted(label for label, state in outcomes.items() if state == 'failed')
    return _Stopped(
        'Key material',
        'encrypted payload is gone, but key residue remains' + (f': {", ".join(failed)}' if failed else '')
        + '; repair the provider and retry cleanup',
        'purge incomplete — key material remains after payload erasure')


class PurgedMemory:
    """Delete the encrypted payload first, its keys only once that is proved gone, then what held them.

    ``removal`` is the running removal, which owns the journal, the notices and the reports."""

    done, incomplete = 'uninstalled and purged', 'purge incomplete'

    def __init__(self, removal, plan) -> None:
        self._removal, self._keys, self._stores = removal, plan.frozen_key_plan, plan.frozen_store_targets
        self._home = plan.system_home
        self._stopped: _Stopped | None = None

    def apply(self) -> None:
        if self._removal.dry_run:
            self._preview()
        # Do not cross the key boundary until every payload absence is proved.
        elif not (self._removal.rest_is_gone() and self._remove_payload()):
            self._stopped = _PAYLOAD_STAYS
        else:
            self._stopped = self._remove_keys() or self._remove_custody()

    def problem(self) -> str | None:
        """Why the purge is incomplete. A linked physical store counts even when its logical link was removed."""
        if self._stopped is not None:
            return self._stopped.verdict
        if any(report.item.kind == 'purge-store-residue' for report in self._removal.system_reports):
            return 'purge incomplete — store residue survived; see the warning above'
        return None

    def report_problem(self) -> None:
        if self._stopped is not None:
            self._removal.notify('fail', self._stopped.label, detail=self._stopped.detail)

    def report_done(self) -> None:
        self._removal.notify('info', 'Memory deleted', detail='a later `daecore setup` starts fresh', persistent=True)

    def _preview(self) -> None:
        from daecore.setup.uninstall_home import (
            remove_bundle_custody,
            remove_bundle_payload,
            remove_home_root,
        )

        reports = self._removal.system_reports
        reports.extend(remove_bundle_payload(self._home, dry_run=True))
        reports.extend(remove_bundle_custody(self._home, dry_run=True))
        reports.append(remove_home_root(self._home, dry_run=True))

    def _remove_payload(self) -> bool:
        """Whether the encrypted payload is proved gone."""
        from daecore.setup.uninstall_home import remove_bundle_payload

        removal = self._removal
        if 'payload-removed' in removal.completed:
            return True
        removal.starting('Deleting your memory')
        reports = remove_bundle_payload(self._home, dry_run=False)
        removal.system_reports.extend(reports)
        if any(report.status == 'error' or report.item.kind == 'purge-store-residue' for report in reports):
            return False
        left = [*self._stores_left(), *self._ledger_left()]
        if left:
            removal.notify('fail', 'Encrypted payload', detail='still present: ' + ', '.join(left), error_stream=True)
            return False
        removal.complete_step('payload-removed')
        return True

    def _stores_left(self) -> list[str]:
        left = []
        for path in self._stores:
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                left.append(f'{path} ({reason(exc)})')
            else:
                left.append(str(path))
        return left

    def _ledger_left(self) -> list[str]:
        from daecore.memory.canonical.erasure_ledger import ERASURE_LEDGER_FILENAME

        ledger = [self._home / f'{ERASURE_LEDGER_FILENAME}{suffix}' for suffix in ('', '-wal', '-shm')]
        return [str(path) for path in ledger if file_probe.path_exists(path)]

    def _remove_keys(self) -> _Stopped | None:
        """What kept the approved keys from going, if anything did."""
        from daecore.security.key_material import execute_key_deletion

        if 'key-material-removed' in self._removal.completed:
            return None
        if self._keys is None or self._keys.refused:
            return _keys_stay({})
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        self._removal.starting('Deleting its encryption keys')
        with domain_authority_scope(
            internal_operation_type=INTERNAL_OPERATION_TYPES['key-material-management'],
            authority=Authority.KEY_MATERIAL,
            effect=Effect.DESTROY,
        ):
            deletion = execute_key_deletion(self._keys)
        if not deletion.complete:
            return _keys_stay(deletion.as_dict())
        self._removal.complete_step('key-material-removed')
        return None

    def _remove_custody(self) -> _Stopped | None:
        """What kept the key folder or the home from going, if anything did."""
        from daecore.setup.uninstall_home import remove_bundle_custody, remove_home_root

        removal = self._removal
        if 'custody-removed' not in removal.completed:
            reports = remove_bundle_custody(self._home, dry_run=False)
            removal.system_reports.extend(reports)
            if any(report.status == 'error' for report in reports):
                return _HOME_STAYS
            removal.complete_step('custody-removed')
        if 'home-removed' in removal.completed:
            return None
        report = remove_home_root(self._home, dry_run=False, keep_runtime=removal.leave_runtime)
        removal.system_reports.append(report)
        if report.status == 'error':
            return _HOME_STAYS
        # Left for the launcher, the home is not gone yet, so recovery must not count it as gone.
        if not removal.leave_runtime:
            removal.complete_step('home-removed')
        return None


class KeptMemory:
    """Leave the encrypted memory and its keys, with the note that lets a later setup find them."""

    done, incomplete = 'uninstalled', 'uninstall incomplete'

    def __init__(self, removal, plan) -> None:
        self._removal, self._plan = removal, plan
        self._unwritten: str | None = None

    def apply(self) -> None:
        from daecore.setup.uninstall_manifest import write_orphaned_manifest

        removal, plan = self._removal, self._plan
        if not removal.dry_run and 'manifest-written' in removal.completed:
            return
        written, detail = write_orphaned_manifest(
            plan.system_home,
            version=plan.frozen_manifest_version or 'unknown',
            record_count=plan.frozen_record_count,
            dry_run=removal.dry_run,
            created_at=plan.frozen_manifest_created_at,
        )
        if not written:
            self._unwritten = detail
        elif not removal.dry_run:
            removal.complete_step('manifest-written')

    def problem(self) -> str | None:
        return self.incomplete if self._unwritten is not None else None

    def report_problem(self) -> None:
        if self._unwritten is not None:
            self._removal.notify('warn', 'Memory bundle',
                                 detail=f'store preserved but manifest not written ({self._unwritten})')

    def report_done(self) -> None:
        self._removal.notify('info', 'Memory kept', persistent=True,
                             detail='a later `daecore setup` adopts it; other workspaces were de-registered')
