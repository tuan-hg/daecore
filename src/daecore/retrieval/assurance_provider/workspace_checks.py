"""The Workspace files and Workspace folders checks: what the served index could not take from disk."""
from __future__ import annotations

from contextlib import closing
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import CampaignEstimate, digest_identity, sqlite_subject_identity
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult, digest_evidence
from daecore.file_status import warning_parameters
from daecore.retrieval.assurance import FILE_CHECK, FOLDER_CHECK
from daecore.retrieval.assurance_provider.inspection import capture_served
from daecore.retrieval.workspace_resolution import serving_workspace_ids
from daecore.time_utils import utc_now

_Judgment = tuple[ObservationVerdict, str, dict[str, int]]


class WorkspaceLedgerProvider:
    """Observe one content-free file or folder finding on the served generation."""

    provider_version = '2'

    def __init__(self, stem, config, master_key, *, clock=utc_now):
        if stem not in (FILE_CHECK, FOLDER_CHECK):
            raise ValueError('unknown workspace ledger check')
        self.provider_id = f'{stem}.provider'
        self._files = stem == FILE_CHECK
        self._config = config
        self._master_key = master_key
        self._clock = clock

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        """The ledger belongs to the served index; these checks never inspect its payload catalog."""
        snapshot, selected = capture_served(self._config.index_path)
        index = None if snapshot is None else sqlite_subject_identity(snapshot.path)
        identity = dict(health=health.health_id, **selected, index=index, workspaces=serving_workspace_ids())
        return CampaignEstimate(identity_digest=digest_identity(identity), work_units=1, work_unit='checks')

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError('workspace ledger provider received the wrong health contract')
        at = self._clock()
        verdict, reason, counts = self._judge(at)
        return ProviderResult(verdict, digest_evidence(self.provider_id, verdict, reason, counts),
                              counts=counts, reason_code=reason, observed_at=at)

    def _judge(self, at) -> _Judgment:
        """An index that cannot be read is the Index integrity check's to explain, so this one only says so."""
        from daecore.retrieval.damaged_index import blames_the_file
        from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
        from daecore.storage.index.errors import SchemaMismatchError

        not_checked = ObservationVerdict.WARN, 'index_not_checked', {}
        snapshot, _selected = capture_served(self._config.index_path)
        if snapshot is None:
            return not_checked
        if not file_probe.path_is_file(snapshot.path):
            return ObservationVerdict.NOT_APPLICABLE, 'retrieval_not_initialized', {}
        try:
            return self._judge_ledger(snapshot.path, at)
        except SchemaMismatchError:
            return not_checked
        except (EncryptedDbUnavailable, *DB_ERRORS) as exc:
            if not blames_the_file(self._config, exc):
                raise
            return not_checked

    def _judge_ledger(self, index, at) -> _Judgment:
        from daecore.security.key_material import derive_index_key
        from daecore.storage.index import connections

        with closing(connections.open_db_readonly(
                index, encryption_key=derive_index_key(self._master_key), allow_wal=True, metadata_only=True,
                require_current_schema=True)) as conn:
            return (_judge_files if self._files else _judge_folders)(conn, at)


def _judge_files(conn: Any, at) -> _Judgment:
    from daecore.document_extraction.binding import paused_reader_suffixes
    from daecore.storage.index import file_ledger

    counts = file_ledger.file_warning_counts(
        conn, serving_workspace_ids(), **warning_parameters(at, paused_suffixes=paused_reader_suffixes()))
    if any(counts.values()):
        return ObservationVerdict.WARN, 'workspace_files_need_attention', counts
    return ObservationVerdict.PASS, 'workspace_files_current', counts


def _judge_folders(conn: Any, at) -> _Judgment:
    from daecore.storage.index import file_ledger

    overdue_before = warning_parameters(at, paused_suffixes=())['overdue_before']
    folders = file_ledger.folder_decisions(conn, serving_workspace_ids(), overdue_before=overdue_before)
    overdue = sum(item['needs_attention'] for item in folders)
    counts = dict(unlisted_folders=len(folders), overdue_folders=overdue)
    if overdue:
        return ObservationVerdict.WARN, 'workspace_folders_overdue', counts
    return ObservationVerdict.PASS, 'workspace_folders_unlisted' if folders else 'workspace_folders_listed', counts


__all__ = ["FILE_CHECK", "FOLDER_CHECK", "WorkspaceLedgerProvider"]
