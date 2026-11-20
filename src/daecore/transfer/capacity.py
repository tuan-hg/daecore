"""Estimate the additional disk space at each phase of adding an export file."""
from __future__ import annotations

from pathlib import Path

from daecore import disk_capacity, term
from daecore.transfer.contracts import DISK_SAFETY_MARGIN_BYTES, TransferRefusal
from daecore.transfer.members import REPAIR_DOCTOR


def import_space_phases(config, home, manifest, master_key, *, citation_bytes=0, staged=False):
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.storage.index.lexical import PAGE_BYTES
    from daecore.storage.index.model_policy import infer_embed_dim

    creation, retained, store_undo, scratch = CanonicalCheckpointEngine(home, master_key).pre_mutation_space()
    index = Path(config.index_path).parent
    payload = manifest.total_bytes
    records = manifest.counts['records']
    facts = records + manifest.counts['events'] + manifest.counts['corrections']

    # The authenticated job persists through publication. Count its rows once per
    # phase. The staging transaction may temporarily hold the same pages in WAL.
    from daecore.transfer.contracts import canonical_json

    descriptor_bytes = sum(len(canonical_json(p.export_fields())) for p in manifest.projects)
    job = 0 if staged else payload + facts * 128 + descriptor_bytes
    canonical = 2 * payload + 4096 * facts + descriptor_bytes + 4096 * len(manifest.projects)
    # One float32 vector per current arrival. Allow a lexical page per memory
    # for changed search pages, in addition to row, link and catalog growth.
    search = payload + records * (4 * infer_embed_dim(config.embedder_model) + PAGE_BYTES)
    # Before-images encode binary pages in hex. The working row journal and its
    # immutable image coexist at seal; shared payload acquisitions stay on the index volume.
    search += citation_bytes
    row_image = 2 * search
    # The catalog can acquire an object and its membership for text, vector
    # and lexical pages, plus a text atom. Reserve 256 bytes per ownership
    # row (operation, root, kind, digest and B-tree overhead), including WAL.
    catalog_journal = 256 * (7 * records + 2 * ((payload + PAGE_BYTES - 1) // PAGE_BYTES))
    return (
        ((home, 2 * job),),
        ((home, job + creation),),
        ((home, job), (scratch, max(1 << 20, 2 * retained))),
        ((home, job + retained + 2 * canonical + 2 * row_image),
         (index, 2 * (search + catalog_journal))),
        ((home, job + retained + canonical + row_image + store_undo),
         (index, 2 * (search + catalog_journal))),
    )


def space_detail(volume: disk_capacity.VolumeCapacity) -> str:
    return (f'needs {term.format_bytes(volume.required_bytes)} on {volume.path} '
            f'({term.format_bytes(volume.free_bytes)} free)')


def check_import_space(config, home, manifest, master_key, *, collect=True, **work):
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.backup.checkpoint.contracts import CheckpointError

    def inspect():
        try:
            first, *rest = import_space_phases(config, home, manifest, master_key, **work)
        except (OSError, CheckpointError) as exc:
            raise TransferRefusal(
                'destination_not_ready',
                f'this device’s rollback storage cannot be measured ({term.error_kind(exc)})',
                repair=REPAIR_DOCTOR,
            ) from exc
        return disk_capacity.assess_capacity(first, other_phases=rest, margin_bytes=DISK_SAFETY_MARGIN_BYTES)

    assessment = (prepare_capacity(home, inspect=inspect, fits=lambda plan: plan.sufficient,
                                   index_path=Path(config.index_path)).after if collect else inspect())
    capacity = assessment.shortfall
    if capacity is not None:
        raise TransferRefusal(
            'insufficient_space',
            f'the import {space_detail(capacity)}',
        )
    if not assessment.sufficient:
        error = assessment.error
        raise TransferRefusal(
            'destination_not_ready',
            (f'free space on this device cannot be measured at {error.path} ({term.error_kind(error.cause)})'
             if error is not None else 'the space needed to add these memories on this device could not be determined'),
            repair=REPAIR_DOCTOR,
        ) from (error.cause if error is not None else None)
    return assessment.volumes
