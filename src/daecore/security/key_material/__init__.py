"""The one authority over this home's key material. Callers use this module and never a provider adapter.

One provider per home: the first start tries the platform's providers in order and records the one that works.
Later starts ask only that one, because another provider's key would not open this home's files.

Never a new key over existing data: a home with a provider record or encrypted files only resolves its key.
A second key would leave those files unreadable for good.
"""
from __future__ import annotations

from daecore.security.key_material._artifacts import (
    encrypted_artifacts_present,
    encrypted_artifacts_present_for_config,
    owns_keystore_dir,
)
from daecore.security.key_material._bootstrap import bootstrap_master
from daecore.security.key_material._deletion import (
    KeyDeletionOutcome,
    KeyDeletionPlan,
    KeyDeletionTarget,
    credential_backend_available,
    execute_key_deletion,
    plan_key_deletion,
    revalidate_key_deletion_plan,
)
from daecore.security.key_material._derivation import (
    derive_checkpoint_key,
    derive_erasure_fingerprint_key,
    derive_erasure_ledger_key,
    derive_index_key,
    derive_memory_key,
    derive_meta_key,
    derive_project_key,
    derive_telemetry_key,
    derive_transfer_key,
)
from daecore.security.key_material._errors import (
    KeyMaterialBusyError,
    KeyMaterialUnavailableError,
)
from daecore.security.key_material._proof import validate_master
from daecore.security.key_material._records import (
    HomeIdentityError,
    ProviderRecordError,
    home_id_path,
    keystore_dir,
    provider_record_path,
)
from daecore.security.key_material._records import load_home_id as home_identity
from daecore.security.key_material._registry import ProviderId
from daecore.security.key_material._resolution import (
    MASTER_KEY_BYTES,
    MasterKey,
    ProviderStatus,
    development_key_enabled,
    provider_status,
    recovery_master_candidates,
    resolve_master,
)

__all__ = [
    'derive_checkpoint_key',
    'MASTER_KEY_BYTES',
    'HomeIdentityError',
    'KeyDeletionOutcome',
    'KeyDeletionPlan',
    'KeyDeletionTarget',
    'KeyMaterialBusyError',
    'KeyMaterialUnavailableError',
    'MasterKey',
    'ProviderId',
    'ProviderRecordError',
    'ProviderStatus',
    'bootstrap_master',
    'credential_backend_available',
    'development_key_enabled',
    'derive_erasure_fingerprint_key',
    'derive_erasure_ledger_key',
    'derive_index_key',
    'derive_memory_key',
    'derive_meta_key',
    'derive_project_key',
    'derive_telemetry_key',
    'derive_transfer_key',
    'encrypted_artifacts_present',
    'encrypted_artifacts_present_for_config',
    'execute_key_deletion',
    'home_id_path',
    'home_identity',
    'keystore_dir',
    'owns_keystore_dir',
    'plan_key_deletion',
    'provider_record_path',
    'provider_status',
    'revalidate_key_deletion_plan',
    'recovery_master_candidates',
    'resolve_master',
    'validate_master',
]
