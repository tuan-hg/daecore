"""Failures shared by manifest decoding and authorized maintenance changes."""


class MaintenanceManifestError(RuntimeError):
    """Base maintenance-operation manifest failure."""


class MaintenanceManifestIntegrityError(MaintenanceManifestError):
    """Persisted maintenance-operation metadata is unreadable or invalid."""


class MaintenanceManifestConflictError(MaintenanceManifestError):
    """Requested maintenance operation conflicts with durable authority."""
