"""Security primitives for at-rest encryption.

At-rest encryption is mandatory for generated memory and retrieval indexes.

Key custody lives in :mod:`daecore.security.key_material`; process-local lock
state lives in :mod:`daecore.security.lock_state`. Neither is imported here:
importing this package must not pull in a credential backend or a platform
sealing library as a side effect.
"""
