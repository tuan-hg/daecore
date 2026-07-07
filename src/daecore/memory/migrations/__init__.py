"""One-shot store migrations and backfills.

Operator-invoked scripts (CLI verbs and doctor remediations import them as
submodules); nothing here runs on the hot read/write path. Each module is a
self-contained migration: schema-version moves, content re-keying/restamps,
and event-history backfills.
"""
