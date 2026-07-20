"""Instruments that exist so tests can observe behavior they cannot provoke.

Nothing here participates in normal operation. Each module is inert unless a
test explicitly arms it, and the arming surface is always a registered
``DAECORE_*`` environment variable so an unarmed process pays no configuration
cost and the doctor's env-var census stays quiet.

Modules:
  - :mod:`daecore.testing.crashpoints` — named boundaries where a drill can
    kill the process outright, simulating power loss inside a durability
    sequence.
"""
