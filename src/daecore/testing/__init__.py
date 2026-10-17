"""Instruments that exist so tests can observe behavior they cannot provoke.

Test controls are inert in ordinary processes. An explicit test launch
holds a temporary OS lock and supplies its live owner identity to intended
children; setting an arming variable alone grants no test admission.

Modules:
  - :mod:`daecore.testing.launch` — activation and validation of a test lease,
    and the explicit command launcher.
  - :mod:`daecore.testing.crashpoints` — named boundaries where a drill can
    kill the process outright, simulating power loss inside a durability
    sequence.
"""
