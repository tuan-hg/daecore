"""Doctor remediation primitives.

`daecore doctor` itself lives in `daecore.cli`; this subpackage owns the
classification table that decides how each finding may be auto-fixed,
prompted, or punted to a human.  Kept separate so the SafetyTier surface
is unit-testable without spinning up argparse or the full check stack.
"""
