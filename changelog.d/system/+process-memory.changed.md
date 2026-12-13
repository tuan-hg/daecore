Daecore status counts each process once and labels incomplete RAM totals.
For scripts, `daecore status --json` now uses schema 28 and reports the
combined reading in `daemon.process_memory.total`.
