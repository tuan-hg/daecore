"""Console-script entry points shipped inside the package.

`mcp_launcher.py` is the `daecore-mcp` entry: an adapter that keeps the
lifecycle and update refusals, routing, the in-process debug mode, and
continuity telemetry, drives daemon trust, replacement, and spawn through
`daecore.daemon.trust`, `daecore.daemon.replacement` and
`daecore.daemon.spawning`, and then hands stdio to the shared relay
pump in `daecore.relay_support.transport`. It lives inside the package so `importlib.resources`
finds it from an installed wheel as well as a source checkout.
"""
