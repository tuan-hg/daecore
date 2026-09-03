"""Console-script entry points shipped inside the package.

`mcp_launcher.py` is the `daecore-mcp` entry: it keeps the launcher's
pre-attach discipline (trust checks, replacement, spawn lock, control API,
the in-process debug mode) and then hands stdio to the shared relay pump in
`daecore.relay`. It lives inside the package so `importlib.resources` finds it
from an installed wheel as well as a source checkout.
"""
