"""Installation-wide source consistency.

The package initializer stays dependency-free because memory and MCP paths
import individual sync domain modules. User-interface adapters import those
modules explicitly from :mod:`daecore.cli`.
"""
