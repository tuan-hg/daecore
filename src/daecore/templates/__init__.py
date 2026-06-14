"""Package marker for the shipped zero-config `default.toml`.

`default.toml` is the fallback `config.load_config()` returns when no user
`daecore.toml` exists (read by filesystem path in
`config/loader.py::_load_default_from_package`). It ships in the wheel via
Hatchling's default file inclusion under `packages = ["src/daecore"]`.

The former named-template / starter / golden-set scaffolding lived here; it
was removed with the `daecore init` onboarding surface. Source autodetection
now lives in `daecore.auto_init`.
"""
from __future__ import annotations
