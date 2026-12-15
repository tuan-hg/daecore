"""The startup helper cannot pin a managed environment through a native import.

The relay must import ZERO ``daecore.*`` and ZERO venv-resident native
extension, or it silently re-locks a venv ``.pyd`` and defeats the Windows
update-sweep fix. The most important test here is a SUBPROCESS that imports ONLY
the relay module in a fresh interpreter and asserts no native extension under
the venv is loaded -- it MUST be a subprocess because the in-process pytest
runner already has ``daecore`` (and its native backend) imported, which would
mask a regression.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests.relay._support import RELAY_FILE
from tests.relay._support import load_relay as _load_relay

# --------------------------------------------------------------------------- #
# THE critical test: native-free subprocess assertion.
# --------------------------------------------------------------------------- #

# Stdlib .pyd/.so/.dll live under the interpreter's own DLLs / lib dir, NOT the
# venv site-packages; only a SITE-PACKAGES native module is venv-lockable. The
# guard walks ALL loaded native extensions and flags any under site-packages,
# rather than a hardcoded name list (sqlcipher3/onnxruntime) -- that
# list would FALSE-PASS an `mcp` import, which pulls pydantic_core/rpds/
# watchfiles .pyds. It is the trap, not the safety net.
_NATIVE_PROBE = r"""
import importlib.util, sys

spec = importlib.util.spec_from_file_location("relay_probe", r"%s")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

offenders = []
daecore_mods = []
for name, m in list(sys.modules.items()):
    if name == "daecore" or name.startswith("daecore."):
        # the probe module itself was loaded under a non-daecore name, so any
        # real `daecore.*` key means the relay imported the package.
        daecore_mods.append(name)
    f = getattr(m, "__file__", None)
    if not f:
        continue
    low = f.lower()
    if low.endswith((".pyd", ".so", ".dll")) and "site-packages" in low.replace("\\", "/"):
        offenders.append((name, f))

print("DAECORE_MODS=" + ",".join(sorted(daecore_mods)))
print("NATIVE_OFFENDERS=" + ",".join(sorted(n for n, _ in offenders)))
"""


def test_relay_imports_no_native_extension_subprocess():
    """A fresh interpreter importing ONLY the relay loads no venv-resident
    native extension and no ``daecore.*`` module."""
    code = _NATIVE_PROBE % str(RELAY_FILE)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"probe failed: {proc.stderr}"
    out = proc.stdout
    daecore_line = next(line for line in out.splitlines() if line.startswith("DAECORE_MODS="))
    native_line = next(line for line in out.splitlines() if line.startswith("NATIVE_OFFENDERS="))
    daecore_mods = daecore_line.split("=", 1)[1].strip()
    native = native_line.split("=", 1)[1].strip()
    assert daecore_mods == "", f"relay imported daecore modules: {daecore_mods}"
    assert native == "", f"relay loaded venv-native extensions: {native}"


def test_relay_module_source_has_no_daecore_or_thirdparty_import():
    """Static guard: NO actual import statement (anywhere -- module or function
    scope) targets ``daecore`` or a known native-bearing third party.

    Parses the AST so prose mentioning ``from daecore`` in the module docstring
    (which deliberately warns against adding such an import) is not a false hit.
    """
    import ast

    forbidden_roots = {
        "daecore",
        "mcp",
        "anyio",
        "pydantic",
        "pydantic_core",
        "rpds",
        "watchfiles",
        "daecore_core",
        "onnxruntime",
    }
    tree = ast.parse(RELAY_FILE.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_roots:
                    offenders.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in forbidden_roots:
                offenders.append(f"from {node.module} import ...")
    assert not offenders, f"relay imports forbidden native-bearing modules: {offenders}"


def test_relay_disabled_never_spawns(monkeypatch, tmp_path):
    relay = _load_relay()
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setattr(relay, "_native_lifecycle_spawn_refusal", lambda: None)
    monkeypatch.setattr(relay, "_native_uninstall_spawn_refusal", lambda: None)
    monkeypatch.setattr(
        relay,
        "_daecore_serve_commands",
        lambda _selection: pytest.fail("disabled relay must not resolve a spawn command"),
    )

    assert relay.maybe_spawn_daemon("127.0.0.1", 7424, 0.1) is False
