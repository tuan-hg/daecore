from __future__ import annotations

import ast
from pathlib import Path


def test_assurance_monitor_name_has_one_source_authority() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "daecore"
        / "cli"
        / "commands"
        / "daemon"
        / "services.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assignments = {
        target.id: statement.value.value
        for statement in tree.body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }

    assert assignments["ASSURANCE_MONITOR_UNIT"] == "assurance-monitor"
    assert values.count("assurance-monitor") == 1
