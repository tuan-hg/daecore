"""Fail-fast scan for bare-function-reference statements in ui-source/.

A bare `cancelPending;` or `obj.method;` parses as a valid no-op, so
typecheck and `recommended` lint can pass while the function never
actually runs. This script is a focused gate against the parens-strip
corruption pattern: any line that's just an identifier-or-member-chain
followed by `;` (no call parens, no operator, no assignment) is a
candidate. Known no-op shapes (control-flow keywords, all-uppercase
constants used for `void`-style references) are filtered.

Exit 0 = clean. Exit 1 = at least one suspicious site; CI should block.
Use this in pre-commit / pre-push gates alongside `pnpm typecheck`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

UI_SOURCE = Path(__file__).resolve().parents[1] / "src" / "daecore" / "ui-source"

# Identifier-or-chain followed by `;` at end of line.
PATTERN = re.compile(r"^(\s+)([a-zA-Z_]\w*(?:\??\.\w+)*)\??\s*;\s*$")

# `name;` shapes that are legitimate no-ops, not corruption.
ALLOW_IDENTIFIERS = frozenset({
    "break", "continue", "return", "throw", "undefined", "null",
})


def main() -> int:
    if not UI_SOURCE.exists():
        print(f"ui-source not found at {UI_SOURCE}", file=sys.stderr)
        return 2

    sites: list[tuple[Path, int, str]] = []
    for path in sorted(
        list(UI_SOURCE.rglob("*.ts")) + list(UI_SOURCE.rglob("*.tsx"))
    ):
        rel_str = str(path)
        if "node_modules" in rel_str or "dist" in rel_str:
            continue
        with path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                m = PATTERN.match(line.rstrip("\n"))
                if not m:
                    continue
                expr = m.group(2)
                if expr in ALLOW_IDENTIFIERS or expr.isupper():
                    continue
                sites.append((path, i, line.rstrip()))

    if not sites:
        print("OK: no bare-call statements detected.")
        return 0

    print(f"FAIL: {len(sites)} bare-call statement(s) detected.\n", file=sys.stderr)
    print(
        "Each line below evaluates the identifier as a no-op expression "
        "but probably wants `()` for an actual function call:\n",
        file=sys.stderr,
    )
    for path, lineno, line in sites:
        rel = path.relative_to(UI_SOURCE)
        print(f"  ui-source/{rel}:{lineno}  {line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
