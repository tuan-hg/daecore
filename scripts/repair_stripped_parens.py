"""One-shot mechanical repair for stripped empty-parens corruption.

Some prior tooling pass through `tools/daecore/ui/console/`
deleted empty-parens `()` from arrow-function type annotations,
`useCallback`/`useEffect`/`useMemo` callsites, zero-arg method calls,
and component-function declarations — leaving the source with patterns
like `useCallback( =>` and `: => void` that don't parse as TypeScript.

This applies a fixed list of safe regex substitutions, scoped via CLI
arg to a target directory. Substitutions are intentionally narrow so a
broader stripped-paren site doesn't get a wrong `()` injected; the
remaining ambiguous sites surface as `tsc` errors and are repaired by
hand.

Usage:
    python scripts/repair_stripped_parens.py ui/console/src/components/console
    python scripts/repair_stripped_parens.py ui/console/src/components/console --dry-run
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# (name, pattern, replacement). Patterns are anchored where possible
# to avoid false positives in surrounding contexts.
SUBSTITUTIONS: list[tuple[str, str, str]] = [
    # Comprehensive zero-arg arrow inside any function call: `foo( =>`
    # was corrupted from `foo(() =>`. The pattern `( =>` (open paren +
    # whitespace + arrow) has no valid TS interpretation, so this is
    # safe to rewrite globally. Subsumes the per-hook rules below but
    # those stay for redundancy + readability of the audit log.
    (
        "any_zero_arg_arrow_in_call",
        r"\(\s+=>",
        "(() =>",
    ),
    # Same shape mid-arglist: `wireEnd(a, b, => x, c)`. Safe because
    # `, =>` has no valid TS interpretation either — every legitimate
    # arrow function inside an arg list either has `()` or has a named
    # parameter (which prevents the strip).
    (
        "any_zero_arg_arrow_mid_args",
        r",\s+=>",
        ", () =>",
    ),
    # `: =>` covers both type annotations (`cancel: () => void`) AND
    # object-literal arrow values (`getAlpha: () => simRef.alpha()`).
    # Both corrupt to `: =>`; neither has any valid TS interpretation
    # without parens, so the rewrite is safe in both contexts and
    # supersedes the more specific type_arrow_* rules above.
    (
        "any_arrow_after_colon",
        r":\s+=>\s+",
        ": () => ",
    ),
    # `useCallback(: string[] | null => {` — empty parens stripped
    # immediately before a return-type annotation. The original was
    # `useCallback((): string[] | null => {`. Pattern: open-paren
    # directly followed by a colon (no params name between them) is
    # only valid as `((): ReturnType => ...)` form, so safe to inject.
    (
        "arrow_with_return_type_no_params",
        r"\(:\s+([^)=]+?)\s+=>\s+",
        r"((): \1 => ",
    ),
    # `as => {` and `as => (` — type cast where the right side is a
    # zero-arg arrow function type. Single-cast (`as => Type`) and
    # double-cast (`as unknown as => Type`) both have the literal
    # `as => ` pattern.
    (
        "as_arrow_type",
        r"\bas\s+=>\s+",
        "as () => ",
    ),
    # Getter syntax: `get propName {` is missing the empty parameter
    # list. (Setters take one named parameter; if that name was also
    # stripped, the cleanup is more invasive — leave for hand-fix.)
    (
        "getter_no_parens",
        r"\bget\s+(\w+)\s*\{",
        r"get \1() {",
    ),
    # Common zero-arg method calls beyond the Console-specific list
    # above. Each is a method on a known type that takes no arguments;
    # bare `.clone;` etc. are missed function calls.
    #
    # IMPORTANT: do NOT include identifiers that exist as PROPERTIES on
    # common types (length, size, name, etc.) — they look identical at
    # statement position to method calls and the regex can't tell them
    # apart from for-loop separators (`i < arr.length; i++`).
    (
        "common_zero_arg_method_call",
        r"\.(clone|now|pause|play|focus|blur|click|cancel|"
        r"toString|toLowerCase|toUpperCase|trim|trimStart|trimEnd|"
        r"valueOf|toJSON|toISOString|reverse|"
        r"normalize|preventDefault|stopPropagation|"
        r"stopImmediatePropagation|getBoundingClientRect|"
        r"getWorldDirection|getWorldPosition|getWorldQuaternion|"
        r"abort|disconnect|destroy)\s*;",
        r".\1();",
    ),
    # `await fnName;` was `await fnName();`. Bare function reference
    # awaited is a no-op (or worse — Promise wrap of the function value).
    # Anchored on `await` keyword so `await somePromise;` (legitimate
    # awaitable variable) is still allowed when it doesn't end the
    # statement immediately — but this version DOES catch that legitimate
    # case. The codebase has zero `await variable;` cases that ARE valid;
    # all 5 occurrences traced to corrupted function calls.
    (
        "bare_await_call",
        r"\bawait\s+(\w+)\s*;",
        r"await \1();",
    ),
    # React Query option-factories: `useQuery(queries.health)` was
    # `useQuery(queries.health())`. The `queries` export is a record of
    # zero-arg factory functions returning options objects, so passing
    # the function reference (instead of calling it) trips
    # TS2769 "No overload matches" + cascading TS2339 on `.data.X`.
    (
        "useQuery_factory_call",
        r"\b(useQuery|useMutation|useSuspenseQuery)\(queries\.(\w+)\)",
        r"\1(queries.\2())",
    ),
    # `[...obj.keys]` / `.entries` / `.values` — spread of a Map/Set
    # iterator method without calling it spreads the function itself.
    # The corruption mirror of for_of_iterator_call.
    (
        "spread_iterator_call",
        r"(\.\.\.\w+(?:\.\w+)*)\.(keys|values|entries)\b(?!\()",
        r"\1.\2()",
    ),
    # Globally-namespaced zero-arg getters used in arithmetic /
    # comparison contexts: `performance.now - x`, `Math.random * y`,
    # `Date.now`. These are pure-function getters that always must be
    # called, never used as references.
    (
        "global_getter_no_parens",
        r"\b(performance\.now|Math\.random|Date\.now)\b(?!\()",
        r"\1()",
    ),
    # `async => {` was `async () => {`. TS parses `async` as a parameter
    # name when written this way and emits both TS6133 ("'async' unused")
    # and TS1308 ("await outside async") for the body.
    (
        "async_arrow_no_parens",
        r"\basync\s+=>\s+",
        "async () => ",
    ),
    # Hook assignment: `const navigate = useNavigate;` was meant as
    # `= useNavigate()`. The bare-hook-statement rule above only matches
    # statement-position hooks; this one catches the assigned form.
    (
        "hook_assignment_no_parens",
        r"=\s*(use[A-Z]\w*);",
        r"= \1();",
    ),
    # Method-chain corruption: `obj.toLowerCase.includes(...)` was
    # meant as `obj.toLowerCase().includes(...)`. The leading method
    # was called as a getter when the codebase wanted its return value.
    # Lookahead for `.` (next method access) avoids false-positives on
    # bare property access.
    (
        "chained_zero_arg_method",
        r"\.(toLowerCase|toUpperCase|getBoundingClientRect|clone|negate|"
        r"trim|trimStart|trimEnd|valueOf|toJSON|toString|getTime|getDate|"
        r"getFullYear|getMonth|getHours|getMinutes|getSeconds|now|"
        r"normalize|getWorldDirection|getWorldPosition|getWorldQuaternion|"
        r"matrixWorld|matrix)(?=\.)",
        r".\1()",
    ),
    # Constructor in method-chain: `new THREE.Plane.setFromX(...)` was
    # `new THREE.Plane().setFromX(...)`. The constructor's empty parens
    # were stripped, leaving the chain to look up `setFromX` on the
    # class itself (a static lookup that almost always fails).
    #
    # Method position requires lowercase first letter (camelCase) — this
    # distinguishes `new Namespace.Class()` (PascalCase final segment,
    # valid) from `new Namespace.Class.method()` (camelCase final
    # segment, corrupted from `new Namespace.Class().method()`).
    (
        "ctor_method_chain",
        r"\bnew\s+(THREE\.[A-Z]\w*|[A-Z]\w*)\.([a-z]\w*)\s*\(",
        r"new \1().\2(",
    ),
    # Generic-typed constructor: `new Set<string>;` was `new Set<string>();`.
    # The angle bracket section throws off the simpler `new ClassName;`
    # rule above; this pattern handles the generic form.
    (
        "ctor_generic_no_parens",
        r"\bnew\s+([A-Z]\w*<[^>]+>)\s*;",
        r"new \1();",
    ),
    # Map / Set iteration: `for (const x of m.keys)` was `... m.keys()`.
    # The bare `.keys` etc. inside a `for-of` cannot be iterated and
    # produces type errors. Anchored on `of\s+\w+\.METHOD\)` so we don't
    # catch property accesses on objects that happen to be named `keys`.
    (
        "for_of_iterator_call",
        r"\b(of\s+\w+(?:\.\w+)*)\.(keys|values|entries)\s*\)",
        r"\1.\2())",
    ),
    # Bare zero-arg method-reference as argument: `fn(camDir.negate, x)`
    # was `fn(camDir.negate(), x)`. Method-name list is conservative
    # — only methods whose semantics make calling-as-arg-callback
    # ill-suited (mutate self, return a fresh value, etc.). Excludes
    # methods that ARE legitimately passed as callbacks (e.g. .bind,
    # .toString, .now) where context-free regex can't tell.
    (
        "bare_method_as_arg",
        r"\.(negate|clone|getWorldDirection|getWorldPosition|"
        r"getWorldQuaternion|getBoundingClientRect|normalize)"
        r"(?=\s*[,\)])",
        r".\1()",
    ),
    # Optional-chained zero-arg call shorthand: `onStart?.;` ->
    # `onStart?.()`. The `?.` prefix only makes sense for a callable;
    # `?.;` with nothing after the `.` is unambiguously corrupted.
    (
        "optional_chain_zero_arg",
        r"\?\.\s*;",
        r"?.();",
    ),
    # `useCallback( =>` -> `useCallback(() =>`
    ("hook_useCallback", r"\buseCallback\(\s*=>", "useCallback(() =>"),
    # `useEffect( =>` -> `useEffect(() =>`
    ("hook_useEffect", r"\buseEffect\(\s*=>", "useEffect(() =>"),
    # `useMemo( =>` -> `useMemo(() =>`
    ("hook_useMemo", r"\buseMemo\(\s*=>", "useMemo(() =>"),
    # `useFrame( =>` -> `useFrame(() =>`
    ("hook_useFrame", r"\buseFrame\(\s*=>", "useFrame(() =>"),
    # React lazy/memo/forwardRef etc — same shape as the hooks.
    ("react_lazy", r"\blazy\(\s*=>", "lazy(() =>"),
    ("react_memo_arrow", r"\bmemo\(\s*=>", "memo(() =>"),
    ("react_forwardRef", r"\bforwardRef\(\s*=>", "forwardRef(() =>"),
    # Bare `useFooHook;` as a statement — hooks are always function
    # calls, so `useFoo;` at statement position can only be a missed
    # `()`. Anchored on line start (post indent) so this never matches
    # `arr[useFooHook;]` or similar exotica.
    (
        "bare_hook_statement",
        r"(?m)^(\s*)(use[A-Z]\w*);\s*$",
        r"\1\2();",
    ),
    # `: => void` (type annotation) -> `: () => void`
    ("type_arrow_void", r":\s+=>\s+void\b", ": () => void"),
    # `: => Type[]` / `: => Type` (broader type annotation; matches one
    # capitalized identifier optionally followed by `[]` or generics).
    ("type_arrow_named", r":\s+=>\s+([A-Z][\w<>\[\]]*)", r": () => \1"),
    # cleanup form: `useEffect(() => => {` -> `useEffect(() => () => {`
    # also catches the bare ` => => {` introduced by the same pass
    ("cleanup_double_arrow", r"=>\s+=>\s+\{", "=> () => {"),
    # zero-arg method calls without parens. Only the specific method
    # names actually observed corrupted in the UI source directory — broader
    # match would false-positive on legitimate property reads.
    (
        "zero_arg_call",
        r"\.(terminate|reset|saveState|stopPropagation|preventDefault|"
        r"updateMatrix|getAlpha|reset)\s*;",
        r".\1();",
    ),
    # event-handler shorthand: `onContextMenu={(e) => e.preventDefault}`
    # closing brace immediately after a method name implies a missed `()`.
    (
        "event_handler_zero_arg",
        r"\.(preventDefault|stopPropagation)\s*\}",
        r".\1()}",
    ),
    # `function name {` (no parens) -> `function name() {`. Drops the
    # PascalCase restriction — `function camelCase {` is never valid TS
    # syntax either, so the rewrite is safe for any identifier. Works
    # for `async function ... {` and `export function ... {` because
    # the prefix keywords sit outside the matched span.
    (
        "function_decl_no_params",
        r"\bfunction\s+(\w+)\s*\{",
        r"function \1() {",
    ),
    # `function helperName: ReturnType {` -> `function helperName(): ReturnType {`
    # camelCase + explicit return type form (the PascalCase rule above
    # matches braced bodies; this one matches a typed return form first).
    (
        "function_decl_typed_no_params",
        r"\bfunction\s+(\w+):\s+(\w[\w<>\[\]|&,\s]*?)\s*\{",
        r"function \1(): \2 {",
    ),
    # `: => primitive` and `: => arrayPrimitive[]` — type-annotation arrow
    # where the existing PascalCase rule misses lowercase primitives.
    (
        "type_arrow_primitive",
        r":\s+=>\s+(string|number|boolean|null|undefined|void|never|unknown|any)"
        r"(\[\])?(\s*\|\s*null)?\b",
        r": () => \1\2\3",
    ),
    # `return =>` (return arrow function) -> `return () =>`
    ("return_arrow", r"\breturn\s+=>\s+", "return () => "),
    # variable assignment of arrow function with stripped parens, e.g.
    # `const onStart = => {`. Anchor on `=` preceded by whitespace so
    # `==>` never matches.
    ("assign_arrow", r"(\s)=\s+=>\s+", r"\1= () => "),
    # JSX-prop arrow with stripped parens: `onPointerMissed={ => f(...)}`
    # Brace then space-arrow-space.
    ("jsx_arrow_body", r"\{\s+=>\s+", "{() => "),
    # Constructor call without parens: `new THREE.Object3D;` ->
    # `new THREE.Object3D();`. Match dotted class names and also
    # bare class names (PascalCase) followed by `;`.
    (
        "new_no_parens",
        r"\bnew\s+([A-Z]\w*(?:\.\w+)*)\s*;",
        r"new \1();",
    ),
    # `new ClassName;` followed by closing paren or comma — e.g. inside
    # constructor / function arg lists like `new Set();`.
    (
        "new_no_parens_arg",
        r"\bnew\s+([A-Z]\w*(?:\.\w+)*)\s*([\)\,])",
        r"new \1()\2",
    ),
]


def repair_file(path: Path, dry_run: bool) -> dict[str, int]:
    """Apply all substitutions to one file. Returns count per rule."""
    src = path.read_text(encoding="utf-8")
    counts: dict[str, int] = {}
    out = src
    for name, pattern, repl in SUBSTITUTIONS:
        new_out, n = re.subn(pattern, repl, out)
        if n:
            counts[name] = n
            out = new_out
    if out != src and not dry_run:
        path.write_text(out, encoding="utf-8")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help="Directory or file to repair")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    target = Path(args.target).resolve()
    if not target.exists():
        print(f"target not found: {target}", file=sys.stderr)
        return 2

    files: list[Path] = []
    if target.is_file():
        files.append(target)
    else:
        files.extend(target.rglob("*.ts"))
        files.extend(target.rglob("*.tsx"))

    grand_totals: dict[str, int] = {}
    repaired = 0
    for path in sorted(files):
        counts = repair_file(path, args.dry_run)
        if not counts:
            continue
        repaired += 1
        rel = path.relative_to(target.parent if target.is_file() else target.parent)
        applied = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        print(f"  {rel}: {applied}")
        for k, v in counts.items():
            grand_totals[k] = grand_totals.get(k, 0) + v

    suffix = " (dry-run)" if args.dry_run else ""
    print(f"\nRepaired {repaired} files{suffix}.")
    if grand_totals:
        print("Total substitutions:")
        for k, v in sorted(grand_totals.items()):
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
