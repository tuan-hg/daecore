# GitHub Copilot integration

`daecore setup --host copilot` appends a Daecore section to
`.github/copilot-instructions.md`. Project-scope; the file is the
canonical place for Copilot custom instructions.

## Files written

```
.github/
└── copilot-instructions.md    # Daecore section appended via section markers
```

If the file doesn't exist yet, `daecore setup` creates it with just the
Daecore section. If it already has Copilot instructions, the Daecore
section is appended at the end without touching existing content.

## Section shape

```markdown
<!-- daecore-setup-template: v0.1.0 sha:aabbccdd content_hash:dead1234 -->
<!-- daecore-setup:begin section=daecore-memory-layer -->
## Daecore — augmented agentic memory system
...
<!-- daecore-setup:end section=daecore-memory-layer -->
```

Content outside the markers is preserved verbatim across upgrades.

## Caveats

- Copilot's adherence to custom instructions is best-effort, not
  hook-enforced. The Daecore section will not be invoked per-turn the
  way Claude Code's UserPromptSubmit hint is.
- Copilot in Visual Studio reads the same file; behaviour matches.
- For Copilot Workspace, the instructions file is read at workspace
  load. No mid-session refresh path exists today.

## Removing

Delete content between the `daecore-setup:begin` / `daecore-setup:end`
markers; or delete the whole file if Daecore is its only content.
