# Mixed fixture

This fixture exercises ALL parser arms in one repo:

- `docs/lessons.md`         → bullet_lessons (TRAP/PATTERN bullets)
- `docs/errors.md`          → bullet_errors  (`## YYYY-MM-DD - Title` + bullets)
- `docs/decisions/*.md`     → markdown_h1_h2 (frontmatter + H1 + H2)
- `docs/runbooks/*.md`      → markdown_section (no frontmatter, H1 + H2)
- root `README.md` (this)   → catch-all `top_level_md`

Used to verify that `daecore init --auto` correctly identifies and groups
heterogeneous content in a single auto-detect pass.
