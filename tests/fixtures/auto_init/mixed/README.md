# Mixed fixture

This fixture exercises ALL detected shapes in one repo:

- `docs/lessons.md`         → dated_entries (TRAP/PATTERN bullets)
- `docs/errors.md`          → dated_incidents (`## YYYY-MM-DD - Title` + bullets)
- `docs/decisions/*.md`     → titled_sections (frontmatter + H1 + H2)
- `docs/runbooks/*.md`      → sections (no frontmatter, H1 + H2)
- root `README.md` (this)   → catch-all `top_level_md`

Used to verify that `daecore init --auto` correctly identifies and groups
heterogeneous content in a single auto-detect pass.
