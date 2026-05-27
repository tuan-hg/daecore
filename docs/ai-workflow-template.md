# Optional AI workflow patterns for sharper retrieval

> **Validated on a software-engineering corpus**
> (~2,500 chunks, 209 authored held-out queries; 179 currently scored
> after substring resolution; **recall@10 = 0.95** on the hybrid_rerank
> evaluation pipeline). The source-layout patterns described here are
> similar to the ones that corpus uses.

This page is the *why* behind the `engineering-kb` template. The
`daecore.toml` ships the wiring; this doc explains optional file
conventions that keep retrieval units clean and the failure modes those
conventions exist to prevent.

You do not need to adopt this layout before using Daecore. The default
`parser = "auto"` path detects common Markdown shapes, JSONL records,
and plain text. Treat this page as maintenance guidance for teams that
want a corpus to stay easy for humans and agents to curate over time.

If you only want the wiring: `daecore init --template engineering-kb`
drops it in. Read the rest of this page when you want to know which
conventions to keep, which to drop, and which to extend as your corpus
grows past ~500 chunks.

## The four shapes a maintained AI knowledge corpus contains

A corpus that an agent can usefully recall against tends to converge
on four logical shapes. They differ in *write cadence*, *recall query
shape*, and *where they came from*:

| Shape | Cadence | Query shape | Usually detected as |
|---|---|---|---|
| **Live notes** — short rules + reasons accreted as you work | many entries per week, append-only stream | "what's the rule for X?" / "why did Y break before?" | `bullet_lessons` |
| **Resolved errors** — dated post-mortems with `Issue:` + `Fix:` | episodic, one entry per incident | "how was the X bug fixed?" / "what caused the Y outage?" | `bullet_errors` |
| **Decisions** — ADRs / IDRs with rationale | rare, one file per decision | "why was X chosen over Y?" | `markdown_h1_h2` |
| **Operational rules** — process / governance / coding rules | slow-moving, edited in-place | "what's the policy on Z?" | `markdown_section` |

Each shape has a *different best-fit chunk boundary*. Mixing them into
one giant `notes.md` blurs all four boundaries and ranks worse on
every shape's query. Splitting them along the cadence axis is the
single highest-leverage structural choice in this template. Daecore's
universal parser can detect these shapes automatically; the names in
the table are useful for diagnostics or advanced parser pinning.

---

## Shape 1: live notes — `lessons.md`

```markdown
# Lessons learned

- TRAP (2026-04-12): cache invalidation must run BEFORE the write commits;
  the reverse order leaves a window where reads return pre-write content.
- PATTERN (2026-04-15): use AsyncLocalStorage for correlation propagation
  across the BullMQ producer/worker boundary. Reason: explicit context
  threading rots fast.
- REVIEW_PATTERN (2026-04-21): flag any `Promise.all` inside a transaction
  unless ALL promises are reads — partial failure can commit half the
  transaction.
```

### What works

- **One `- LABEL (date): body` line per chunk.** Auto-detection cuts at
  newlines. A 2-line lesson (rule + reason) is the natural unit; a
  5-paragraph essay should be a separate decision document, not a
  bullet here.
- **Date-stamping every entry.** Dates are not just historical — they
  let the recall surface answer "what changed recently?" and they
  let log compaction archive by age without losing meaning.
- **A small label taxonomy** (`TRAP` / `PATTERN` / `REVIEW_PATTERN` /
  `FIX` / `NOTE`). Labels become first-class via
  `[sources.parser_options] labels = [...]` and surface in the
  recall result so the agent can filter by intent.
- **Lead with the rule; follow with a brief *why*.** "Don't do X"
  is a fact; "Don't do X because Y broke last quarter" is a fact
  the agent can reason against when conditions change.

### What breaks

- **Wrapping bullets across multiple lines.** The lesson boundary stops at
  the next blank line; multi-line bodies still chunk correctly but
  multi-paragraph bodies lose their semantic split. If you need
  paragraphs, you wanted a decision document.
- **Bullets shorter than the minimum useful chunk size.** Configurable,
  but the default exists because 6-character entries (*"do X"*) lose
  the *why* and rank poorly against natural-language queries.
- **No date.** Dateless entries still index but lose temporal recall
  and complicate compaction.

### Failure mode the convention prevents

A `notes.md` written as free-form prose chunks at section breaks. A
recall query like *"what's the rule for handling X?"* returns a
1500-token chunk where the answer is in line 47. The agent reads the
whole chunk, tokens get burned, and on the next query the cache may
not even contain the relevant section. The detected bullet shape cuts the
average chunk size to ~120 tokens with one rule per chunk, which is
exactly the unit the agent's retrieval surface is shaped for.

---

## Shape 2: resolved errors — `errors-resolved.md`

```markdown
# Resolved errors

## 2026-Q1 — duplicate-charge bug (incident #2026-03-04-payments)

**Issue:** webhooks from the payment processor occasionally retried with
the same payload but a new request_id; the handler treated each as a
fresh charge.
**Fix:** added an idempotency key derived from
`(user_id, amount, minute_bucket)`; rejected the second on collision.
**Followup:** added a regression test in
`tests/payments/duplicate-charge.test.ts`.

## 2026-Q1 — N+1 on transactions list

**Issue:** the `/transactions` page issued one query per row to fetch
the related counterparty.
**Fix:** added a `LEFT JOIN counterparties` to the parent query;
removed the per-row hydrate.
```

### What works

- **One incident per `## YYYY` or `## YYYY-MM-DD` heading.**
  Auto-detection keys chunks on the date-prefixed H2; recall against
  *"how was the X bug fixed?"* returns the right incident as one
  chunk including all bullets under it.
- **`reconstitute = true` in `daecore.toml`.** Tells the recall surface
  to merge sibling bullets (`Issue:` + `Fix:` + `Followup:`) at query
  time so the agent gets the whole post-mortem in one shot, not just
  whichever bullet matched the query.
- **Stable bullet labels.** `Issue:` / `Fix:` / `Followup:` are the
  defaults; the consistency is what makes reconstitution reliable.
  Mixing in `Cause:` or `Root cause:` is fine but reduces predictability.

### What breaks

- **Free-form prose under the `## YYYY` heading.** Without bullets
  Daecore indexes the entire section as one chunk; recall
  granularity drops to the incident level when you usually want
  fix-level recall.
- **Burying the date in the body.** The H2 heading is the date
  anchor; if you write `## The duplicate charge bug (March 2026)`
  Daecore indexes it but loses temporal sortability.

### Failure mode the convention prevents

A free-form post-mortems file recalled against *"how was the
duplicate-charge bug resolved?"* returns a chunk that includes three
unrelated incidents because the section break was wrong. The
date-anchored H2 + bullet structure makes each post-mortem an
addressable unit.

---

## Shape 3: decisions — `decisions/*.md`

```
docs/decisions/
  0001-postgres-over-mongodb.md
  0002-prefer-bullmq-over-sidekiq.md
  0014-cdc-stack.md
  ...
```

```markdown
# 0014 — CDC stack: Postgres logical replication

## Status
Accepted

## Context
Change-data-capture is needed for the analytics warehouse. Three
candidates: Debezium, Postgres logical replication, application-layer
event emission.

## Decision
Postgres logical replication.

## Rationale
Logical replication keeps the operational footprint inside Postgres,
which is already in operation; Debezium adds a Kafka dependency and a
separate operational surface; app-layer events drift from the source of
truth under load.

## Consequences
- Replication slot management becomes part of the DB runbook.
- Schema changes require coordination with the warehouse team.
```

### Why one file per decision

This is the convention people argue with most, so the trade-off
matters. **One file per decision wins because:**

- A *single decision* is the recall unit. *"Why was X picked?"*
  should resolve to one chunk + its rationale, not a 30-decision
  scroll.
- File-level `git blame` answers "who made this call and when?"
  without commit-archaeology.
- The detected H1/H2 shape hands the agent the H1 (decision title) on
  every chunk, so the LLM never confuses one decision's context for
  another's. An append-only `decisions.md` would lose that linkage at
  the chunk boundary.
- Decisions accrete cross-references. ADR-0014 referencing ADR-0007
  is normal; with one-file-per-decision, the
  `[[graph]] regex = '\b(ADR|IDR)-(\d{3,4})\b'` extractor turns
  those refs into first-class graph edges. With one giant file the
  refs become noise.

### What works

- **Numbered prefix + slug** (`0014-cdc-stack.md`). Numeric ordering
  is git-friendly and survives reordering by date.
- **Status / Context / Decision / Rationale / Consequences** as the
  five canonical H2 sections. The taxonomy is borrowed from MADR;
  agents learn the shape and query against it.
- **Cross-references as `ADR-0014` / `IDR-007`.** The graph extractor
  picks them up; recalling *"what's connected to ADR-0014?"* returns
  the linked decisions.

### What breaks

- **Multi-decision files.** Lose the H1-on-every-chunk anchor; lose
  the graph-edge resolution; lose the file-level git blame.
- **Skipping `## Rationale`.** The rationale is what the agent
  retrieves *for*. A decision without rationale indexes fine but
  ranks poorly on *"why"* queries.

---

## Shape 4: operational rules — `rules.md` (or `.agent/rules/*.md`)

```markdown
# Operational rules

## Pre-commit

Never bypass pre-commit hooks with `--no-verify` outside of explicit
revert flows. The hooks run lint + type-check + the test-impact gate;
skipping them lets DI drift through to CI.

## Migration DOWN convention

All migration DOWN SQL stays commented; review policy is the safety net
that catches accidental destructive rollbacks. New baselines before
prod cuts.

## Money amounts

USD amounts are `Decimal.js` everywhere on the API side; never JS
`number`. The recurring precision bug from 2025-Q3 is the reason.
```

### Why this is its own shape (not a long lesson)

Lessons are *observations* the team accreted. Rules are *invariants*
the team enforces. They have different rewrite cadences (rules edited
in place; lessons append-only), different recall shapes (*"what's the
policy on X?"* vs *"what's the rule for X?"* — close but the rule
shape resolves better when Daecore preserves the H2 section
heading on every chunk), and different governance (a rule change is
usually a PR with a reviewer; a lesson is whatever you noticed).

The generic Markdown shape keeps each H2 section as one chunk. For larger
projects, split into `.agent/rules/<topic>.md` so the file boundary
mirrors the topic boundary (auth, money, migrations, …).

---

## Scaling: when to add an `archive/` rotation

```
docs/agents/logs/
  lessons.md                       # live, last 6 months
  errors-resolved.md               # live, last 6 months
  archive/
    lessons-2026-Q1.md
    lessons-2025-Q4.md
    errors-resolved-2026-Q1.md
```

Wire archives in `daecore.toml`:

```toml
[[sources]]
name = "lessons"
path = "docs/agents/logs/lessons.md"
parser = "auto"

[[sources]]
name = "lessons_archive"
path_glob = "docs/agents/logs/archive/lessons-*.md"
parser = "auto"
```

When to add it: the live `lessons.md` exceeds **~500 entries** or
**~50 KB**, whichever comes first. Below that, rotation is overhead;
above that, the live file becomes hard to scan visually and append
operations start showing perceptible latency in editor preview.

The rotation strategy that works: **at quarter boundaries**, move
older-than-6-months entries to `archive/lessons-<YYYY>-Q<N>.md`. Both
live and archive sources stay indexed; recall returns from either.
The agent doesn't notice; you regain a scannable live file.

---

## The golden-set bootstrap

Once the corpus has enough real chunks, the next thing you want is an
*evaluation surface* — a JSONL set of (query, expected-chunk)
pairs you can score the recall pipeline against. Daecore's
`daecore bootstrap-golden-set` command walks your live corpus,
samples chunks, and prompts you for the question each chunk
should surface for. ~30 entries gives a usable signal floor; ~150
gives statistically tight bootstrap CIs.

After authoring, score with `daecore eval`:

```sh
daecore eval --golden eval/golden_set.jsonl --output results.json
```

This produces `recall@k`, `MRR@k`, `nDCG@k`, `hit@k`, `covers_all@k`
plus 95% bias-corrected accelerated bootstrap CIs. The schema is
locked at `schema_version=1` for stable comparison across releases.

If you decide to fine-tune a LoRA on top, the same golden set feeds the
training workflow, and the held-out split feeds `daecore publish`'s lift
gate (refuses to publish a bundle below +3 percentage points recall@10
over the base model).

---

## Summary: the structural moves that pay off

1. **Split by cadence**, not topic. Lessons / errors / decisions /
   rules are four different shapes; one file each keeps the recall
   units clean.
2. **Date-anchor what changes**. Lessons + errors get dates; decisions
   + rules don't.
3. **One file per decision.** The recall unit IS the decision.
4. **Bullet structure on lessons + errors.** One rule per chunk;
   `reconstitute=true` merges siblings at recall time.
5. **`.agent/rules/` for invariants** that the team *enforces*; the
   live `lessons.md` for observations the team *accretes*.
6. **Add archive rotation only when the live file crosses ~500
   entries or ~50 KB.** Below that, rotation is pure overhead.
7. **Author a golden set early.** ~30 entries lets `daecore eval` give
   you a recall floor before you tune anything; the same set can later
   feed LoRA training if you go that direction.

The patterns exist because their absence has a specific failure
mode in retrieval — wrong chunk boundary, blurred recall unit, lost
temporal anchor. None of them are arbitrary, and none of them are
required before a fresh Daecore install is useful. On the validated
corpus, maintaining these patterns made strong recall possible before
fine-tuning; fine-tuning is the diminishing-returns layer on top.
