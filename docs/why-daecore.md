# Why daecore?

A 5-minute pitch.

> Daecore started as a private dev-tooling harness on a prior client
> engagement. v0.1.0 is the first public commit, not the first
> iteration — the pipeline, the defenses, and the LoRA path all
> survived months of real day-to-day use before this release.

## The recurring frustration

You're three months into a project. Last quarter you debugged a nasty
race condition and wrote up the root cause + fix in `docs/lessons.md`.
This week you're working in a different module and your AI agent is
about to introduce the same race. You vaguely remember writing that
note — but neither you nor the agent finds it. The agent re-derives
the fix from scratch (sometimes correctly, sometimes not), the lesson
goes unread, and the post-mortem you wrote turned out to be free
work for nobody.

Multiply this by every ADR, runbook, glossary entry, error-resolved
note, and code-review pattern your team has accumulated.

## Why existing options don't quite fit

There are real tools in the space, all targeting slightly different problems:

- **mem0 / LlamaIndex.** Heavyweight RAG frameworks. Powerful, but they assume a hosted vector DB, embedding API costs, and a non-trivial integration step. Overkill for the "just a `docs/` folder, point an agent at it" case.
- **Continue.dev local indexing.** Indexes the codebase. Useful for code completion. Doesn't index *prose* (lessons, ADRs, runbooks) any differently than code.
- **An agent's built-in file reading.** The agent can read markdown files when it knows to look. The gap: it has to know the right path. With months of accumulated docs, "the right path" becomes a search problem.
- **Per-agent bootstrap files.** `AGENTS.md`, `CLAUDE.md`, Cursor rules, and Copilot instructions are useful activation cues. They fail as the memory system itself because every line costs context tokens on every turn and host-specific files do not automatically share generated memories.
- **VS Code workspace search / ripgrep.** Lexical only. Misses paraphrase. "How is webhook signature verification handled?" doesn't match a doc titled "HMAC verification middleware."

What's missing is the small, sharp tool: *index your existing markdown
once, surface it via MCP tool calls when the agent reaches for it, and
stay out of the way otherwise.*

## What daecore does differently

**Local-only by design.** No API key, no cloud service, no recurring cost. Single SQLite file at `<repo_root>/.daecore/index.db` (configurable). Works offline. No data leaves your machine.

**MCP-native.** Daecore registers MCP tools — `recall_lessons`, `recall_decisions`, `prepare_context`, etc. — auto-generated from your `[[sources]]` blocks. The agent calls them when it decides retrieval is relevant; you don't have to remember to.

**Hybrid retrieval, not "vector DB monoculture."** BM25 + dense fusion, with optional cross-encoder rerank when ranking quality is worth the latency. Queries that depend on exact identifiers ("ADR-0014", "IDR-007", `users.email`) work. Queries that depend on paraphrase ("rationale for the schema migration") work. Queries that depend on both ("why was ADR-0014 moved to async?") work best.

**Grows with your project.** `daecore init --auto` works two ways:

- **Empty repo:** seeds starter `docs/` files with placeholders the user replaces (lessons.md, decisions.md, how-to.md, …). You get useful examples on day one, even before you have content.
- **Existing repo:** detects your source layout, picks a matching template (`engineering-kb`, `python-package`, `js-monorepo`, `ml-research`, `obsidian-vault`, etc.), and writes a `daecore.toml` with `parser = "auto"` so your existing docs can be indexed without reshaping them first.

**Optional custom embedder.** Once you have ~100+ real chunks indexed, `daecore train` fine-tunes a LoRA on your own corpus in ~8 minutes on a consumer GPU. Typical lift: +5pp recall@10 over the off-the-shelf `bge-base-en-v1.5` baseline. Nothing else in the local-RAG-for-agents space tells you to train against your own docs.

## Realistic best-case

On a real ~2,500-chunk markdown corpus (lessons, ADRs, errors, rules, runbooks):

| | Off-the-shelf bge-base | After `daecore train` |
|---|---|---|
| recall@5 | ~0.74 | ~0.79 |
| recall@10 | ~0.82 | ~0.87 |
| MRR@10 | ~0.51 | ~0.57 |

These are eval-harness numbers from one repo (the one this project
incubated in). Yours will differ — that's why the differentiator is
"trains against *your* corpus," not "ships pre-baked weights."

The cold-rebuild envelope:

| Corpus size | CPU | DML / CUDA GPU |
|---|---|---|
| 500 chunks | ~30 s | ~5 s |
| 2,500 chunks | ~7 min | ~50 s |
| 10,000 chunks | ~30 min | ~3 min |

Past 100K chunks, sqlite-vec brute-force degrades — switch to a real
vector DB. See [`../LIMITATIONS.md`](../LIMITATIONS.md).

## Who daecore is for

- **Solo devs / small teams** running long-lived projects where the docs corpus is human-curated markdown, not a wiki on someone else's server.
- **Anyone who already writes ADRs, lessons-learned, or error post-mortems** and wants the agent to actually use them.
- **Folks who want their agent's behavior to improve over time without retraining the agent itself** — improvement comes from the corpus growing + (optionally) fine-tuning the embedder against the user's questions.

## Who daecore is NOT for

- **Teams indexing >100K markdown files.** sqlite-vec brute-force degrades. Use Qdrant / Milvus / pgvector at that scale.
- **Multilingual corpora.** Default embedders are English-only. The architecture supports swapping to `bge-m3` or a multilingual SBERT, but it's untested.
- **Multi-tenant / shared-index scenarios.** Daecore is single-machine, single-user. No auth, no per-user views, no concurrent-write coordination.
- **Code-completion / IDE-autocomplete.** That's Continue.dev's lane. Daecore indexes prose, not source code.

## What you give up

Honest trade-offs:

- **Setup time.** ~5 minutes to install + index for the first time. mem0's hosted variant is faster on the first turn (no setup), slower over weeks (token + API costs).
- **Cold-rebuild on big corpora.** Without a GPU, indexing >5K markdown files takes >15 minutes. That's a one-time cost (refreshes are incremental), but real.
- **No uncontrolled "magic" memory.** Daecore indexes the markdown YOU write and exposes an explicit `remember` write path for reusable generated memory. Agents can write traps, patterns, decisions, constraints, observations, and handoff state, but those writes start as lower-trust candidates and must earn strength through future recall. The discipline of writing post-mortems and ADRs still matters; generated memory complements canonical docs instead of replacing them.

## When to pick something else

- You want zero-setup hosted memory across machines → **mem0** or **Letta**.
- You want a code-completion model with project context → **Continue.dev** or **Cody**.
- You want a full RAG framework for arbitrary document types → **LlamaIndex** or **Haystack**.
- You want sub-second retrieval over 10M+ chunks → **Qdrant + your own embedding stack**.

If you've read this far and the recurring frustration in the first
paragraph still resonates, you probably want daecore. The 90-second
[quickstart](quickstart.md) is the next page.
