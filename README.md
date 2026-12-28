# Memoria

Memoria is a persistent memory infrastructure service for AI agents. It provides a FastAPI service backed by PostgreSQL with namespace-isolated memory CRUD (Phase 1), semantic search over memories using local embeddings and pgvector (Phase 2), and lifecycle management: deduplication, contradiction detection, supersession, recency- and importance-aware ranking, and consolidation (Phase 3), and context-budget optimization: token counting, multiple retrieval strategies, budget-constrained and redundancy-aware selection (Phase 4), and agent integration: an MCP server exposing memory tools and an example coding agent that keeps knowledge across independent sessions (Phase 5), and reproducible benchmarks of retrieval quality and coding-agent outcomes with and without memory (Phase 6), and memory maintenance grounded in what actually happened: searchable session transcripts, verification and provenance, optimistic version checks, a recall relevance cutoff, token-capped core memory loaded at session start, and offline "dreaming" that checks memories against transcripts (Phase 7), and results on the public LongMemEval benchmark with batch import (Phase 8), and keyword + vector search merged by reciprocal rank fusion, plus time-aware search: `as_of`, date filters and time phrases like "last week" (Phase 9).

## Architecture

| Layer | Module | Responsibility |
|---|---|---|
| API | `memoria.api` | Routes, request/response schemas, caller identity (`dependencies.get_namespace`) |
| Service | `memoria.memory.service` | Lifecycle rules (archive policy, access tracking), domain errors, logging |
| Repository | `memoria.memory.repository` | Namespace-scoped SQL queries |
| Lifecycle | `memoria.lifecycle` | Contradiction detection, duplicate classification, ranking scores, consolidation, repository-wide conflict pairs |
| Core memory | `memoria.memory.core` | Token-capped core set per repository: selection, promotion and demotion |
| Transcripts | `memoria.transcripts` | Append-only session events with Postgres full-text search |
| Dreaming | `memoria.dreaming` | Offline pass: judges (rules or LLM) review transcripts, then consolidate, resolve conflicts and refresh core memory; `memoria-dream` CLI |
| Retrieval | `memoria.retrieval` | `EmbeddingProvider` interface and providers, retrieval strategies (`MemoryRetriever`), token counting, budget-constrained selection, backfill |
| Data model | `memoria.database.models` | `Memory`, `MemoryEmbedding` and `TranscriptEvent` entities, enums, indexes, constraints |
| Core | `memoria.core` | Settings, domain exceptions, JSON logging |
| Integrations | `memoria.integrations` | MCP server (`mcp_server`) and the REST client it uses (`client`) |
| Example agent | `memoria.agent` | OpenAI-compatible and scripted models, workspace tools, tool-calling loop, `memoria-agent` CLI |
| Benchmarks | `memoria.benchmarks` | Labelled retrieval set, multi-session coding scenarios, simulated agent, metrics, `memoria-bench` CLI |

### Design decisions

- **Synchronous SQLAlchemy.** Each request does a handful of indexed queries, so async adds complexity without a measurable benefit at this stage.
- **Namespace comes from the caller identity, not the request.** Every request acts as the configured development identity (`DEV_NAMESPACE`). Clients cannot pass a namespace; sending one in the body is rejected. **This is not a security boundary.** Real authentication and authorization must replace `get_namespace` before exposing the service to untrusted clients.
- **DELETE archives (soft delete).** Archived memories are kept for provenance but hidden: get, update and delete return 404, and list only returns them with `status=archived`.
- **`last_accessed_at`** is set when a memory is fetched by ID, without changing `updated_at`.
- **Hypotheses vs facts.** `memory_type` distinguishes `fact`s from agent-generated `hypothesis`es so consumers can avoid treating unverified information as authoritative. Separately, `verified_at` and `evidence` record whether, when and how a memory was checked (see [Transcripts, verification and core memory](#transcripts-verification-and-core-memory)).
- **Migrations only.** The app never creates tables; schema changes go through Alembic.

### Semantic retrieval

- **Embedding provider.** The default is [fastembed](https://github.com/qdrant/fastembed) with `BAAI/bge-small-en-v1.5` (384 dimensions, ONNX on CPU, no PyTorch). The model is downloaded on first use (about 130 MB); set `EMBEDDING_CACHE_DIR` to keep it somewhere persistent. Providers implement `EmbeddingProvider` (`embed_documents`, `embed_query`), so others can be added without touching the database or API. `EMBEDDING_PROVIDER=hash` selects a deterministic word-hashing embedder used by the tests; it matches shared words, not meaning.
- **Storage.** Embeddings live in `memory_embeddings` (one row per memory, `vector(384)`, HNSW cosine index), separate from `memories`. Each row records the model that produced it; search only compares vectors from the configured model. A model with a different dimension needs a migration (startup fails with an explicit error otherwise).
- **When embedding happens.** Synchronously on create and when content changes, in the same transaction as the write, so a stored memory is always searchable. If embedding fails, the write fails.
- **Search.** `POST /api/v1/memories/search` finds memories in the caller's namespace by cosine similarity and re-ranks them (see [Ranking](#ranking)). It returns only `active` memories unless `status` is given, supports `repository_id`, `session_id`, `memory_type`, `top_k` (1–50, default 10) and `min_similarity`, and sets `last_accessed_at` on returned memories. pgvector iterative index scans are enabled so selective filters still return matches.
- **Backfill.** After switching models, or for memories written before Phase 2, run `uv run python -m memoria.retrieval.backfill` to embed every memory that is missing an embedding or has one from a different model.

### Memory lifecycle

Similarity thresholds below are cosine similarities tuned for `bge-small-en-v1.5`; other models need different values (see `.env.example`).

- **Deduplication.** On create, the 10 most similar active memories in the same namespace and repository (similarity ≥ 0.80) are checked. If one has the same `memory_type`, similarity ≥ 0.92 and no contradiction signal, the write is merged into it: the response is `200` with `deduplicated: true` and the existing memory, its `reinforcement_count` goes up by one, its `importance_score` becomes the higher of the two, and `updated_at` is refreshed. Pass `"deduplicate": false` to always store a new memory.
- **Contradiction detection.** Embeddings can't tell a paraphrase from a contradiction ("port 8000" vs "port 9000" scores 0.89; "Python 3.12" vs "3.11" scores 0.97), so similar memories are checked for lexical signals: a negation on one side only, different numbers, an antonym pair (enabled/disabled, sync/async, …), or, below the duplicate threshold, a swap of one or two terms ("PostgreSQL" vs "MySQL"). Matches are returned in the create response as `conflicts` with `similarity` and `reasons`. Nothing changes automatically; the agent decides which memory is right. The detector sits behind a `ContradictionDetector` interface so an LLM or NLI model can replace it.
- **Supersession.** `POST /api/v1/memories/{id}/supersede` replaces an active memory with corrected content (type and importance are inherited unless given). The old memory becomes `superseded`, points to the new one with `superseded_by_id`, drops out of default search and list, and becomes read-only (`PATCH` returns 409). `GET /api/v1/memories/{id}/history` returns the newer versions (oldest first) and everything it replaced (newest first).
- **Consolidation.** `POST /api/v1/memories/consolidate` finds near-duplicate active memories (same namespace, repository and type; similarity ≥ the threshold, 0.92 by default; no contradiction signal). The memory with the highest importance, then reinforcement, then recency becomes canonical; its direct duplicates are superseded by it, and it takes over their reinforcement count and highest explicit importance. It is a dry run unless `"dry_run": false`. It compares every pair in scope, so filter by `repository_id` for large namespaces.

### Ranking

Search fetches the nearest `max(40, 4 × top_k)` memories (up to 200) by similarity and sorts them by

`score = (0.70 × similarity + 0.15 × recency + 0.15 × importance) / (sum of weights)`

- **recency** = `0.5 ^ (days since updated_at / 30)`: 1.0 when just written or reinforced, 0.5 after 30 days.
- **importance** = `importance_score`, or a default by type when unset (fact and decision 0.6, observation 0.5, hypothesis 0.3), plus 0.05 per reinforcement, capped at 1.
- Each result includes `score`, `similarity`, `recency` and `importance`. Weights and the half-life are configurable.

### Keyword and time-aware search

- **Keyword search.** `memories.search` is a generated `tsvector` (Postgres `english` configuration) with a GIN index. With `"keyword": true`, search also runs a full-text query that matches any word of the question, ranked by `ts_rank`, and merges that ranking with the strategy's by reciprocal rank fusion (Cormack et al., 2009): each memory scores `Σ 1 / (60 + rank)` over the rankings it appears in, scaled so first place in both is 1. Fusing ranks avoids comparing cosine similarities with `ts_rank` values, which are on different scales. Full-text matches that vector search missed join the candidates, which helps with exact names and identifiers (`round_cents`, `ERR_QUOTA_7`). Results report their full-text rank as `keyword`. It works with `similarity` and `hybrid`.
- **`as_of`.** Searches the memories as they were at that time: only memories created by then, superseded memories counted as active if their replacement came later, and recency measured from then. Batch import accepts `created_at`, so history can be imported with its real dates. Archiving isn't dated, so archived memories stay archived.
- **Date filters.** `created_after` and `created_before` restrict results to a creation-time range.
- **Time phrases.** With `"temporal": true`, a rule-based parser looks for a time phrase in the query ("past three months", "two weeks ago", "last Saturday", "in March", "since February", "yesterday", "this week") and resolves it relative to `as_of` or now. Memories created in that range join the candidates and get a second ranking, fused like keyword search. It is a preference, not a filter: people often mention an event days after it happened, so a strict filter would drop the session that holds the answer (it would for 27 of the 62 LongMemEval questions that have such a phrase). "How many weeks ago did I...?" asks for a duration, so it gets no range. The response's `time_range` shows the phrase and range used.

### Context budgets

Agents have limited context windows, so retrieval can be constrained by tokens, not just a result count.

- **Token counting.** Each memory is rendered as one context line, `- [type] content`, and counted with `tiktoken` (`o200k_base` by default; exact for OpenAI models, a close estimate for others). Set `TOKEN_COUNTER=chars` for an offline estimate of 4 characters per token. The encoding file downloads on first use; set `TIKTOKEN_CACHE_DIR` to keep it.
- **Strategies** (`strategy` on search and context):
  - `hybrid` (default): the blended score above.
  - `similarity`: cosine similarity only.
  - `recency`: most recently changed first. `query` is optional; when given, `similarity` is reported and `min_similarity` applies.

  `score` in each result is the value that strategy ranks by.
- **Budget-constrained selection.** With `token_budget`, memories are taken greedily in ranked order, skipping any that no longer fit. The response reports `tokens` per result, `total_tokens` and `omitted_for_budget`. Greedy selection is not an optimal knapsack: a large, highly relevant memory can use budget two smaller ones would have shared.
- **Redundancy-aware ranking.** `diversity` (0–1) applies maximal marginal relevance: each pick maximises `(1 − diversity) × score − diversity × (highest similarity to an already-picked memory)`, so the budget isn't spent on near-repeats. 0 ranks by score only.
- **`POST /api/v1/memories/context`** takes the same fields as search, requires `token_budget` (up to 100,000), defaults to `top_k` 50 (up to 200) and `diversity` 0.3, and returns the selected memories plus `context`, a ready-to-paste block whose token count is at most the budget.
- Only selected memories get `last_accessed_at` updated.

### Transcripts, verification and core memory

Memories are notes an agent chose to write, so they can be wrong. Phase 7 keeps the record of what actually happened next to them and uses it to check them. The design follows the memory hierarchy in Anthropic's ["The components of agent memory"](#references): transcripts as ground truth, verified notes, a small injected context, and offline "dreaming" that consolidates them.

- **Transcripts.** `POST /api/v1/transcripts/events` appends events to a session: the task, each tool call with its arguments and output (including test runs), and the final message. Events are numbered per session (`seq`, from 1; concurrent appends are serialised) and are never edited. `GET /api/v1/transcripts/sessions` lists sessions (filters: `repository_id`, `agent_id`, `since`), `GET /api/v1/transcripts/sessions/{session_id}` returns one in order, and `POST /api/v1/transcripts/search` is Postgres full-text search (`english` configuration, GIN index) where events matching more of the query's words rank higher, with highlighted snippets. Transcripts are namespace-scoped like memories. `memoria-agent` and the benchmark store each session's transcript.
- **Verification and provenance.** `POST /api/v1/memories/{id}/verify` with `evidence` (e.g. "test_totals passed in session 3") sets `verified_at` and `evidence`; a verified `hypothesis` becomes a `fact` unless `memory_type` says otherwise. Create and supersede accept `evidence` and `"verified": true`. Context blocks label verified memories `- [fact, verified] ...`.
- **Optimistic version checks.** Every memory has a `version`, incremented on each change. `PATCH`, `supersede`, `verify` and `DELETE` (query parameter) accept `expected_version` and return 409 if the memory changed since it was read, so two agents (or an agent and a dream) can't silently overwrite each other. Without `expected_version` writes behave as before. Searches and recalls only bump `access_count` and `last_accessed_at`, not `version` or `updated_at`.
- **Supersede by an existing memory.** `supersede` takes either `content` (a new replacement) or `replacement_id` (an active memory in the same repository), used to resolve a contradiction in favour of a memory that already exists.
- **Conflicts.** `POST /api/v1/memories/conflicts` lists pairs of similar active memories in a repository that the contradiction detector flags, across memory types.
- **Recall relevance cutoff.** Search and context accept `similarity_gap`: only memories whose similarity is within that much of the best match are kept. Unlike `min_similarity` it adapts to the query. On the retrieval benchmark with fastembed, a gap of 0.1 kept 97% of the relevant knowledge while cutting the context from 731 to 70 tokens (2,000-token budget). The MCP `recall` tool uses 0.1 by default.
- **Core memory.** A small, token-capped set of memories per repository (`core`), loaded at the start of every session without a tool call, so agents start with the knowledge they use most. `GET /api/v1/memories/core` returns it as a context block (budget `CORE_TOKEN_BUDGET`, default 300 tokens). `POST /api/v1/memories/core/refresh` (dry run by default) recomputes it: active non-hypothesis memories with at least `CORE_MIN_USES` (default 2) uses, where uses = recalls + reinforcements + 2 if verified, most used first, within the budget. Memories already in core stay eligible and win ties, so the set is stable; ones that no longer fit are demoted. `PATCH {"core": true}` pins a memory by hand. Loading core memory doesn't count as a use, otherwise the set would only reinforce itself.

### Dreaming

`memoria-dream` is an offline pass over one repository's memory, meant to run between sessions (e.g. nightly or after each session). It goes through the REST API, so the usual lifecycle rules and version checks apply.

1. **Review transcripts.** For each session since the last applied dream, a judge reads the transcript and the active memories and proposes changes with evidence: `supersede` a memory the transcript contradicts, `create` a lesson the session established, `verify` a memory the transcript confirms, or `archive` one that is wrong. Proposals about unknown memories or with no content are skipped. A judge is either an LLM (`--judge llm`, any OpenAI-compatible model) or deterministic code; the benchmark uses a deterministic one. Without a judge this step is skipped.
2. **Merge duplicates** (consolidation).
3. **Resolve contradictions.** When exactly one memory of a conflicting pair is verified, the other is superseded by it. Other pairs are reported for review.
4. **Refresh core memory.**

Without `--apply` nothing changes and the Markdown report shows what would. An applied dream stores its own transcript (agent `memoria-dream`), which marks where the next dream starts. Changes made from a transcript are verified, with the transcript session as evidence.

```bash
uv run memoria-dream --repository-id acme/shop                       # dry run, no judge
LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... uv run memoria-dream --repository-id acme/shop --judge llm --apply
```

### Agent integration (MCP)

`memoria-mcp` is an [MCP](https://modelcontextprotocol.io) server, so MCP clients such as Claude Code, Cursor and Claude Desktop can use Memoria with one config entry. It is a thin client of the REST API, so the API must be running; namespace scoping, deduplication, contradiction detection and budget selection all stay in the API.

Each server process is one agent session. It is configured by environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MEMORIA_API_URL` | `http://localhost:8000` | Memoria API |
| `MEMORIA_REPOSITORY_ID` | none | Repository every tool is scoped to. Tools don't take a repository argument, so a model can't reach another repository's memories by guessing an ID |
| `MEMORIA_AGENT_ID` | `mcp-agent` | Recorded on stored memories |
| `MEMORIA_SESSION_ID` | random per process | Recorded on stored memories |
| `MEMORIA_TOKEN_BUDGET` | `2000` | Default `recall` budget |
| `MEMORIA_RECALL_SIMILARITY_GAP` | `0.1` | `recall` relevance cutoff (tuned for fastembed); `off` disables it |
| `MEMORIA_RECALL_MIN_SIMILARITY` | none | Absolute similarity floor for `recall` |
| `MEMORIA_CORE_TOKEN_BUDGET` | the API's `CORE_TOKEN_BUDGET` | Core memory budget |

| Tool | API call | Returns |
|---|---|---|
| `remember` | `POST /memories` | The new ID, or the existing one it merged into, plus possible contradictions |
| `recall` | `POST /memories/context` | A context block that fits the token budget (no IDs); `keyword` adds full-text matching |
| `search_memories` | `POST /memories/search` | Ranked memories with IDs; `keyword` and `temporal` as in the API |
| `supersede_memory` | `POST /memories/{id}/supersede` | Old and replacement IDs |
| `forget_memory` | `DELETE /memories/{id}` | Confirmation (archived, not deleted) |
| `memory_history` | `GET /memories/{id}/history` | The version chain |
| `verify_memory` | `POST /memories/{id}/verify` | Confirmation and the memory's type |
| `search_transcripts` | `POST /transcripts/search` | Matching events from earlier sessions of the repository, with snippets |

`supersede_memory` also takes `evidence`, which marks the correction as verified.

API errors (unreachable API, 404, validation) come back as MCP tool errors the model can read and act on. The server also sends instructions telling the model to `recall` at the start of a task, to `remember` durable lessons, not task progress, and to `verify_memory` what it confirms. The repository's core memory is fetched when the server starts and appended to those instructions, and is also readable as the `memoria://core` resource.

Example client config (Claude Desktop / Cursor `mcpServers` format):

```json
{
  "mcpServers": {
    "memoria": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/Memoria", "memoria-mcp"],
      "env": {"MEMORIA_API_URL": "http://localhost:8000", "MEMORIA_REPOSITORY_ID": "acme/shop"}
    }
  }
}
```

Claude Code: `claude mcp add memoria --env MEMORIA_REPOSITORY_ID=acme/shop -- uv run --directory /path/to/Memoria memoria-mcp`.

### Example coding agent

`memoria.agent` is a small tool-calling coding agent. It has workspace tools (`list_files`, `read_file`, `write_file`, `run_tests`, confined to one directory) plus the MCP memory tools. Each run starts its own `memoria-mcp` server over stdio with a new session ID, so the only thing shared between runs is what's stored in Memoria.

- **Models.** It uses the OpenAI-compatible chat completions API, so the same code works with OpenAI or a local [Ollama](https://ollama.com) model. `ScriptedLLM` replays fixed tool calls for tests and the demo, with no model or key.
- **Without memory.** `--no-memory` runs the same agent with no memory tools, as a baseline.
- **Core memory and transcripts.** The agent adds the repository's core memory (the `memoria://core` resource) to its system prompt, and after each run stores the session's transcript in Memoria for `search_transcripts` and dreaming.

| Variable | Meaning |
|---|---|
| `LLM_MODEL` | Model name, e.g. `gpt-4.1-mini` or `qwen2.5:7b` |
| `LLM_BASE_URL` | Unset for OpenAI; `http://localhost:11434/v1` for Ollama |
| `LLM_API_KEY` / `OPENAI_API_KEY` | API key; not needed for Ollama |

```bash
# Scripted demo: session 1 learns the shop's money conventions, session 2 recalls them
uv run python examples/coding_agent_demo.py

# The same two sessions driven by a model
LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b uv run python examples/coding_agent_demo.py --llm

# Run the agent on your own repository
LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... uv run memoria-agent --workspace ../my-repo "Fix the failing test"
```

With Ollama, start the server with a larger context window, e.g. `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. The default can be as small as 4,096 tokens, and Ollama silently drops the oldest messages, including the task, once a conversation outgrows it; the tool definitions alone are about 1,400 tokens. Small models (3B parameters and below) also often call tools with wrong arguments or store task progress instead of lessons.

## Benchmarks

`memoria-bench` runs three benchmarks and writes a JSON result plus a Markdown report to `benchmark-results/`. Each result records the git commit (with `-dirty` for uncommitted changes), embedder, token counter, model and every setting. By default both run the API in-process against `DATABASE_URL` in a new namespace, which is deleted afterwards (`--keep` keeps it).

```bash
uv run memoria-bench retrieval                    # real fastembed model
uv run memoria-bench retrieval --embedder hash --token-counter chars --filler 2000
uv run memoria-bench agent                        # simulated agent, memory vs no memory
LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... uv run memoria-bench agent --agent llm --repeats 3
uv run memoria-bench agent --api-url http://localhost:8000   # running API, stdio memoria-mcp per session
uv run memoria-bench longmemeval --limit 50       # LongMemEval_S retrieval on a 50-question sample
OPENAI_API_KEY=... uv run memoria-bench longmemeval --reader gpt-4o-mini   # plus QA accuracy, judged by GPT-4o
```

### Retrieval benchmark

A labelled set (`memoria/benchmarks/data/retrieval.json`) of 37 memories about a payments API and 20 paraphrased questions. It includes near-duplicates, outdated knowledge that was superseded or left active, unverified hypotheses, ages from today to a year old, and a second repository on the same topics. Each question is run through `search` (top k) and `context` (token budget) for `similarity`, `hybrid`, `hybrid` with `diversity` 0.3, the same with a `similarity_gap` of 0.1, and `recency`.

- **Ranking:** precision@k, recall@k, MRR and nDCG@k. Near-duplicates count as one piece of knowledge, so returning both copies doesn't raise recall.
- **Stale:** share of questions with an outdated answer in the top k.
- **Redundant:** share of results that repeat an earlier result.
- **Leaked:** results from the other repository (must be 0).
- **Context:** share of relevant knowledge that fits the budget, share of included memories that are relevant, and tokens used.
- **Latency:** p50/p95/max for create, search and context. `--filler N` adds N unrelated memories in another repository to measure latency at size.

Results with fastembed `bge-small-en-v1.5`, k = 5, 150-token budget:

| Config | Precision@5 | Recall@5 | MRR | nDCG@5 | Stale | Redundant | Context recall |
|---|---|---|---|---|---|---|---|
| similarity | 0.25 | 0.97 | 0.93 | 1.00 | 67% | 11% | 98% |
| hybrid | 0.23 | 0.88 | 0.84 | 0.90 | 33% | 9% | 92% |
| hybrid+diversity | 0.20 | 0.90 | 0.84 | 0.83 | 0% | 0% | 90% |
| hybrid+diversity+gap | 0.24 | 0.97 | 0.88 | 0.93 | 67% | 6% | 98% |
| recency | 0.05 | 0.23 | 0.11 | 0.14 | 0% | 0% | 25% |

Most questions have one relevant memory, so precision@5 can't exceed about 0.25. Pure similarity ranks best but returns outdated advice that was never superseded. Recency weighting and diversity remove it, at a small cost in ranking. Superseded memories never appear in any configuration.

The relevance cutoff (`+gap`) is the best context selector: 98% of relevant knowledge with 63% of the included memories relevant (17% without it), in 64 tokens instead of 141. Its stale rate goes back to 67% because the cutoff leaves fewer candidates, so the outdated version that diversity had pushed out of the top 5 fills a slot again (ranked below the current one). The fix for outdated knowledge is to supersede it, which is what dreaming does.

### Coding-agent benchmark

Six multi-session scenarios (`memoria/benchmarks/scenarios.py`). Each session is a new agent session with its own MCP server on the same working copy. Later sessions need something an earlier one learned that isn't visible in the code, and hidden tests, which the agent never sees, decide success:

| Scenario | Lesson from an earlier session |
|---|---|
| `money` | Round money half-up with `round_cents`, not built-in `round` |
| `slugs` | `slugify` mangles accents; user-facing URLs use `slugify_v2` |
| `timeouts` | Timeout policy changes from 30 to 5 seconds in session 2; session 3 must use the new one |
| `errors` | Invalid input raises `InventoryError`, not `ValueError` |
| `units` | **Wrong note:** memory says `Item.weight` is in kilograms. Session 1 fails a test that shows it is grams, then fixes the code, but the note stays. Only the transcript has the truth |
| `registry` | **Learning curve:** 10 sessions; odd sessions each learn one service's error-code prefix, even sessions need the one learned just before |

Each scenario also seeds unrelated memories in the same repository and the same topics in another repository; `--filler N` adds N more unrelated memories to the repository to measure memory size against performance. Every scenario runs under four conditions:

- `memory`: MCP memory tools (search via `recall`).
- `memory+dream`: the same, plus a dream after each session, with a deterministic judge that only acts on transcript evidence.
- `core-only`: dreams, and only the core memory in the system prompt; no `recall` or `search_memories`.
- `no-memory`: the `--no-memory` baseline.

- **Outcomes:** task success (overall, for sessions that need an earlier lesson, and whole scenarios) and whether the visible tests pass.
- **Memory use:** memory precision (share of delivered memories, from `recall` and core memory, that carry a needed lesson), lesson recall, whether an outdated lesson was delivered, and delivered tokens.
- **Memory size:** memories stored and their tokens, core memory tokens, and changes made by dreams.
- **Learning curve:** success per session for scenarios with 5 or more sessions.
- **Cost:** steps, prompt and completion tokens, wall time, and memory-tool latency.

`--agent simulated` (the default) is a deterministic agent for CI and for checking the harness. It codes correctly when the task or `recall` gives it every lesson it needs, and writes the plausible wrong version otherwise. It never reads the code, so it measures whether memory delivers the lessons, not how well a model rediscovers them. `--agent llm` runs a real model through the same harness.

Simulated agent, fastembed, 1 repeat:

| Metric | memory | memory+dream | core-only | no-memory |
|---|---|---|---|---|
| Task success, sessions needing an earlier lesson | 90% | 100% | 90% | 0% |
| Task success, all sessions | 95% | 100% | 95% | 52% |
| Lesson recall | 0.90 | 1.00 | 0.97 | 0.00 |
| Outdated lesson delivered | 50% | 0% | 0% | – |
| Memory precision | 0.44 | 0.32 | 0.24 | – |
| Memory tokens delivered per session | 96 | 242 | 144 | 0 |
| Prompt tokens per session | 10,526 | 11,078 | 5,594 | 1,885 |
| Memory tool latency p50 / p95 | 61 / 135 ms | 56 / 130 ms | 38 / 92 ms | – |

- **Wrong note (`units`).** With search alone the agent recalls "kilograms" and fails. The dream reads session 1's failing test, supersedes the note with the grams rule (verified, with the transcript as evidence), and both dream conditions pass.
- **Learning curve (`registry`).** Every memory condition passes all 10 sessions except core-only on session 10: the 10th memory no longer fits core memory's 300-token budget, so one lesson is left out. no-memory fails every session that needs an earlier lesson.
- **Memory size.** With `--filler 200` (about 206 memories, 4,600 tokens in the repository), memory and memory+dream are unchanged (90% and 100% on sessions needing a lesson), but core-only drops to 60%: core memory holds the most-used memories, and a small budget can't cover a large repository. Core memory works as a starting point, with search for the rest, not as a replacement for it.
- **Cost.** Most of the extra prompt tokens are the memory tool definitions, sent on every step; core-only needs fewer tools and steps, so it costs about half as much as search.

### LongMemEval

[LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025) is a public benchmark for long-term memory in chat assistants, so results can be compared with other systems. Each of its 500 questions comes with its own chat history: about 50 timestamped sessions in LongMemEval_S, with labels for the turns and sessions that hold the answer. The questions test information extraction, multi-session reasoning, knowledge updates, temporal reasoning and abstention ("I don't know"). `memoria-bench longmemeval` downloads the cleaned LongMemEval_S data (MIT licence) to `~/.cache/memoria/longmemeval` on first use.

For each question:
1. **Import:** the user side of the history goes into Memoria through `POST /memories/batch`, one memory per user turn or per session (`--granularity`), in a repository named after the question. Each memory gets its session's date as `created_at`, and searches run with `as_of` set to the question date (or the newest session's, when a session is dated later the same day), so recency ranking sees the real gaps between sessions, which knowledge-update questions need. The same turns are also appended as transcripts.
2. **Search:** the question runs through each system (`--systems`), keeping the top 50:
   - `memoria-similarity`, `memoria-hybrid` and `memoria-hybrid+diversity` (memory search);
   - `+keyword` and `+temporal` variants (see [Keyword and time-aware search](#keyword-and-time-aware-search));
   - `memoria-transcripts` (Phase 7 full-text transcript search);
   - `bm25`, the paper's `flat-bm25` baseline (Okapi BM25 on whitespace tokens, as in `rank_bm25`).
3. **Score:** the official retrieval metrics, `recall_any@k` (at least one answer unit retrieved), `recall_all@k` (all of them) and `ndcg_any@k`, ported from the official evaluation code. Turn rankings are scored at turn level and converted to session level. As in the official evaluation, abstention questions are excluded from retrieval scores. Results are also broken down by question type.

With `--reader MODEL`, a reader model answers each question from the top `--qa-top-k` memories of `--qa-system` (shown in date order, with the question date), and a judge model (`--judge`, default GPT-4o as in the paper) grades the answer with the official per-type prompts. The run writes `*.hypotheses.jsonl` in the format of the official `evaluate_qa.py`, so the answers can also be graded with that script. Both models take any OpenAI-compatible API (`--base-url`, `--judge-base-url`). Tests use fake models; no QA run with a real model has been done yet.

Embeddings are cached in `~/.cache/memoria/longmemeval`, so later runs skip re-embedding the history. A full run on LongMemEval_S takes about 1.5 hours on 8 CPU cores, mostly embedding; a rerun with cached embeddings takes about 35 minutes.

<!-- LONGMEMEVAL_RESULTS -->
Full LongMemEval_S, fastembed `bge-small-en-v1.5`: 500 questions, 419 scored (abstention questions excluded). `recall_all@10` means every evidence session was in the top 10:

| System | Session memories | Turn memories, scored by session | Turn memories, `ndcg_any@10` by session |
|---|---|---|---|
| `memoria-similarity+keyword+temporal` | 0.96 | 0.92 | 0.76 |
| `memoria-similarity+keyword` | 0.96 | 0.91 | 0.75 |
| `memoria-hybrid+keyword` | 0.95 | 0.90 | 0.75 |
| `memoria-similarity` | 0.94 | 0.89 | 0.69 |
| `memoria-similarity+temporal` | 0.93 | 0.89 | 0.69 |
| `memoria-hybrid` | 0.91 | 0.87 | 0.68 |
| `memoria-transcripts` | 0.89 | 0.81 | 0.70 |
| `bm25` (paper baseline) | 0.82 | 0.64 | 0.57 |
| `memoria-hybrid+diversity` | 0.57 | 0.53 | 0.52 |

- **Embeddings beat BM25,** most on multi-session questions (0.93 vs 0.70 with session memories), where the question shares few words with the evidence.
- **Keyword fusion helps both.** Adding full-text ranks to `similarity` lifts turn-level `ndcg_any@10` from 0.69 to 0.75 and `recall_all@10` from 0.89 to 0.91, at about 4 ms per search. Knowledge-update and single-session-user questions reach 1.00. The cost is preference questions (0.97 to 0.80 with turn memories): they rarely share words with the session that holds the preference, so full-text matches push it down.
- **Time phrases help only together with keyword search.** The parser finds a phrase in 62 of the 419 questions. On those, with turn memories, `similarity+keyword+temporal` scores 0.84 `recall_all@10` vs 0.77 for `similarity+keyword`, and temporal-reasoning questions overall go from 0.88 to 0.91. Without keyword search the same preference lowers those 62 questions from 0.79 to 0.76: the in-range memories it adds push out evidence recorded outside the range. A strict date filter would have been worse, since 27 of the 62 have evidence outside the range.
- **Recency costs on knowledge updates.** `hybrid` finds both the old and the updated session less often than `similarity` (0.86 vs 0.97 with session memories), because it ranks the older one lower. That suits answering, which needs the current value, but these retrieval metrics count the old session too. With keyword fusion, both find all of them (1.00).
- **Diversity hurts here.** LongMemEval often needs several similar sessions (the old and the new fact), which MMR treats as redundant.
- **Transcript search misses preferences** (0.53), for the same reason as keyword fusion.
- **`as_of` reproduces Phase 8.** Phase 8 backdated memories directly in the database; this run imports real dates and searches with `as_of` instead, and every Phase 8 system scores the same (diversity within 0.01, since MMR breaks ties differently).
- **Latency per question:** search p50 is 61 ms (`similarity`), 65 ms (`+keyword`), 66 ms (`+keyword+temporal`) and 13 ms (transcripts); importing the 48 sessions takes 0.7 s with cached embeddings.

QA accuracy, the paper's headline metric, needs a reader model and hasn't been run.

## Local development

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env              # 1. configuration
docker compose up -d postgres     # 2. PostgreSQL 16 with pgvector
uv sync                           # 3. dependencies (creates .venv)
uv run alembic upgrade head       # 4. schema
uv run uvicorn memoria.main:app --reload --port 8000   # 5. API
```

Interactive API docs are at http://localhost:8000/docs. Logs are emitted as one JSON object per line.

## Example API calls

All requests are scoped to `DEV_NAMESPACE` (default `development`).

```bash
# Create (201; 200 with "deduplicated": true if merged into an existing memory; "conflicts" lists possible contradictions)
curl -X POST http://localhost:8000/api/v1/memories \
  -H "Content-Type: application/json" \
  -d '{
    "agent_id": "agent-1",
    "session_id": "session-1",
    "repository_id": "memoria",
    "content": "The auth service uses JWT tokens for session validation.",
    "memory_type": "fact",
    "source": "repo-analysis",
    "metadata": {"file": "auth.py"}
  }'

# List (filters: repository_id, session_id, memory_type, status; pagination: page, page_size)
curl "http://localhost:8000/api/v1/memories?repository_id=memoria&memory_type=fact&page=1&page_size=20"

# Get one
curl http://localhost:8000/api/v1/memories/<memory_id>

# Update (content, importance_score, metadata)
curl -X PATCH http://localhost:8000/api/v1/memories/<memory_id> \
  -H "Content-Type: application/json" \
  -d '{"content": "Updated fact: the auth service uses JWT tokens.", "importance_score": 0.8}'

# Archive
curl -X DELETE http://localhost:8000/api/v1/memories/<memory_id>

# List archived memories
curl "http://localhost:8000/api/v1/memories?status=archived"

# Supersede with corrected content (old memory becomes "superseded")
curl -X POST http://localhost:8000/api/v1/memories/<memory_id>/supersede \
  -H "Content-Type: application/json" \
  -d '{"agent_id": "agent-1", "session_id": "session-2", "content": "The auth service uses opaque session tokens."}'

# Version history
curl http://localhost:8000/api/v1/memories/<memory_id>/history

# Consolidate near-duplicates (dry run by default)
curl -X POST http://localhost:8000/api/v1/memories/consolidate \
  -H "Content-Type: application/json" \
  -d '{"repository_id": "memoria", "dry_run": true}'

# Semantic search (filters: repository_id, session_id, memory_type, status; top_k; min_similarity)
curl -X POST http://localhost:8000/api/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how do users log in?", "repository_id": "memoria", "top_k": 5}'

# Search with a strategy, token budget and redundancy penalty
curl -X POST http://localhost:8000/api/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{"query": "auth", "strategy": "similarity", "token_budget": 300, "diversity": 0.3}'

# Most recent memories in a repository (no query needed)
curl -X POST http://localhost:8000/api/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{"strategy": "recency", "repository_id": "memoria", "top_k": 5}'

# Keyword + vector search, as of a past date, favouring memories from the time the query names
curl -X POST http://localhost:8000/api/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{"query": "what did we change about round_cents last week?", "keyword": true, "temporal": true, "as_of": "2026-11-20T00:00:00Z"}'

# Only memories created in a date range
curl -X POST http://localhost:8000/api/v1/memories/search \
  -H "Content-Type: application/json" \
  -d '{"query": "deploys", "created_after": "2026-10-01T00:00:00Z", "created_before": "2026-11-01T00:00:00Z"}'

# Context block that fits a token budget
curl -X POST http://localhost:8000/api/v1/memories/context \
  -H "Content-Type: application/json" \
  -d '{"query": "how do users log in?", "repository_id": "memoria", "token_budget": 500}'

# Verify a memory (a hypothesis becomes a fact); 409 if it changed since version 2
curl -X POST http://localhost:8000/api/v1/memories/<memory_id>/verify \
  -H "Content-Type: application/json" \
  -d '{"evidence": "test_checkout passed in session s3", "expected_version": 2}'

# Core memory for a repository, and a dry-run refresh
curl "http://localhost:8000/api/v1/memories/core?repository_id=memoria"
curl -X POST http://localhost:8000/api/v1/memories/core/refresh \
  -H "Content-Type: application/json" -d '{"repository_id": "memoria"}'

# Context with a relevance cutoff
curl -X POST http://localhost:8000/api/v1/memories/context \
  -H "Content-Type: application/json" \
  -d '{"query": "how do users log in?", "repository_id": "memoria", "token_budget": 500, "similarity_gap": 0.1}'

# Append transcript events, then search them
curl -X POST http://localhost:8000/api/v1/transcripts/events \
  -H "Content-Type: application/json" \
  -d '{"session_id": "s3", "agent_id": "agent-1", "repository_id": "memoria",
       "events": [{"kind": "tool", "name": "run_tests", "content": "1 failed: expected 1500 grams", "is_error": true}]}'
curl -X POST http://localhost:8000/api/v1/transcripts/search \
  -H "Content-Type: application/json" -d '{"query": "grams", "repository_id": "memoria"}'

# Import up to 500 memories at once (stored as given: no deduplication or contradiction checks)
curl -X POST localhost:8000/api/v1/memories/batch -H 'Content-Type: application/json' \
  -d '{"memories": [{"content": "Prefers dark mode", "memory_type": "fact", "agent_id": "importer", "session_id": "chat-1", "created_at": "2025-03-02T10:00:00Z"}]}'

# Health (includes a database check; returns 503 if the database is unreachable)
curl http://localhost:8000/health
```

A two-session coding-agent walkthrough is in `examples/multi_session_walkthrough.py`:

```bash
uv run python examples/multi_session_walkthrough.py
```

## Testing

```bash
uv run pytest
```

- `tests/unit` needs no database.
- `tests/integration` runs against real PostgreSQL using `TEST_DATABASE_URL` (see `.env.example`). The database is created if missing, migrated from scratch, and truncated between tests. These tests are skipped if `TEST_DATABASE_URL` is not set.

```bash
export TEST_DATABASE_URL=postgresql+psycopg://memoria:memoria_password@localhost:5432/memoria_test
uv run pytest
```

- Integration tests use the deterministic `hash` embedder. One test (marker `fastembed`) downloads and runs the real model; it is excluded by default:

```bash
uv run pytest -m fastembed
```

## References

- Lance Martin, ["The components of agent memory"](https://www.anthropic.com/research/components-of-agent-memory), Anthropic, November 6, 2026. The inspiration for Phase 7: transcripts, verification and provenance, core (injected) memory, dreaming, and the wrong-note, learning-curve and memory-size benchmarks.
- Di Wu, Hongwei Wang, Wenhao Yu, Yuwei Zhang, Kai-Wei Chang, Dong Yu, ["LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"](https://arxiv.org/abs/2410.10813), ICLR 2025. The data and evaluation behind `memoria-bench longmemeval`.
