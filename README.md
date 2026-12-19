# Memoria

Memoria is a persistent memory infrastructure service for AI agents. It provides a FastAPI service backed by PostgreSQL with namespace-isolated memory CRUD (Phase 1), semantic search over memories using local embeddings and pgvector (Phase 2), and lifecycle management: deduplication, contradiction detection, supersession, recency- and importance-aware ranking, and consolidation (Phase 3), and context-budget optimization: token counting, multiple retrieval strategies, budget-constrained and redundancy-aware selection (Phase 4), and agent integration: an MCP server exposing memory tools and an example coding agent that keeps knowledge across independent sessions (Phase 5), and reproducible benchmarks of retrieval quality and coding-agent outcomes with and without memory (Phase 6).

## Architecture

| Layer | Module | Responsibility |
|---|---|---|
| API | `memoria.api` | Routes, request/response schemas, caller identity (`dependencies.get_namespace`) |
| Service | `memoria.memory.service` | Lifecycle rules (archive policy, access tracking), domain errors, logging |
| Repository | `memoria.memory.repository` | Namespace-scoped SQL queries |
| Lifecycle | `memoria.lifecycle` | Contradiction detection, duplicate classification, ranking scores, consolidation |
| Retrieval | `memoria.retrieval` | `EmbeddingProvider` interface and providers, retrieval strategies (`MemoryRetriever`), token counting, budget-constrained selection, backfill |
| Data model | `memoria.database.models` | `Memory` and `MemoryEmbedding` entities, enums, indexes, constraints |
| Core | `memoria.core` | Settings, domain exceptions, JSON logging |
| Integrations | `memoria.integrations` | MCP server (`mcp_server`) and the REST client it uses (`client`) |
| Example agent | `memoria.agent` | OpenAI-compatible and scripted models, workspace tools, tool-calling loop, `memoria-agent` CLI |
| Benchmarks | `memoria.benchmarks` | Labelled retrieval set, multi-session coding scenarios, simulated agent, metrics, `memoria-bench` CLI |

### Design decisions

- **Synchronous SQLAlchemy.** Each request does a handful of indexed queries, so async adds complexity without a measurable benefit at this stage.
- **Namespace comes from the caller identity, not the request.** Every request acts as the configured development identity (`DEV_NAMESPACE`). Clients cannot pass a namespace; sending one in the body is rejected. **This is not a security boundary.** Real authentication and authorization must replace `get_namespace` before exposing the service to untrusted clients.
- **DELETE archives (soft delete).** Archived memories are kept for provenance but hidden: get, update and delete return 404, and list only returns them with `status=archived`.
- **`last_accessed_at`** is set when a memory is fetched by ID, without changing `updated_at`.
- **Hypotheses vs facts.** `memory_type` distinguishes verified `fact`s from agent-generated `hypothesis`es so consumers can avoid treating unverified information as authoritative.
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

| Tool | API call | Returns |
|---|---|---|
| `remember` | `POST /memories` | The new ID, or the existing one it merged into, plus possible contradictions |
| `recall` | `POST /memories/context` | A context block that fits the token budget (no IDs) |
| `search_memories` | `POST /memories/search` | Ranked memories with IDs |
| `supersede_memory` | `POST /memories/{id}/supersede` | Old and replacement IDs |
| `forget_memory` | `DELETE /memories/{id}` | Confirmation (archived, not deleted) |
| `memory_history` | `GET /memories/{id}/history` | The version chain |

API errors (unreachable API, 404, validation) come back as MCP tool errors the model can read and act on. The server also sends instructions telling the model to `recall` at the start of a task and to `remember` durable lessons, not task progress.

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

`memoria-bench` runs two benchmarks and writes a JSON result plus a Markdown report to `benchmark-results/`. Each result records the git commit (with `-dirty` for uncommitted changes), embedder, token counter, model and every setting. By default both run the API in-process against `DATABASE_URL` in a new namespace, which is deleted afterwards (`--keep` keeps it).

```bash
uv run memoria-bench retrieval                    # real fastembed model
uv run memoria-bench retrieval --embedder hash --token-counter chars --filler 2000
uv run memoria-bench agent                        # simulated agent, memory vs no memory
LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... uv run memoria-bench agent --agent llm --repeats 3
uv run memoria-bench agent --api-url http://localhost:8000   # running API, stdio memoria-mcp per session
```

### Retrieval benchmark

A labelled set (`memoria/benchmarks/data/retrieval.json`) of 37 memories about a payments API and 20 paraphrased questions. It includes near-duplicates, outdated knowledge that was superseded or left active, unverified hypotheses, ages from today to a year old, and a second repository on the same topics. Each question is run through `search` (top k) and `context` (token budget) for `similarity`, `hybrid`, `hybrid` with `diversity` 0.3, and `recency`.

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
| recency | 0.05 | 0.23 | 0.11 | 0.14 | 0% | 0% | 25% |

Most questions have one relevant memory, so precision@5 can't exceed about 0.25. Pure similarity ranks best but returns outdated advice that was never superseded. Recency weighting and diversity remove it, at a small cost in ranking. Superseded memories never appear in any configuration.

### Coding-agent benchmark

Four multi-session scenarios (`memoria/benchmarks/scenarios.py`). Each session is a new agent session with its own MCP server on the same working copy. Later sessions need something an earlier one learned that isn't visible in the code, and hidden tests, which the agent never sees, decide success:

| Scenario | Lesson from an earlier session |
|---|---|
| `money` | Round money half-up with `round_cents`, not built-in `round` |
| `slugs` | `slugify` mangles accents; user-facing URLs use `slugify_v2` |
| `timeouts` | Timeout policy changes from 30 to 5 seconds in session 2; session 3 must use the new one |
| `errors` | Invalid input raises `InventoryError`, not `ValueError` |

Each scenario also seeds unrelated memories in the same repository and the same topics in another repository. Both conditions run every scenario: `memory` (MCP memory tools) and `no-memory` (the `--no-memory` baseline).

- **Outcomes:** task success (overall, for sessions that need an earlier lesson, and whole scenarios) and whether the visible tests pass.
- **Memory use:** recall precision (share of recalled memories that carry a needed lesson), lesson recall, whether an outdated lesson was recalled, and recalled tokens.
- **Cost:** steps, prompt and completion tokens, wall time, and memory-tool latency.

`--agent simulated` (the default) is a deterministic agent for CI and for checking the harness. It codes correctly when the task or `recall` gives it every lesson it needs, and writes the plausible wrong version otherwise. It never reads the code, so it measures whether memory delivers the lessons, not how well a model rediscovers them. `--agent llm` runs a real model through the same harness.

Simulated agent, fastembed:

| Metric | memory | no-memory |
|---|---|---|
| Task success, sessions needing an earlier lesson | 100% | 0% |
| Task success, all sessions | 100% | 56% |
| Lesson recall | 1.00 | 0.00 |
| Outdated lesson recalled | 0% | – |
| Recall precision | 0.25 | – |
| Prompt tokens per session | 8,938 | 1,842 |
| Memory tool latency p50 / p95 | 62 / 846 ms | – |

Recall precision is low because `recall` fills its 2,000-token budget with everything in a small repository, including the distractors. Most of the extra prompt tokens are the memory tool definitions, which are sent on every step. The p95 latency includes loading the embedding model on the first call.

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

# Context block that fits a token budget
curl -X POST http://localhost:8000/api/v1/memories/context \
  -H "Content-Type: application/json" \
  -d '{"query": "how do users log in?", "repository_id": "memoria", "token_budget": 500}'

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
