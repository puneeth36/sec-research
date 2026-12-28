# SEC Filings Research Agent

[![Evals](https://github.com/puneeth36/sec-research/actions/workflows/evals.yml/badge.svg)](https://github.com/puneeth36/sec-research/actions/workflows/evals.yml)

A research assistant over SEC 10-K filings. Ask a question in plain English, for example *"How has Apple's supply-chain risk language changed over three years?"*, and get an answer with citations to the exact passages.

It is paired with an evaluation harness that measures **retrieval precision**, **answer groundedness** and **judge agreement**.

**Demo (3 minutes):** [watch on LinkedIn](https://lnkd.in/p/gtD4uYYN) · **Write-up:** [how it was built and measured](WRITEUP.md)

## Results

| Metric | Value |
| --- | --- |
| Retrieval Hit@5 (24 answerable questions) | **66.7%** (83.3% well-specified, 50.0% vague) |
| Retrieval MRR | **0.518** |
| Groundedness (strict) | **89.0%** (612 / 688 claims) |
| LLM judge vs. human labels | **98% agreement, Cohen's κ = 0.96** |
| Judge false positives | **0** across two independent 50-claim samples |

The judge never marked an unsupported claim as supported, so **89.0% is a lower bound**, not a point estimate.

### Key findings

- **Vague questions hurt retrieval, not faithfulness.** Well-specified and vague questions differ by 33 points on Hit@5, but have nearly identical groundedness (89.6% vs 90.1%). These are two separate failure modes.
- **"True and correctly cited" is not the same as "grounded".** Early agent answers made claims that are true and cited to the right filing, but that came from training knowledge rather than the retrieved chunks. Citations therefore include the chunk index (`[AAPL 2026-11-03 #9]`), so each one can be checked mechanically against what was actually retrieved.
- **Validating the judge found a bug in the harness.** Judge agreement started at κ = 0.48. Reading the disagreements showed the citation parser was dropping grouped, list and table citations. Fixing the parser, not the judge, raised agreement to κ = 0.96.
- **No retrieval-level abstention signal works reliably yet.** Cosine distance, reranker score and keyword-match count were each tested. None cleanly separates answerable questions from unanswerable ones, which points to abstention and clarification living in the agent.

## Evals in CI

Every push runs the golden set through GitHub Actions ([`.github/workflows/evals.yml`](.github/workflows/evals.yml)). If quality drops, the build fails. A prompt or retrieval change that makes answers worse breaks the build the same way a failing unit test would.

| Gate | Runs on | Baseline | Fails below |
| --- | --- | --- | --- |
| Retrieval Hit@5 (strict) | every push | 0.667 | 0.625 |
| Retrieval MRR (strict) | every push | 0.518 | 0.48 |
| Groundedness (claims supported by retrieved chunks) | push to `main` that changes a file able to affect answers (`agent.py`, `search.py`, `index.py`, `citations.py`, `groundedness_eval.py`, `golden_set.jsonl`, `chunks.jsonl`, `requirements.txt`); manual runs | 89.0% | 85% |

The workflow starts a throwaway pgvector container, rebuilds the index from `chunks.jsonl`, and runs `evaluate.py` and `groundedness_eval.py` with threshold flags. Results appear in the job summary, and the per-claim groundedness audit is uploaded as an artifact. The thresholds allow for one retrieval miss and normal LLM variance. Citation parser tests also run on every push. The groundedness eval calls Claude for every golden question (a few dollars per run), so changes that cannot affect answers, such as `db.py`, `tracing.py`, `mcp_server.py`, `api.py`, Docker files or docs, skip it; use **Run workflow** to run it on demand.

## How it works

```
EDGAR ──▶ fetch ──▶ parse ──▶ chunk ──▶ embed + index (Postgres / pgvector)
                                                  │
              question ──▶ Claude agent ──▶ search_filings tool
                                                  │
                         vector search ─┐
                                        ├─▶ Reciprocal Rank Fusion ─▶ Voyage rerank-2 ─▶ top 5
                     keyword search ────┘
                                                  │
                                 answer with [TICKER DATE #chunk] citations
```

- **Corpus:** 9 10-K filings: Apple, Microsoft and NVIDIA, three years each.
- **Chunking:** 1,000-token windows with 150-token overlap, plus metadata (ticker, filing date, chunk index). XBRL noise is stripped at parse time, leaving 641 clean chunks.
- **Embeddings:** `voyage-3` (1,024 dimensions) stored in pgvector.
- **Hybrid search:** pgvector cosine distance plus Postgres full-text search (`tsvector`, GIN index), fused with RRF (`1/(60+rank)`).
- **Reranking:** Voyage `rerank-2` narrows the top 20 fused candidates to the top 5.
- **Agent:** Claude with tool use and an iteration cap of 10. For cross-company questions it issues ticker-filtered searches and rewrites queries on its own.
- **Groundedness eval:** splits each answer into claims, parses the citations, fetches each cited chunk and asks a separate Claude judge whether the cited text alone supports the claim.

## Project layout

| File | Purpose |
| --- | --- |
| `fetch_filings.py` | EDGAR client: CIK lookup, submissions API, 10-K filter, rate-limited downloads |
| `parse_filing.py` | HTML to clean text (BeautifulSoup), XBRL prefix removal |
| `chunk.py` | Token-window chunker, writes `chunks.jsonl` |
| `index.py` | Creates the pgvector table, embeds and stores chunks |
| `search.py` | Vector, keyword, RRF and rerank retrieval |
| `agent.py` | Tool-calling research agent with citations |
| `api.py` | FastAPI service: `POST /ask`, `GET /health` |
| `db.py` | Postgres connection, configured from `PG*` environment variables |
| `Dockerfile`, `compose.yaml` | Container image for the agent, API and evals; local compose setup |
| `tracing.py` | Optional OpenTelemetry tracing to Arize Phoenix |
| `mcp_server.py` | MCP server (stdio) exposing the retriever to Claude Code or any MCP client |
| `evaluate.py` | Retrieval metrics (Hit@k, Precision@k, MRR, ±1-chunk tolerant) |
| `groundedness_eval.py` | Claim-level groundedness scoring with an LLM judge |
| `citations.py` | Citation parser shared by the API and the groundedness eval |
| `test_citations.py` | Parser tests, run in CI on every push (`python test_citations.py`) |
| `test_claim_units.py` | Tests for splitting answers into claims and attaching citations (tables, source notes), run in CI on every push |
| `golden_set.jsonl` | 36 questions: 12 well-specified, 12 vague, 6 unanswerable controls, and 6 change-over-time questions whose evidence spans two or three filings (reported separately, not gated yet) |
| `baseline_results.txt` | Retrieval results at each pipeline stage |
| `groundedness_results*.jsonl` | Groundedness runs (the `_pre_*` files are earlier runs, kept for comparison) |
| `groundedness_manual_audit*.jsonl` | Hand labels used to validate the judge |

## Running it

### Prerequisites

- Python 3.14
- Docker
- An [Anthropic API key](https://console.anthropic.com/) and a [Voyage AI API key](https://www.voyageai.com/)

### Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root. Never commit it; it is already in `.gitignore`.

```
ANTHROPIC_API_KEY=your-anthropic-key
VOYAGE_API_KEY=your-voyage-key
PGPASSWORD=the-postgres-password-you-choose-below
# SEC requires a contact name and email in the User-Agent
SEC_USER_AGENT=Your Name your-email@example.com
# Optional: Postgres location, defaults shown
# PGHOST=localhost
# PGPORT=5432
# PGUSER=postgres
# PGDATABASE=postgres
# Optional: override the default Claude model
# ANTHROPIC_MODEL=
```

Start Postgres with pgvector:

```bash
docker run --name sec-pg -e POSTGRES_PASSWORD=choose-a-password -p 5432:5432 -d pgvector/pgvector:pg16
```

### Build the index

```bash
python fetch_filings.py     # download 10-K filings into filings/
python parse_filing.py      # extract clean text
python chunk.py             # write chunks.jsonl (--chunk-size 1000 --overlap 150)
python index.py             # embed and load into Postgres
```

### Use it

```bash
python search.py            # run retrieval queries
python agent.py             # ask the agent a question
python evaluate.py          # retrieval metrics against the golden set
python groundedness_eval.py # groundedness scoring
```

### API

```bash
uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs for interactive docs, or call it directly:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do Apple, Microsoft and NVIDIA each describe supply chain risk?"}'
```

### Run with Docker

The agent and API also run in a container, useful where native Python packages are blocked (for example by Windows Smart App Control) and the basis for deployment. The image contains code and data only; keys come from `.env` at run time, and `.dockerignore` is an allowlist so `.env` can never be copied in.

```bash
docker build -t sec-research .
docker compose up -d                          # API on http://127.0.0.1:8000, talks to sec-pg via host.docker.internal
docker compose run --rm api python agent.py   # ask the agent from the terminal
docker compose down
```

### Hosted database (Supabase)

The index also runs on a hosted [Supabase](https://supabase.com) Postgres with pgvector; the API runs in Docker against it. Retrieval on Supabase matches the local database exactly (Hit@5 0.667, MRR 0.518).

1. Create a Supabase project and enable the `vector` extension (Database → Extensions).
2. From **Connect**, use the **Session pooler** (IPv4; the direct connection is IPv6-only on the free plan, and transaction mode does not support prepared statements).
3. Download the CA certificate (Database Settings → SSL Configuration) and save it as `supabase-ca.crt` in the project root.
4. Create `.env.supabase` (gitignored, like every `.env.*` file):

   ```
   PGHOST=aws-0-<region>.pooler.supabase.com
   PGPORT=5432
   PGUSER=postgres.<project-ref>
   PGDATABASE=postgres
   PGPASSWORD=<database password>
   PGSSLMODE=verify-full
   ```

5. Load the index and start the API:

   ```bash
   docker build -t sec-research .
   docker compose --profile supabase run --rm api-supabase python index.py   # embeds and loads 641 chunks
   docker compose --profile supabase up -d api-supabase                      # API on http://127.0.0.1:8001
   ```

`PGSSLMODE=verify-full` checks the server certificate against `supabase-ca.crt` and the host name before the password is sent; `require` would encrypt without checking who the server is.

### Tracing (optional)

Every agent run can be traced to [Arize Phoenix](https://github.com/Arize-ai/phoenix): Claude calls with token counts, each `search_filings` call, and the retrieval stages inside it (query embedding, vector search, keyword search, rerank), plus the five chunks returned with their scores.

```bash
docker run -d --name phoenix -e PHOENIX_ENABLE_AUTH=false \
  -p 127.0.0.1:6006:6006 arizephoenix/phoenix:latest
```

Add `PHOENIX_TRACING=1` to `.env`, run the agent or the API, and open http://localhost:6006 (project `sec-research`). Tracing is off by default, so CI and normal runs are unaffected. Set `PHOENIX_COLLECTOR_ENDPOINT` to send traces somewhere other than `http://localhost:6006/v1/traces`.

### API response

The response contains `answer` (text with inline citations), `citations` (a list of `{ticker, filing_date, chunk_index}`) and `tool_calls` (each search the agent ran). Questions shorter than 10 characters return 422. A failure in Claude, Voyage or Postgres returns 502.

### MCP server

`mcp_server.py` exposes the retriever as an [MCP](https://modelcontextprotocol.io) server, so Claude Code (or any MCP client) can search the filings directly, with no agent loop in between. It has three read-only tools:

| Tool | What it does |
|---|---|
| `search_filings(query, ticker?, top_k?)` | Hybrid search + rerank; returns passages with a ready-made citation such as `[MSFT 2026-07-29 #20]`, the relevance score and the text |
| `get_chunk(ticker, filing_date, chunk_index)` | Full text of one chunk, to check a citation |
| `list_filings()` | The indexed companies, filing dates and chunk counts |

Register it with Claude Code (use absolute paths; on macOS/Linux the interpreter is `.venv/bin/python`):

```bash
claude mcp add sec-filings -- /path/to/sec-research/.venv/Scripts/python.exe /path/to/sec-research/mcp_server.py
```

Then start a new Claude Code session and ask something like "Use sec-filings to compare how Apple and NVIDIA describe supply chain risk". The server reads `.env` from its own folder, needs the same Postgres and Voyage setup as the agent, and is traced to Phoenix when `PHOENIX_TRACING=1`.

## Roadmap

- [x] Corpus, parsing and chunking
- [x] Hybrid retrieval with reranking
- [x] Tool-calling agent with verifiable citations
- [x] Retrieval and groundedness evals, with the judge validated against human labels
- [x] `POST /ask` endpoint in a FastAPI service
- [x] Evals in CI (GitHub Actions): fail the build if groundedness or Hit@5 regresses
- [x] Tracing with Arize Phoenix
- [x] Retriever exposed as an MCP server
- [x] Hosted database (Supabase), API in Docker
- [x] Demo video and write-up

## Open questions

- An abstention threshold, or a clarification step, for unanswerable or ambiguous questions.
- Categorising the 76 claims that still fail: comparative, framing, or truly ungrounded.
- Cross-document questions with several evidence chunks, so that Recall@5 becomes meaningful.
- Whether one claim should be able to cite two filings, for year-over-year comparisons.
