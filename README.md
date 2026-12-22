# SEC Filings Research Agent

A research assistant over SEC 10-K filings. Ask a question in plain English, for example *"How has Apple's supply-chain risk language changed over three years?"*, and get an answer with citations to the exact passages.

It is paired with an evaluation harness that measures **retrieval precision**, **answer groundedness** and **judge agreement**.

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
| `evaluate.py` | Retrieval metrics (Hit@k, Precision@k, MRR, ±1-chunk tolerant) |
| `groundedness_eval.py` | Claim-level groundedness scoring with an LLM judge |
| `golden_set.jsonl` | 30 questions: 12 well-specified, 12 vague, 6 unanswerable controls |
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
pip install anthropic voyageai pg8000 python-dotenv pydantic requests beautifulsoup4 lxml tiktoken
```

Create a `.env` file in the project root. Never commit it; it is already in `.gitignore`.

```
ANTHROPIC_API_KEY=your-anthropic-key
VOYAGE_API_KEY=your-voyage-key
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

## Roadmap

- [x] Corpus, parsing and chunking
- [x] Hybrid retrieval with reranking
- [x] Tool-calling agent with verifiable citations
- [x] Retrieval and groundedness evals, with the judge validated against human labels
- [ ] `POST /ask` endpoint in a FastAPI service
- [ ] Evals in CI (GitHub Actions): fail the build if groundedness or Hit@5 regresses
- [ ] Tracing with Arize Phoenix
- [ ] Retriever exposed as an MCP server
- [ ] Hosted deployment (Supabase) and demo

## Open questions

- An abstention threshold, or a clarification step, for unanswerable or ambiguous questions.
- Categorising the 76 claims that still fail: comparative, framing, or truly ungrounded.
- Cross-document questions with several evidence chunks, so that Recall@5 becomes meaningful.
- Whether one claim should be able to cite two filings, for year-over-year comparisons.
