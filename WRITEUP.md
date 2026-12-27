# Answers you can check: an SEC filings research agent, and how I measured it

*December 2026 · [Demo video (3 minutes)](https://lnkd.in/p/gtD4uYYN) · [Code and setup](README.md)*

## The answer that passed every check and was still wrong

I built a research agent that answers questions about Apple, Microsoft and NVIDIA's annual reports, with a citation on every claim. Its first real answer looked perfect. Then I audited it against what the model had actually been given.

Three Apple claims, about memory shortages, compute capacity and cloud providers, were cited to Apple's 2026 10-K. They are true, and they really are in that filing, in passages #3, #4 and #10. But the only Apple passage the agent had retrieved was #9. The model filled in the rest from its training data and attached a citation that looked right.

Every surface check passes on an answer like that. The claim is true, and the citation names the right document. A reviewer who spot-checks the filing confirms it and moves on. The claim is still **ungrounded**: nothing the system retrieved supports it.

That changed the project. The question stopped being "is this answer true?" and became "does the evidence the model received support it, and can a program check that?" The rest of this write-up is how I built the agent so the answer to the second question is a number.

## What I built

The system answers plain-English questions over nine 10-K filings: Apple, Microsoft and NVIDIA, three fiscal years each. They are split into 641 passages ("chunks").

1. **Clean corpus.** The first chunk of every filing turned out to be XBRL markup: accounting tags, no prose. I measured it before fixing it, found my first heuristic was also flagging real financial tables, and cut the markup at parse time instead. That removed about 15% of the embedding cost and a source of retrieval noise.
2. **Hybrid search.** Each query runs two searches: by meaning, with Voyage embeddings in Postgres with pgvector, and by keyword, with Postgres full-text search. Reciprocal rank fusion merges the two into a top 20.
3. **Reranking.** A Voyage cross-encoder rereads those 20 against the question and keeps the best 5.
4. **The agent.** Claude gets search as a tool. It decides what to search for, often searches more than once for comparisons, and must cite every claim.

On a 30-question golden set (24 answerable questions plus 6 that the filings can't answer), retrieval finds the labelled passage in the top five 66.7% of the time (MRR 0.518). That figure hides a split: 83% for well-specified questions and 50% for vague ones.

## Citations a program can check

A citation like "Apple 10-K, 2026" points at a 250,000-character document. Checking it means a person reading the filing, so in practice nobody checks.

So every citation names the exact passage: company, filing date and chunk number, for example `[NVDA 2026-02-25 #9]`. A parser turns that into a database key, fetches the passage, and anything downstream can compare the claim with the text the model actually received.

It sounds like a formatting detail. It is what makes the rest of this project possible: groundedness evaluation, CI gates and spot checks all depend on it.

## Measuring groundedness

The headline metric is the share of claims that the cited passages actually support. For each of the 24 answerable golden questions:

1. Run the full agent: search, answer, cite.
2. Split the answer into individual factual claims (about 700 across the set).
3. Parse each claim's citations and fetch those exact passages from Postgres.
4. Ask a separate Claude judge one narrow question: does this cited text, on its own, support this claim?

A claim with no citation, or a citation to a passage that doesn't exist, fails. The judge never asks whether a claim is true, only whether the evidence supports it. That is exactly the check the Apple answer in the opening would have failed.

## Judging the judge

An LLM judge is only useful if it agrees with a careful human, so I hand-labelled a balanced sample of 50 claims and compared. The first run agreed only 74% of the time (Cohen's κ 0.48), and the groundedness score was 81.8%.

The easy conclusion was "the judge is bad". Instead I read all 13 disagreements one by one. Eleven weren't judge errors. My citation parser had failed to attach the right passages: citations at the end of a list, grouped forms like `#4, #7`, and one citation covering a whole table. The judge was being handed incomplete evidence and correctly said it didn't support the claim.

One parser bug was producing most of the apparent judge errors. Fixing it, and changing nothing about the judge:

| Metric | Run 1 | Run 2 |
| --- | --- | --- |
| Groundedness (strict) | 81.8% (589/720) | 89.0% (612/688) |
| Judge agreement with my labels | 74% | 98% |
| Cohen's κ | 0.48 | 0.96 |
| Judge false positives | 0 | 0 |

Run 2 was validated on a fresh 50-claim sample, not the one I debugged with. The lesson I'd pass on: when you validate an evaluator, read the disagreements individually. A low κ can be telling you about the harness around the judge, not the judge.

## The number I didn't report

Before fixing the parser, my manual review supported a much better headline. Strip out the claims I had diagnosed as parsing artefacts and groundedness was 95.6%, 14 points higher.

I didn't report it. A score produced by hand-removing failures is exactly the number a sceptical reviewer discounts, and they'd be right to. I fixed the bug and re-ran, so 89.0% stands on its own.

There is a second reason to trust 89.0%. Across two independent 50-claim samples, the judge never marked an unsupported claim as supported. Its errors run in one direction only, so 89.0% is a **lower bound** on groundedness, not a point estimate.

The metrics also separated two failure modes that would otherwise look like one quality problem. Vague questions cut retrieval sharply (50% vs 83% Hit@5) but didn't touch groundedness (90.1% vs 89.6%). Vague phrasing makes the right evidence harder to *find*. It doesn't make the model less *faithful* to what it found.

## Answer quality as a build check

A prompt change that makes answers worse should fail the build, like a broken unit test. On every push, GitHub Actions starts a throwaway pgvector database, rebuilds the index from scratch and grades the system:

| Gate | Fails below | Baseline |
| --- | --- | --- |
| Retrieval Hit@5 | 0.625 | 0.667 |
| Retrieval MRR | 0.48 | 0.518 |
| Groundedness (strict) | 85% | 89.0% |

The thresholds come from measured baselines with deliberate headroom: one retrieval miss still passes, and so does normal LLM run-to-run variance. Every run uploads the per-claim audit, so a red build can be diagnosed, not just seen.

Wiring it up found two bugs my laptop was hiding:

- **An empty keyword index.** I had built the full-text column by hand during development, and the indexing script never built it. On a fresh database, keyword search would have silently searched nothing. CI starts from nothing, so it would have caught this every time.
- **An eval that passes without running.** The groundedness script resumes from its results file so it survives interruptions. Pointed at the committed results, it would have skipped all 24 questions and reprinted the old 89%: a green build that measured nothing. CI now always writes to a fresh file.

The groundedness eval costs real API credit, a few dollars a run, so it only runs when a change can affect answers: the agent, retrieval, the parser, the golden set or dependencies. The cheap retrieval checks run on every push.

## Running it like a real service

**Tracing.** Every request is traced with OpenTelemetry into Arize Phoenix. In one traced answer to the H20 question, Claude took 5.3 of the 8.1 seconds, and its final call read 8,944 input tokens, almost all of them retrieved passages. Search was not the bottleneck. The levers for both latency and cost are generation and how much context I send.

**One retriever, four interfaces.** The same `search()` function serves the agent, a FastAPI `/ask` endpoint, the CI evals and an MCP server. That means Claude Code can search the filings directly, and the retrieval gate in CI covers every interface at once.

The first real MCP session asked Claude Code to compare supply-chain risk at Apple and NVIDIA. I checked all 16 citations against the database, and every one held up. One claim was still wrong: it said Apple "now" mentions U.S. sourcing, but the previous year's filing already said so. The fact was grounded; the *change* was invented.

I expected my judge to miss that, since it only sees the cited passage. I tested it instead (four versions of the claim, three runs each), and it rejected the false "now" every time. The test found a different bug: the parser dropped citations that span several filings in one bracket, which is exactly how a claim about change over time cites its evidence. I fixed the parser, with regression tests, and confirmed the scores on all 24 saved answers came out byte-for-byte the same.

**Knowing what isn't there.** Asked to compare Apple's and Microsoft's 2013 turnover, the agent replies that 2013 isn't in the indexed filings. It doesn't answer from memory. It refuses by reading the filing dates on what it retrieved, not because a score fell below a threshold. That matched an earlier finding: none of the three abstention thresholds I tested in the retriever separated answerable from unanswerable questions cleanly.

**Hosting.** The index runs on Supabase Postgres with pgvector, over TLS that verifies the server certificate. Retrieval scores on Supabase match the local database exactly. The API runs in Docker, but I deliberately didn't expose `/ask` publicly: every call spends Claude credits.

## What I learned, and what's next

- **"True" and "grounded" are different questions.** A RAG system has to answer the second one, and that needs citations a program can resolve.
- **Validate the evaluator, not just the system.** Both of my biggest bugs were in the harness around the judge, and only reading disagreements one by one surfaced them.
- **Know which way your metric errs.** A judge with zero false positives makes the score a floor, which is a stronger claim than a bare percentage.
- **Test your predictions about your own tools.** I expected the judge to miss the false "now" claim, and I expected reranker scores to make a clean abstention threshold. Both predictions were wrong, and each test taught me more than the prediction would have.

Version 2 builds on this baseline, and every change gets measured against the same golden set:

1. **Cheaper and better retrieval:** prompt caching, contextual retrieval (a short summary of the surrounding document attached to each chunk before embedding), and section tags so a query can target, say, risk factors.
2. **A financial data analyst:** structured XBRL financials in SQL, a query tool for the agent, and charts, so numeric questions are computed rather than read from prose.
3. **A web app:** upload your own documents, with login and usage limits. The SEC set stays the evaluated benchmark.

## Links

- Code, results and setup: [github.com/puneeth36/sec-research](https://github.com/puneeth36/sec-research)
- A CI run with all quality gates passing: [GitHub Actions run](https://github.com/puneeth36/sec-research/actions/runs/52069502984)
- Demo video (3 minutes): [watch on LinkedIn](https://lnkd.in/p/gtD4uYYN)

Stack: Python, Claude (agent and judge), Voyage embeddings and reranker, Postgres with pgvector and full-text search, FastAPI, MCP, Arize Phoenix with OpenTelemetry, Docker, Supabase, GitHub Actions.
