"""MCP server that exposes the SEC filings retriever to any MCP client.

Runs over stdio, so a client such as Claude Code starts it as a subprocess:

    claude mcp add sec-filings -- <path>/.venv/Scripts/python.exe <path>/mcp_server.py

Tools:
    search_filings  hybrid search (vector + keyword, RRF, Voyage rerank)
    get_chunk       full text of one cited chunk, to check a citation
    list_filings    which companies and filing dates are indexed

Nothing may be printed to stdout: stdout carries the MCP protocol.
"""

import os
import sys
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import voyageai
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from db import connect
from search import search
from tracing import setup_tracing

# The client may start this process from any working directory.
load_dotenv(Path(__file__).with_name(".env"))
# This server makes no Claude calls, so it skips Anthropic instrumentation.
# Tracing is optional: if it fails to start, keep serving without it.
try:
    setup_tracing(instrument_anthropic=False)
except Exception as exc:
    print(f"Tracing disabled: {type(exc).__name__}: {exc}", file=sys.stderr)

Ticker = Literal["AAPL", "MSFT", "NVDA"]
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

server = MCPServer(
    name="sec-filings",
    instructions=(
        "Search 10-K filings from Apple (AAPL), Microsoft (MSFT) and NVIDIA (NVDA), "
        "three fiscal years each. Use search_filings with a specific query, and cite "
        "passages with the 'citation' field it returns, e.g. [MSFT 2026-07-29 #20]. "
        "If no passage supports an answer, say so instead of guessing. A claim that "
        "something changed, is new or was dropped needs a cited passage from each "
        "filing compared; if one year is missing, say the comparison is not established. "
        "That includes saying something did not change: not finding a difference in "
        "the passages retrieved does not show there is none."
    ),
)

_voyage_client = None


def voyage_client():
    global _voyage_client
    if _voyage_client is None:
        _voyage_client = voyageai.Client()
    return _voyage_client



def citation(ticker, filing_date, chunk_index):
    return f"[{ticker} {filing_date.isoformat()} #{chunk_index}]"


@server.tool(annotations=READ_ONLY)
def search_filings(
    query: Annotated[str, Field(
        min_length=3,
        description="A specific question or topic, e.g. 'NVIDIA data center revenue growth fiscal 2025'.",
    )],
    ticker: Annotated[Ticker | None, Field(
        description="Optional: restrict the search to one company.",
    )] = None,
    top_k: Annotated[int, Field(ge=1, le=10, description="Number of passages to return.")] = 5,
) -> dict:
    """Search SEC 10-K filings from Apple, Microsoft and NVIDIA.

    Returns the most relevant passages, best first, each with a citation,
    the reranker's relevance score (0-1) and the passage text. Vague queries
    retrieve poorly: name the company, fiscal year and topic when known.
    """
    try:
        results = search(query, top_k=top_k, ticker=ticker, client=voyage_client())
    except Exception as exc:
        raise ToolError(f"Search failed: {type(exc).__name__}: {exc}") from exc

    return {
        "query": query,
        "ticker": ticker or "all",
        "results": [
            {
                "citation": citation(r["ticker"], r["filing_date"], r["chunk_index"]),
                "ticker": r["ticker"],
                "filing_date": r["filing_date"].isoformat(),
                "chunk_index": r["chunk_index"],
                "relevance_score": round(float(r["relevance_score"]), 4),
                "text": r["text"],
            }
            for r in results
        ],
    }


@server.tool(annotations=READ_ONLY)
def get_chunk(
    ticker: Ticker,
    filing_date: Annotated[date, Field(description="Filing date as YYYY-MM-DD.")],
    chunk_index: Annotated[int, Field(ge=0)],
) -> dict:
    """Return the full text of one chunk, e.g. to check a citation like [AAPL 2024-11-01 #8]."""
    connection = connect()
    try:
        rows = connection.run(
            """
            SELECT text FROM chunks
            WHERE ticker = :ticker AND filing_date = :filing_date AND chunk_index = :chunk_index
            """,
            ticker=ticker,
            filing_date=filing_date,
            chunk_index=chunk_index,
        )
    finally:
        connection.close()

    if not rows:
        raise ToolError(f"No chunk {citation(ticker, filing_date, chunk_index)} in the index.")
    return {
        "citation": citation(ticker, filing_date, chunk_index),
        "text": rows[0][0],
    }


@server.tool(annotations=READ_ONLY)
def list_filings() -> dict:
    """List the indexed filings: company, filing date and number of chunks."""
    connection = connect()
    try:
        rows = connection.run("""
            SELECT ticker, filing_date, COUNT(*)
            FROM chunks
            GROUP BY ticker, filing_date
            ORDER BY ticker, filing_date
        """)
    finally:
        connection.close()

    return {
        "filings": [
            {"ticker": ticker, "filing_date": filing_date.isoformat(), "chunks": count}
            for ticker, filing_date, count in rows
        ]
    }


if __name__ == "__main__":
    server.run("stdio")
