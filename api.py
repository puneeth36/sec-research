from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import run_agent_with_trace
from citations import citation_keys

app = FastAPI(title="SEC Filings Research Agent")


class AskRequest(BaseModel):
    question: str = Field(min_length=10)


class Citation(BaseModel):
    ticker: str
    filing_date: str
    chunk_index: int


class ToolCall(BaseModel):
    name: str
    query: str | None = None
    ticker: str | None = None


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCall]


def parse_citations(answer: str) -> list[Citation]:
    """Unique citations in order of first appearance; grouped forms are expanded (see citations.py)."""
    seen = set()
    citations = []
    for key in citation_keys(answer):
        if key not in seen:
            seen.add(key)
            ticker, filing_date, chunk_index = key
            citations.append(
                Citation(ticker=ticker, filing_date=filing_date, chunk_index=chunk_index)
            )
    return citations


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        result = run_agent_with_trace(request.question)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return AskResponse(
        answer=result["answer"],
        citations=parse_citations(result["answer"]),
        tool_calls=[ToolCall(**call) for call in result["tool_calls"]],
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
