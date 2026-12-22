import re

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent import run_agent_with_trace

app = FastAPI(title="SEC Filings Research Agent")

# Same format the agent is instructed to use, e.g. [MSFT 2026-07-29 #20]
# or grouped [MSFT 2026-07-29 #20, #21]. Kept in step with groundedness_eval.py.
CITATION_PATTERN = re.compile(
    r"\[(AAPL|MSFT|NVDA) (\d{4}-\d{2}-\d{2}) (#\d+(?:\s*,\s*#\d+)*)\]"
)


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
    """Unique citations in order of first appearance; grouped #N, #M are expanded."""
    seen = set()
    citations = []
    for match in CITATION_PATTERN.finditer(answer):
        ticker, filing_date, chunk_group = match.groups()
        for chunk_index in re.findall(r"#(\d+)", chunk_group):
            key = (ticker, filing_date, int(chunk_index))
            if key not in seen:
                seen.add(key)
                citations.append(
                    Citation(ticker=ticker, filing_date=filing_date, chunk_index=int(chunk_index))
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
