import json
import os

import anthropic
import voyageai
from dotenv import load_dotenv

from db import connect
from search import search
from tracing import AGENT, TOOL, set_io, setup_tracing, span_kind, tracer


MAX_ITERATIONS = 12
DEFAULT_MODEL = "claude-sonnet-5-5"
SYSTEM_PROMPT = (
    "Answer SEC filing questions using only passages returned by search_filings. "
    "Every factual claim must end with a citation in the exact format "
    "[TICKER YYYY-MM-DD #N], where N is the chunk_index from the supporting tool "
    "result. For example: [MSFT 2026-07-29 #20]. Cite all introductions, comparisons, "
    "summaries, and conclusions as well as detail bullets. Cite only chunks returned "
    "by the tool. State only what appears in those retrieved passages; do not add "
    "background knowledge about these companies, even if you are confident it is "
    "correct. If the retrieved passages do not cover part of the question, explicitly "
    "say that the passages do not establish it rather than filling the gap from memory. "
    "A claim that something changed, is new, or was dropped compares filings, so cite "
    "a passage from each filing compared, in one bracket, e.g. "
    "[AAPL 2025-10-31 #8; 2026-11-03 #9]. Search each year you compare; if you have "
    "no passage from one of them, say the comparison is not established. Saying that "
    "something did not change is a comparison too: say it only when you have the "
    "relevant passage from each year. Not finding a difference in the passages you "
    "retrieved does not show there is none, so say what the passages do and don't "
    "cover. The opening summary sentence of an answer needs citations like any other "
    "claim. After a table, cite its sources on a line starting 'Sources:'."
)

tools = [{
    "name": "search_filings",
    "description": (
        "Search SEC 10-K filings from Apple, Microsoft, and NVIDIA "
        "(three fiscal years each). Returns relevant passages with "
        "company, filing date, and relevance score. "
        "Use a specific, well-formed query; vague queries retrieve poorly. "
        "When known, name the company, filing year, and topic."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A specific question about information in the indexed SEC 10-K filings.",
            },
            "ticker": {
                "type": "string",
                "description": "Optional: AAPL, MSFT, or NVDA to restrict the search",
            },
        },
        "required": ["query"],
    },
}]


def dispatch_tool(name, tool_input, voyage_client, connection):
    if name != "search_filings":
        return json.dumps({"error": f"Unknown tool: {name}"})

    results = search(
        tool_input["query"],
        top_k=5,
        ticker=tool_input.get("ticker"),
        client=voyage_client,
        connection=connection,
    )
    payload = [
        {
            "ticker": result["ticker"],
            "date": result["filing_date"].isoformat(),
            "chunk_index": result["chunk_index"],
            "score": result["relevance_score"],
            "text": result["text"],
        }
        for result in results
    ]
    return json.dumps(payload, ensure_ascii=False)


def run_agent(question):
    """Return only the answer text (used by the CLI and groundedness_eval.py)."""
    return run_agent_with_trace(question)["answer"]


def run_agent_with_trace(question):
    """Return {"answer": str, "tool_calls": [{"name", "query", "ticker"}, ...]}.

    With PHOENIX_TRACING=1, each run is one trace in Phoenix (see tracing.py).
    """
    load_dotenv()
    setup_tracing()
    with tracer.start_as_current_span("agent.run", attributes=span_kind(AGENT)) as span:
        set_io(span, input_value=question)
        result = _run_agent(question)
        set_io(span, output_value=result["answer"])
        span.set_attribute("agent.tool_call_count", len(result["tool_calls"]))
        return result


def _run_agent(question):
    claude = anthropic.Anthropic()
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
    voyage_client = voyageai.Client()
    connection = connect()
    messages = [{"role": "user", "content": question}]
    tool_calls = []

    try:
        for _ in range(MAX_ITERATIONS):
            response = claude.messages.create(
                model=model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                answer = "\n".join(
                    block.text
                    for block in response.content
                    if block.type == "text"
                )
                return {"answer": answer, "tool_calls": tool_calls}

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(
                    f"Tool call: {block.name} "
                    f"query={block.input.get('query')!r} "
                    f"ticker={block.input.get('ticker') or 'all'}",
                    flush=True,
                )
                tool_calls.append({
                    "name": block.name,
                    "query": block.input.get("query"),
                    "ticker": block.input.get("ticker"),
                })
                with tracer.start_as_current_span(block.name, attributes=span_kind(TOOL)) as tool_span:
                    tool_span.set_attribute("tool.name", block.name)
                    set_io(tool_span, input_value=dict(block.input))
                    try:
                        result = dispatch_tool(
                            block.name,
                            block.input,
                            voyage_client,
                            connection,
                        )
                    except Exception as error:
                        result = json.dumps({"error": str(error)})
                        tool_span.record_exception(error)
                    set_io(tool_span, output_value=result)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
            messages.append({"role": "user", "content": tool_results})

        return {
            "answer": f"Stopped after reaching the {MAX_ITERATIONS}-turn tool-use limit.",
            "tool_calls": tool_calls,
        }
    finally:
        connection.close()


if __name__ == "__main__":
    question = input("Ask a question about the SEC filings: ")
    print(run_agent(question))
