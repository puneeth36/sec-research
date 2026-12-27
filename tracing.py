"""Optional OpenTelemetry tracing to Arize Phoenix.

Off by default, so CI and normal runs are unaffected. Turn it on with
PHOENIX_TRACING=1 in .env (or the environment). Traces go to
PHOENIX_COLLECTOR_ENDPOINT, default http://localhost:6006/v1/traces
(the Phoenix Docker container: docker run -d --name phoenix -p 6006:6006 arizephoenix/phoenix).

Span tree for one agent run:
    agent.run (AGENT)
    ├── Messages (LLM)            <- auto-instrumented Claude call, with tokens
    ├── search_filings (TOOL)
    │   └── search (RETRIEVER)    <- final top-k documents with rerank scores
    │       ├── embed_query (EMBEDDING)
    │       ├── vector_search / keyword_search (CHAIN)
    │       └── rerank (RERANKER)
    └── Messages (LLM) ...
"""

import json
import os

from opentelemetry import trace
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

PROJECT_NAME = "sec-research"
DEFAULT_ENDPOINT = "http://localhost:6006/v1/traces"

# A proxy tracer: a no-op until setup_tracing() installs a real provider.
tracer = trace.get_tracer(PROJECT_NAME)

_configured = False


def tracing_enabled():
    return os.getenv("PHOENIX_TRACING", "").strip().lower() in {"1", "true", "yes", "on"}


def setup_tracing(instrument_anthropic=True):
    """Install the Phoenix tracer provider once, if PHOENIX_TRACING is on.

    instrument_anthropic=False skips tracing Claude calls (and importing the
    anthropic package), for processes that make none, such as the MCP server.
    """
    global _configured
    if _configured or not tracing_enabled():
        return
    _configured = True

    from phoenix.otel import register

    provider = register(
        project_name=PROJECT_NAME,
        endpoint=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", DEFAULT_ENDPOINT),
        batch=True,
        verbose=False,
    )
    if instrument_anthropic:
        from openinference.instrumentation.anthropic import AnthropicInstrumentor

        AnthropicInstrumentor().instrument(tracer_provider=provider)


def span_kind(kind):
    return {SpanAttributes.OPENINFERENCE_SPAN_KIND: kind.value}


def set_io(span, *, input_value=None, output_value=None):
    """Record input/output; dicts and lists are stored as JSON."""
    for value, value_key, mime_key in (
        (input_value, SpanAttributes.INPUT_VALUE, SpanAttributes.INPUT_MIME_TYPE),
        (output_value, SpanAttributes.OUTPUT_VALUE, SpanAttributes.OUTPUT_MIME_TYPE),
    ):
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            span.set_attribute(value_key, json.dumps(value, ensure_ascii=False, default=str))
            span.set_attribute(mime_key, "application/json")
        else:
            span.set_attribute(value_key, str(value))
            span.set_attribute(mime_key, "text/plain")


def set_documents(span, documents, attribute=SpanAttributes.RETRIEVAL_DOCUMENTS):
    """Record retrieved chunks so Phoenix shows them as documents with scores."""
    for i, doc in enumerate(documents):
        prefix = f"{attribute}.{i}"
        span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_ID}", doc["id"])
        span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}", doc["content"])
        if doc.get("score") is not None:
            span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}", float(doc["score"]))
        if doc.get("metadata"):
            span.set_attribute(
                f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}",
                json.dumps(doc["metadata"], default=str),
            )


AGENT = OpenInferenceSpanKindValues.AGENT
CHAIN = OpenInferenceSpanKindValues.CHAIN
TOOL = OpenInferenceSpanKindValues.TOOL
RETRIEVER = OpenInferenceSpanKindValues.RETRIEVER
RERANKER = OpenInferenceSpanKindValues.RERANKER
EMBEDDING = OpenInferenceSpanKindValues.EMBEDDING
