# Image for the agent, the /ask API and the eval scripts.
# Secrets are never baked in: pass them at run time (see compose.yaml).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY *.py golden_set.jsonl chunks.jsonl ./

# Run as a non-root user.
RUN useradd --create-home --uid 1000 app && chown app /app
USER app

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
