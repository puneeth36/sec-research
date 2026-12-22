import json
import os

import pg8000.native
import voyageai
from dotenv import load_dotenv


load_dotenv()

conn = pg8000.native.Connection(
    user="postgres",
    password=os.environ["PGPASSWORD"],
    host="localhost",
    port=5432,
    database="postgres",
)

conn.run("CREATE EXTENSION IF NOT EXISTS vector")
conn.run("""
    CREATE TABLE IF NOT EXISTS chunks (
        id SERIAL PRIMARY KEY,
        ticker TEXT NOT NULL,
        filing_date DATE NOT NULL,
        chunk_index INT NOT NULL,
        text TEXT NOT NULL,
        embedding vector(1024)
    )
""")
# Full-text search column used by search.py's keyword retriever.
conn.run("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector")
conn.run("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")

vo = voyageai.Client()

with open("chunks.jsonl", "r", encoding="utf-8") as chunks_file:
    chunks = [json.loads(line) for line in chunks_file if line.strip()]

batch_size = 64
batch_count = (len(chunks) + batch_size - 1) // batch_size
conn.run("TRUNCATE chunks")
conn.run("COMMIT")
inserted_count = 0

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    result = vo.embed(
        [chunk["text"] for chunk in batch],
        model="voyage-3",
        input_type="document",
    )

    if len(result.embeddings) != len(batch):
        raise RuntimeError(
            f"Expected {len(batch)} embeddings, got {len(result.embeddings)}"
        )
    if any(len(embedding) != 1024 for embedding in result.embeddings):
        raise RuntimeError("Expected all embeddings to have 1024 dimensions")

    conn.run("BEGIN")
    try:
        for chunk, embedding in zip(batch, result.embeddings):
            conn.run(
                "INSERT INTO chunks (ticker, filing_date, chunk_index, text, embedding) "
                "VALUES (:ticker, :date, :idx, :text, :emb)",
                ticker=chunk["ticker"],
                date=chunk["filing_date"],
                idx=chunk["index"],
                text=chunk["text"],
                emb=str(embedding),
            )
        conn.run("COMMIT")
    except Exception:
        conn.run("ROLLBACK")
        raise

    inserted_count += len(batch)
    print(f"Batch {i // batch_size + 1}/{batch_count}: {inserted_count} rows inserted")

conn.run("UPDATE chunks SET tsv = to_tsvector('english', text)")
conn.run("COMMIT")

row_count = conn.run("SELECT COUNT(*) FROM chunks")
print(row_count)

conn.close()
