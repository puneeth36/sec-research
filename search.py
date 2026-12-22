import pg8000.native
import voyageai
import os
from dotenv import load_dotenv


RRF_K = 60
CANDIDATE_LIMIT = 20
RESULT_LIMIT = 5


def reciprocal_rank_fusion(vector_rows, keyword_rows):
    scores = {}
    chunks = {}
    ranks = {}
    for source, rows in (("vector", vector_rows), ("keyword", keyword_rows)):
        for rank, row in enumerate(rows, start=1):
            key = tuple(row[:3])
            chunks[key] = row[:4]
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
            ranks.setdefault(key, {})[source] = rank

    ordered_keys = sorted(
        scores,
        key=lambda key: (-scores[key], key[0], key[1], key[2]),
    )
    return [
        {
            "ticker": key[0],
            "filing_date": key[1],
            "chunk_index": key[2],
            "text": chunks[key][3],
            "rrf_score": scores[key],
            "vector_rank": ranks[key].get("vector"),
            "keyword_rank": ranks[key].get("keyword"),
            "rrf_rank": rank,
        }
        for rank, key in enumerate(ordered_keys, start=1)
    ]


def search(query, top_k=5, *, ticker=None, client=None, connection=None):
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if ticker is not None and ticker not in {"AAPL", "MSFT", "NVDA"}:
        raise ValueError("ticker must be one of AAPL, MSFT, or NVDA")

    owns_connection = connection is None
    if client is None:
        load_dotenv()
        client = voyageai.Client()
    if owns_connection:
        connection = pg8000.native.Connection(
            user="postgres",
            password=os.environ["PGPASSWORD"],
            host="localhost",
            port=5432,
            database="postgres",
        )

    try:
        query_embedding = client.embed(
            [query],
            model="voyage-3",
            input_type="query",
        ).embeddings[0]
        ticker_clause = "AND ticker = :ticker" if ticker else ""
        vector_params = {"q": str(query_embedding)}
        keyword_params = {"q": query}
        if ticker:
            vector_params["ticker"] = ticker
            keyword_params["ticker"] = ticker

        vector_rows = connection.run(f"""
            SELECT ticker, filing_date, chunk_index, text,
                   embedding <=> :q AS score
            FROM chunks
            WHERE TRUE {ticker_clause}
            ORDER BY score
            LIMIT 20
        """, **vector_params)
        keyword_rows = connection.run(f"""
            SELECT ticker, filing_date, chunk_index, text,
                   ts_rank(tsv, plainto_tsquery('english', :q)) AS score
            FROM chunks
            WHERE tsv @@ plainto_tsquery('english', :q) {ticker_clause}
            ORDER BY score DESC
            LIMIT 20
        """, **keyword_params)
        keyword_match_count = connection.run(f"""
            SELECT COUNT(*)
            FROM chunks
            WHERE tsv @@ plainto_tsquery('english', :q) {ticker_clause}
        """, **keyword_params)[0][0]
        candidates = reciprocal_rank_fusion(vector_rows, keyword_rows)[:CANDIDATE_LIMIT]
        if not candidates:
            return []

        reranked = client.rerank(
            query,
            [candidate["text"] for candidate in candidates],
            model="rerank-2",
            top_k=min(top_k, len(candidates)),
        )
        results = []
        for rank, result in enumerate(reranked.results, start=1):
            candidate = candidates[result.index].copy()
            candidate["rerank_rank"] = rank
            candidate["relevance_score"] = result.relevance_score
            candidate["keyword_match_count"] = keyword_match_count
            results.append(candidate)
        return results
    finally:
        if owns_connection:
            connection.close()


def main():
    load_dotenv()
    client = voyageai.Client()
    connection = pg8000.native.Connection(
        user="postgres",
        password=os.environ["PGPASSWORD"],
        host="localhost",
        port=5432,
        database="postgres",
    )
    queries = [
        "supply chain risk",
        "artificial intelligence investment",
        "what is the capital of France",
    ]
    try:
        for query in queries:
            print(f"\nQUERY: {query}")
            for result in search(query, client=client, connection=connection):
                print(
                    f"{result['rerank_rank']}. {result['ticker']} {result['filing_date']} "
                    f"chunk {result['chunk_index']} "
                    f"relevance={result['relevance_score']:.4f} "
                    f"old_rrf_rank={result['rrf_rank']}"
                )
                print(f"   {result['text'][:180]}")
    finally:
        connection.close()


if __name__ == "__main__":
    main()
