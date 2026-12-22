import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from tiktoken import Encoding, get_encoding


@dataclass(frozen=True)
class Chunk:
	source: str
	ticker: str
	filing_date: str
	index: int
	start_token: int
	end_token: int
	text: str


def chunk_filing(
	filing_path: Path,
	encoding: Encoding,
	chunk_size: int,
	overlap: int,
) -> list[Chunk]:
	token_ids = encoding.encode(filing_path.read_text(encoding="utf-8"))
	ticker, filing_date = filing_path.stem.rsplit("_", 1)
	step = chunk_size - overlap
	chunks = []
	for index, start_token in enumerate(range(0, len(token_ids), step)):
		end_token = min(start_token + chunk_size, len(token_ids))
		chunks.append(Chunk(
			source=filing_path.name,
			ticker=ticker,
			filing_date=filing_date,
			index=index,
			start_token=start_token,
			end_token=end_token,
			text=encoding.decode(token_ids[start_token:end_token]),
		))
	return chunks


def main() -> None:
	parser = argparse.ArgumentParser(description="Split filing text into fixed-size token chunks.")
	parser.add_argument("--chunk-size", type=int, default=1000, help="Tokens per chunk (default: 1000)")
	parser.add_argument("--overlap", type=int, default=150, help="Overlapping tokens (default: 150)")
	args = parser.parse_args()
	if args.chunk_size <= 0 or args.overlap < 0 or args.overlap >= args.chunk_size:
		parser.error("chunk size must be positive and overlap must be less than chunk size")

	encoding = get_encoding("cl100k_base")
	filing_paths = sorted(Path("filings").glob("*.txt"))
	chunks_by_file = [
		chunk_filing(path, encoding, args.chunk_size, args.overlap)
		for path in filing_paths
	]
	all_chunks = [chunk for chunks in chunks_by_file for chunk in chunks]
	output_path = Path("chunks.jsonl")
	with output_path.open("w", encoding="utf-8") as output_file:
		for chunk in all_chunks:
			output_file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
	print(f"Wrote {len(all_chunks)} chunks to {output_path}")
	print(f"Total chunks: {len(all_chunks)}")

	if chunks_by_file and chunks_by_file[len(chunks_by_file) // 2]:
		file_chunks = chunks_by_file[len(chunks_by_file) // 2]
		middle_chunk = file_chunks[len(file_chunks) // 2]
		print(
			f"\nSample chunk: {middle_chunk.source}, chunk {middle_chunk.index}, "
			f"tokens {middle_chunk.start_token}:{middle_chunk.end_token}"
		)
		print(middle_chunk.text)


if __name__ == "__main__":
	main()