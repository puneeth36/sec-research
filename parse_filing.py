import argparse
import re
from pathlib import Path

from bs4 import BeautifulSoup


def parse_filing(filing_path: Path) -> Path:
	soup = BeautifulSoup(filing_path.read_bytes(), "lxml-xml")
	text = re.sub(r"\s+", " ", soup.get_text(separator=" ", strip=True))
	document_start = re.search(
		r"UNITED STATES\s+SECURITIES AND EXCHANGE COMMISSION",
		text,
		re.IGNORECASE,
	)
	if document_start is None:
		raise ValueError(f"Could not find the document cover marker in {filing_path}")
	text = text[document_start.start():]
	positions = [match.start() for match in re.finditer(r"Item 1A", text, re.IGNORECASE)]

	text_path = filing_path.with_suffix(".txt")
	text_path.write_text(text, encoding="utf-8")
	print(f"{len(text)} characters: {text_path}")
	print(f"Item 1A positions: {positions}")
	return text_path


def main() -> None:
	parser = argparse.ArgumentParser(description="Extract clean text from an SEC filing HTML file.")
	parser.add_argument("filing", type=Path, nargs="?", help="Path to the filing HTML")
	args = parser.parse_args()
	if args.filing:
		parse_filing(args.filing)
		return

	for htm_path in Path("filings").glob("*.htm"):
		txt_path = htm_path.with_suffix(".txt")
		if txt_path.exists():
			continue
		parse_filing(htm_path)


if __name__ == "__main__":
	main()