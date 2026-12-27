"""Find citations like [MSFT 2026-07-29 #20] in an answer.

Shared by groundedness_eval.py and api.py so the two can never disagree.

Accepted forms inside one pair of brackets:
    [MSFT 2026-07-29 #20]                         one chunk
    [MSFT 2026-07-29 #20, #21]                    several chunks, one filing
    [AAPL 2024-11-01 #24; 2025-10-31 #25]         several filings, same company
    [AAPL 2026-11-03 #9; NVDA 2026-02-25 #8]      several companies
"""

import re

_TICKER = r"(?:AAPL|MSFT|NVDA)"
_DATE = r"\d{4}-\d{2}-\d{2}"
_CHUNKS = r"#\d+(?:\s*,\s*#\d+)*"
# After a semicolon the ticker may be left out; it carries over from the previous part.
_PART = rf"(?:{_TICKER} )?{_DATE} {_CHUNKS}"

CITATION_PATTERN = re.compile(
    rf"\[{_TICKER} {_DATE} {_CHUNKS}(?:\s*;\s*{_PART})*\]"
)
_PART_FIELDS = re.compile(rf"(?:({_TICKER}) )?({_DATE}) ({_CHUNKS})")


def citation_keys(text):
    """Every (ticker, filing_date, chunk_index) cited in text, in order, repeats kept."""
    keys = []
    for match in CITATION_PATTERN.finditer(text):
        ticker = None
        for part in _PART_FIELDS.finditer(match.group(0)):
            ticker = part.group(1) or ticker
            filing_date = part.group(2)
            for chunk_index in re.findall(r"#(\d+)", part.group(3)):
                keys.append((ticker, filing_date, int(chunk_index)))
    return keys
