"""Tests for the citation parser. Run with: python test_citations.py (no API keys or database needed)."""

from citations import CITATION_PATTERN, citation_keys


def test_single_chunk():
    assert citation_keys("Revenue grew [MSFT 2026-07-29 #20].") == [("MSFT", "2026-07-29", 20)]


def test_several_chunks_one_filing():
    assert citation_keys("[AAPL 2026-11-03 #7, #27]") == [
        ("AAPL", "2026-11-03", 7),
        ("AAPL", "2026-11-03", 27),
    ]


def test_several_filings_same_company():
    # The form that used to be skipped: a claim about change citing three years.
    text = "They rose from $53.0B to $56.2B to $89.7B [AAPL 2024-11-01 #24; 2025-10-31 #25; 2026-11-03 #29]."
    assert citation_keys(text) == [
        ("AAPL", "2024-11-01", 24),
        ("AAPL", "2025-10-31", 25),
        ("AAPL", "2026-11-03", 29),
    ]


def test_several_companies_and_grouped_chunks():
    assert citation_keys("[AAPL 2026-11-03 #9; NVDA 2026-02-25 #8, #16]") == [
        ("AAPL", "2026-11-03", 9),
        ("NVDA", "2026-02-25", 8),
        ("NVDA", "2026-02-25", 16),
    ]


def test_ticker_carries_over_after_company_switch():
    assert citation_keys("[AAPL 2025-10-31 #9; NVDA 2025-02-26 #8; 2026-02-25 #8]") == [
        ("AAPL", "2025-10-31", 9),
        ("NVDA", "2025-02-26", 8),
        ("NVDA", "2026-02-25", 8),
    ]


def test_several_citations_in_one_sentence_keep_order_and_repeats():
    text = "A [MSFT 2026-07-29 #20] and B [AAPL 2026-11-03 #9] and A again [MSFT 2026-07-29 #20]."
    assert citation_keys(text) == [
        ("MSFT", "2026-07-29", 20),
        ("AAPL", "2026-11-03", 9),
        ("MSFT", "2026-07-29", 20),
    ]


def test_whole_bracket_is_removed_from_claim_text():
    text = "They rose [AAPL 2024-11-01 #24; 2025-10-31 #25]."
    assert CITATION_PATTERN.sub("", text) == "They rose ."


def test_not_citations():
    for text in [
        "No citation here.",
        "[TSLA 2026-01-01 #1]",          # ticker not in the corpus
        "[AAPL 2026-11-03]",             # no chunk number
        "[AAPL 2026-11-03 #9;]",         # dangling semicolon
        "[2025-10-31 #25]",              # first part must name the company
        "See the table [1].",
    ]:
        assert citation_keys(text) == [], text


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} citation tests passed")
